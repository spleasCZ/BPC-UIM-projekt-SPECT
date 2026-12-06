"""Předzpracování dat perfuze myokardu (SPECT).

Transformátor `PredzpracovaniPerfuze` se učí (fit) výhradně na trénovacích
datech a při predikci (transform) používá jen naučené parametry. Nikdy
neodstraňuje řádky: pro každý vstupní vzorek vrátí právě jeden řádek bez NaN.

Kroky:
1. Výběr a seřazení příznaků podle názvu (oblast01_klid, oblast01_zatez, ...),
   takže na pořadí sloupců ve vstupním CSV nezáleží. Sloupec `target` se
   ignoruje, chybějící sloupec se doplní jako samé NaN (a následně imputuje).
2. Ošetření odlehlých hodnot: hodnoty se omezí na fyziologický rozsah <0, 100>
   a dále na meze naučené z trénovacích dat (min/max, případně kvantily).
   Extrémně nízké hodnoty v trénovacích datech odpovídají skutečným perfuzním
   defektům (všechny patří abnormálním nálezům), proto se ve výchozím nastavení
   neořezávají kvantily, ale jen hodnoty mimo rozsah trénovacích dat.
3. Imputace chybějících hodnot (medián / KNN / iterativní) naučená na trénovacích datech.
4. Odvozené příznaky (volitelně):
   - rozdíl klid - zátěž pro každou oblast (kladný rozdíl = zhoršení
     prokrvení po zátěži -> zátěží vyvolaná ischemie),
   - souhrnné statistiky přes oblasti,
   - skóre defektů podle principu „normální databáze“ používaného při
     klinickém hodnocení SPECT: pro každou oblast se spočte z-skóre vůči
     pacientům s normálním nálezem v trénovacích datech, záporná odchylka
     je závažnost defektu. Součtem přes oblasti vznikají obdoby klinických
     skóre SSS (summed stress score), SRS (summed rest score) a SDS
     (summed difference score = ischemie), dále nejhorší oblast a počet
     výrazně podprokrvených oblastí,
   - skóre ischemie: rozdíl klid - zátěž v každé oblasti se porovná se stejným
     rozdílem u normálních pacientů (z-skóre). Kladné z-skóre = oblast se po
     zátěži zhoršila víc, než je u zdravého srdce obvyklé (reverzibilní defekt).
     Na rozdíl od SDS se počítá i tehdy, když oblast po zátěži neklesne pod
     normální průměr.
"""

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.utils.validation import check_is_fitted

CILOVY_SLOUPEC = "target"
FYZIOLOGICKY_ROZSAH = (0.0, 100.0)
_VZOR_PRIZNAKU = re.compile(r"^oblast(\d+)_(klid|zatez)$")


def serad_priznaky(sloupce):
    """Vybere sloupce typu `oblastXX_klid/zatez` a seřadí je (oblast, klid před zátěží)."""
    nalezene = []
    for nazev in sloupce:
        shoda = _VZOR_PRIZNAKU.match(str(nazev))
        if shoda:
            nalezene.append((int(shoda.group(1)), shoda.group(2) != "klid", nazev))
    return [nazev for _, _, nazev in sorted(nalezene)]


class PredzpracovaniPerfuze(BaseEstimator, TransformerMixin):
    """Předzpracování příznaků perfuze myokardu (viz docstring modulu).

    Parametry
    ---------
    orez_kvantil : float
        0 = ořez jen na rozsah trénovacích dat (min/max); q > 0 = ořez na
        kvantily <q, 1-q> trénovacích dat (winsorizace).
    imputace : {"median", "knn", "iterativni"}
        Metoda doplnění chybějících hodnot.
    zakladni : bool
        Ponechat na výstupu původních 44 příznaků (po ořezu a imputaci).
    rozdily : bool
        Přidat příznaky `rozdilXX = klid - zátěž` pro každou oblast.
    souhrnne : bool
        Přidat souhrnné příznaky (průměr a minimum v klidu a po zátěži,
        průměrný rozdíl a počet oblastí s výrazným poklesem po zátěži).
    skore_defektu : bool
        Přidat skóre defektů vůči normálním pacientům (SSS, SRS, SDS, ...).
    ischemie : bool
        Přidat skóre ischemie (z-skóre rozdílu klid - zátěž vůči normálním
        pacientům): součet kladných z-skóre, maximum a počet oblastí nad prahem.
    prah_defektu : float
        Hranice z-skóre (v násobcích sm. odchylky), od které se oblast počítá
        jako výrazně podprokrvená (resp. výrazně ischemická).
    """

    def __init__(self, orez_kvantil=0.0, imputace="median", zakladni=True, rozdily=True,
                 souhrnne=False, skore_defektu=False, ischemie=False, prah_defektu=2.0,
                 knn_sousedu=5, random_state=0):
        self.orez_kvantil = orez_kvantil
        self.imputace = imputace
        self.zakladni = zakladni
        self.rozdily = rozdily
        self.souhrnne = souhrnne
        self.skore_defektu = skore_defektu
        self.ischemie = ischemie
        self.prah_defektu = prah_defektu
        self.knn_sousedu = knn_sousedu
        self.random_state = random_state

    # --- pomocné metody -------------------------------------------------
    def _jako_dataframe(self, X):
        if isinstance(X, pd.DataFrame):
            return X
        X = np.asarray(X, dtype=float)
        if hasattr(self, "priznaky_") and X.shape[1] == len(self.priznaky_):
            return pd.DataFrame(X, columns=self.priznaky_)
        raise ValueError("Očekávám pandas DataFrame s pojmenovanými sloupci oblastXX_klid/zatez.")

    def _vyber_a_orez(self, X):
        X = self._jako_dataframe(X)
        # chybějící sloupce -> NaN (imputují se), nadbytečné (např. target) se zahodí
        A = X.reindex(columns=self.priznaky_).apply(pd.to_numeric, errors="coerce")
        A = A.to_numpy(dtype=float)
        A = np.clip(A, *FYZIOLOGICKY_ROZSAH)
        return A

    def _vytvor_imputer(self):
        if self.imputace == "median":
            return SimpleImputer(strategy="median")
        if self.imputace == "knn":
            return KNNImputer(n_neighbors=self.knn_sousedu)
        if self.imputace == "iterativni":
            return IterativeImputer(max_iter=20, random_state=self.random_state,
                                    min_value=FYZIOLOGICKY_ROZSAH[0],
                                    max_value=FYZIOLOGICKY_ROZSAH[1])
        raise ValueError(f"Neznámá metoda imputace: {self.imputace!r}")

    # --- API scikit-learn -----------------------------------------------
    def fit(self, X, y=None):
        X = self._jako_dataframe(X)
        self.priznaky_ = serad_priznaky(X.columns)
        if not self.priznaky_:
            raise ValueError("V datech nejsou žádné sloupce oblastXX_klid/oblastXX_zatez.")
        oblasti = sorted({int(_VZOR_PRIZNAKU.match(p).group(1)) for p in self.priznaky_})
        self.oblasti_ = oblasti

        A = self._vyber_a_orez(X)
        if self.orez_kvantil > 0:
            self.dolni_mez_ = np.nanquantile(A, self.orez_kvantil, axis=0)
            self.horni_mez_ = np.nanquantile(A, 1.0 - self.orez_kvantil, axis=0)
        else:
            self.dolni_mez_ = np.nanmin(A, axis=0)
            self.horni_mez_ = np.nanmax(A, axis=0)
        # sloupec bez jediné hodnoty -> meze = fyziologický rozsah
        self.dolni_mez_ = np.where(np.isnan(self.dolni_mez_), FYZIOLOGICKY_ROZSAH[0], self.dolni_mez_)
        self.horni_mez_ = np.where(np.isnan(self.horni_mez_), FYZIOLOGICKY_ROZSAH[1], self.horni_mez_)

        A = np.clip(A, self.dolni_mez_, self.horni_mez_)
        self.imputer_ = self._vytvor_imputer().fit(A)
        self.n_features_in_ = len(self.priznaky_)

        index = {p: i for i, p in enumerate(self.priznaky_)}
        self.dvojice_ = [(index[f"oblast{r:02d}_klid"], index[f"oblast{r:02d}_zatez"])
                         for r in oblasti
                         if f"oblast{r:02d}_klid" in index and f"oblast{r:02d}_zatez" in index]
        self.oblasti_dvojic_ = [r for r in oblasti
                                if f"oblast{r:02d}_klid" in index and f"oblast{r:02d}_zatez" in index]

        if self.skore_defektu or self.ischemie:
            # „normální databáze“: statistiky pacientů s normálním nálezem (třída 0)
            A_imp = self.imputer_.transform(A)
            if y is not None and np.sum(np.asarray(y) == 0) >= 5:
                reference = A_imp[np.asarray(y) == 0]
            else:
                reference = A_imp
            self.normal_prumer_ = reference.mean(axis=0)
            self.normal_sd_ = np.maximum(reference.std(axis=0, ddof=1), 1e-6)
            rozdil = (reference[:, [k for k, _ in self.dvojice_]]
                      - reference[:, [z for _, z in self.dvojice_]])
            self.normal_rozdil_prumer_ = rozdil.mean(axis=0)
            self.normal_rozdil_sd_ = np.maximum(rozdil.std(axis=0, ddof=1), 1e-6)
        return self

    def transform(self, X):
        check_is_fitted(self, "imputer_")
        A = self._vyber_a_orez(X)
        A = np.clip(A, self.dolni_mez_, self.horni_mez_)  # NaN zůstávají NaN
        A = self.imputer_.transform(A)
        casti = [A] if self.zakladni else []
        casti += self._odvozene_priznaky(A)
        if not casti:
            raise ValueError("Předzpracování nemá na výstupu žádné příznaky.")
        return np.hstack(casti)

    def _odvozene_priznaky(self, A):
        klid = A[:, [k for k, _ in self.dvojice_]]
        zatez = A[:, [z for _, z in self.dvojice_]]
        rozdil = klid - zatez

        dalsi = []
        if self.rozdily:
            dalsi.append(rozdil)
        if self.souhrnne:
            dalsi.append(np.column_stack([
                klid.mean(axis=1), zatez.mean(axis=1),
                klid.min(axis=1), zatez.min(axis=1),
                rozdil.mean(axis=1), (rozdil >= 10).sum(axis=1),
            ]))
        if self.skore_defektu:
            z = (A - self.normal_prumer_) / self.normal_sd_
            z_klid = z[:, [k for k, _ in self.dvojice_]]
            z_zatez = z[:, [s for _, s in self.dvojice_]]
            defekt_klid = np.clip(-z_klid, 0, None)     # závažnost defektu v klidu
            defekt_zatez = np.clip(-z_zatez, 0, None)   # závažnost defektu po zátěži
            dalsi.append(np.column_stack([
                defekt_zatez.sum(axis=1),                                  # ~ SSS
                defekt_klid.sum(axis=1),                                   # ~ SRS
                np.clip(defekt_zatez - defekt_klid, 0, None).sum(axis=1),  # ~ SDS
                z_zatez.min(axis=1),
                z_klid.min(axis=1),
                (z_zatez < -self.prah_defektu).sum(axis=1),
                (z_klid < -self.prah_defektu).sum(axis=1),
            ]))
        if self.ischemie:
            z_rozdil = (rozdil - self.normal_rozdil_prumer_) / self.normal_rozdil_sd_
            dalsi.append(np.column_stack([
                np.clip(z_rozdil, 0, None).sum(axis=1),        # celková ischemie
                z_rozdil.max(axis=1),                          # nejvíce ischemická oblast
                (z_rozdil > self.prah_defektu).sum(axis=1),    # počet ischemických oblastí
            ]))
        return dalsi

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "imputer_")
        nazvy = list(self.priznaky_) if self.zakladni else []
        if self.rozdily:
            nazvy += [f"rozdil{r:02d}" for r in self.oblasti_dvojic_]
        if self.souhrnne:
            nazvy += ["prumer_klid", "prumer_zatez", "min_klid", "min_zatez",
                      "prumer_rozdil", "pocet_ischemickych_oblasti"]
        if self.skore_defektu:
            nazvy += ["SSS", "SRS", "SDS", "min_z_zatez", "min_z_klid",
                      "pocet_defektu_zatez", "pocet_defektu_klid"]
        if self.ischemie:
            nazvy += ["ischemie_soucet", "ischemie_max", "pocet_ischemickych_oblasti_z"]
        return np.asarray(nazvy, dtype=object)
