"""Validace modelů opakovanou stratifikovanou k-násobnou křížovou validací.

Všechny kandidátní modely se hodnotí na stejných rozděleních dat (stejný seed),
takže jejich výsledky jsou párové a lze je porovnat Friedmanovým/Wilcoxonovým
a McNemarovým testem. Ladění prahu probíhá uvnitř každého trénovacího foldu
(vnořená CV), takže testovací fold se ladění nijak neúčastní.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold

from src.hodnoceni import indexy_klasifikace


@dataclass
class VysledekCV:
    foldy: pd.DataFrame          # indexy pro každý testovací fold (+ trénovací MCC, práh)
    repetice: pd.DataFrame       # indexy z poskládaných out-of-fold predikcí každé repetice
    oof_skore: np.ndarray        # (n_repeats, N) pravděpodobnosti třídy 1
    oof_predikce: np.ndarray     # (n_repeats, N) predikované třídy


def _vyhodnot_fold(model, X, y, idx_train, idx_test):
    m = clone(model).fit(X.iloc[idx_train], y[idx_train])
    skore = m.predict_proba(X.iloc[idx_test])[:, 1]
    predikce = m.predict(X.iloc[idx_test])
    predikce_train = m.predict(X.iloc[idx_train])
    prah = float(getattr(m, "best_threshold_", 0.5))
    return idx_test, skore, predikce, predikce_train, prah


def krizova_validace(model, X, y, n_splits=5, n_repeats=10, seed=0, n_jobs=-1):
    """Opakovaná stratifikovaná k-násobná CV modelu (vč. vnořeného ladění prahu)."""
    y = np.asarray(y).astype(int)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rozdeleni = list(cv.split(X, y))
    vysledky = Parallel(n_jobs=n_jobs)(
        delayed(_vyhodnot_fold)(model, X, y, tr, te) for tr, te in rozdeleni
    )

    oof_skore = np.full((n_repeats, len(y)), np.nan)
    oof_predikce = np.full((n_repeats, len(y)), -1, dtype=int)
    radky_foldy = []
    for i, ((idx_train, _), (idx_test, skore, predikce, predikce_train, prah)) in enumerate(
            zip(rozdeleni, vysledky)):
        rep, fold = divmod(i, n_splits)
        oof_skore[rep, idx_test] = skore
        oof_predikce[rep, idx_test] = predikce
        radek = {"repetice": rep, "fold": fold, "prah": prah}
        radek.update(indexy_klasifikace(y[idx_test], predikce, skore))
        radek["MCC_train"] = indexy_klasifikace(y[idx_train], predikce_train)["MCC"]
        radky_foldy.append(radek)

    radky_repetice = []
    for rep in range(n_repeats):
        radek = {"repetice": rep}
        radek.update(indexy_klasifikace(y, oof_predikce[rep], oof_skore[rep]))
        radky_repetice.append(radek)

    return VysledekCV(
        foldy=pd.DataFrame(radky_foldy),
        repetice=pd.DataFrame(radky_repetice),
        oof_skore=oof_skore,
        oof_predikce=oof_predikce,
    )


def souhrn(vysledky, indexy=("MCC", "AUC", "Acc", "BAcc", "Se", "Sp", "PPV", "NPV", "F1", "kappa")):
    """Tabulka průměr ± směrodatná odchylka přes repetice pro každý model."""
    radky = []
    for nazev, v in vysledky.items():
        radek = {"model": nazev}
        for ix in indexy:
            radek[f"{ix}_prumer"] = v.repetice[ix].mean()
            radek[f"{ix}_sd"] = v.repetice[ix].std(ddof=1)
        radek["MCC_fold_prumer"] = v.foldy["MCC"].mean()
        radek["MCC_fold_sd"] = v.foldy["MCC"].std(ddof=1)
        radek["MCC_train_prumer"] = v.foldy["MCC_train"].mean()
        radek["prah_prumer"] = v.foldy["prah"].mean()
        radky.append(radek)
    return pd.DataFrame(radky).set_index("model").sort_values("MCC_prumer", ascending=False)
