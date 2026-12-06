"""Trénování modelu pro klasifikaci SPECT vyšetření myokardu (BPC-UIM, téma 2).

Postup:
1. Načtení dat a jejich základní popis (velikost, třídy, chybějící hodnoty).
2. Porovnání kandidátních modelů opakovanou stratifikovanou 5-fold křížovou
   validací (stejná rozdělení pro všechny modely). Předzpracování i ladění
   rozhodovacího prahu na MCC probíhá vždy jen na trénovací části foldu.
3. Statistické porovnání modelů: Friedmanův test + Nemenyiho post-hoc test,
   Wilcoxonův párový test a McNemarův test pro dva nejlepší modely.
4. Natrénování finálního modelu na všech trénovacích datech, volba prahu
   vnitřní CV, kontrola přeučení (resubstituce vs. CV), uložení modelu.

Použití:
    python train.py                    # porovnání kandidátů + finální model
    python train.py --bez-porovnani    # jen finální model (podle config.json)
    python train.py --config config/config.json
    python train.py --procesy 4        # méně paralelních procesů (nižší nároky na paměť)
"""

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

KORENOVY_ADRESAR = Path(__file__).resolve().parent
sys.path.insert(0, str(KORENOVY_ADRESAR))

from dataio import nacti_data, uloz_model  # noqa: E402
from src.grafy import graf_matice_zamen, graf_porovnani, graf_prah, graf_roc  # noqa: E402
from src.hodnoceni import (friedman_nemenyi, indexy_klasifikace, mcnemar_test,  # noqa: E402
                           wilcoxon_test)
from src.model import exportuj_model, vytvor_model_s_prahem, vytvor_pipeline  # noqa: E402
from src.trenovani import krizova_validace, souhrn  # noqa: E402

LOG = logging.getLogger("trenovani")


def nastav_logovani(adresar):
    adresar.mkdir(parents=True, exist_ok=True)
    formatovani = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    for handler in (logging.FileHandler(adresar / "trenovani.log", mode="w", encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatovani)
        LOG.addHandler(handler)


def nacti_konfiguraci(cesta):
    with open(cesta, encoding="utf-8") as f:
        return json.load(f)


def sestav_model(cfg, nazev):
    """Model (pipeline + ladění prahu) podle definice kandidáta v konfiguraci."""
    kandidat = cfg["kandidati"][nazev]
    predzpracovani = {**cfg["predzpracovani"], **kandidat.get("predzpracovani", {})}
    pipeline = vytvor_pipeline(kandidat["typ"], kandidat.get("parametry"), predzpracovani, cfg["seed"])
    lp = cfg["ladeni_prahu"]
    return vytvor_model_s_prahem(pipeline, lp["n_splits"], lp["n_repeats"], cfg["seed"])


def popis_dat(X, y):
    LOG.info("Data: %d vzorků, %d příznaků", X.shape[0], X.shape[1])
    LOG.info("Třídy: 0 (normální) = %d (%.1f %%), 1 (abnormální) = %d (%.1f %%)",
             np.sum(y == 0), 100 * np.mean(y == 0), np.sum(y == 1), 100 * np.mean(y == 1))
    LOG.info("Chybějící hodnoty: %d (%.1f %% buněk), řádků s alespoň jednou NaN: %d",
             int(X.isna().sum().sum()), 100 * X.isna().to_numpy().mean(), int(X.isna().any(axis=1).sum()))
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    extremni = (X < q1 - 3 * (q3 - q1)) | (X > q3 + 3 * (q3 - q1))
    radky = extremni.any(axis=1).to_numpy()
    LOG.info("Extrémní hodnoty (mimo Q1 - 3 IQR, Q3 + 3 IQR): %d hodnot u %d pacientů, "
             "z toho třída 1: %d pacientů", int(extremni.sum().sum()), int(radky.sum()),
             int(np.sum(y[radky] == 1)))


def porovnej_kandidaty(cfg, X, y, adresar_logu, n_jobs=-1):
    v = cfg["validace"]
    LOG.info("=== Porovnání kandidátů: opakovaná stratifikovaná %d-fold CV, %d repetic ===",
             v["n_splits"], v["n_repeats"])
    vysledky = {}
    for nazev in cfg["kandidati"]:
        t0 = time.time()
        vysledky[nazev] = krizova_validace(sestav_model(cfg, nazev), X, y, v["n_splits"],
                                           v["n_repeats"], cfg["seed"], n_jobs)
        r = vysledky[nazev].repetice
        LOG.info("%-28s MCC = %.3f ± %.3f   AUC = %.3f   Se = %.3f   Sp = %.3f   (%.0f s)", nazev,
                 r["MCC"].mean(), r["MCC"].std(ddof=1), r["AUC"].mean(), r["Se"].mean(),
                 r["Sp"].mean(), time.time() - t0)

    tabulka = souhrn(vysledky)
    tabulka.to_csv(adresar_logu / "souhrn_modelu.csv", float_format="%.4f")
    pd.concat({n: v.repetice for n, v in vysledky.items()}, names=["model"]).to_csv(
        adresar_logu / "porovnani_repetice.csv", float_format="%.4f")
    pd.concat({n: v.foldy for n, v in vysledky.items()}, names=["model"]).to_csv(
        adresar_logu / "porovnani_foldy.csv", float_format="%.4f")

    sloupce = ["MCC_prumer", "MCC_sd", "AUC_prumer", "Acc_prumer", "BAcc_prumer", "Se_prumer",
               "Sp_prumer", "PPV_prumer", "NPV_prumer", "F1_prumer", "kappa_prumer",
               "MCC_train_prumer", "prah_prumer"]
    LOG.info("Souhrn (průměr přes repetice; MCC_train = resubstituce na trénovací části foldu):\n%s",
             tabulka[sloupce].round(3).to_string())

    # --- statistické porovnání ---------------------------------------------
    mcc_tabulka = pd.DataFrame({n: v.repetice["MCC"].to_numpy() for n, v in vysledky.items()})
    testy = {}
    if mcc_tabulka.shape[1] >= 3:
        fn = friedman_nemenyi(mcc_tabulka)
        LOG.info("Friedmanův test (MCC, bloky = repetice): chi2_F = %.2f, p = %.2g", fn["chi2_F"], fn["p"])
        LOG.info("Průměrné pořadí (1 = nejlepší):\n%s", fn["prumerne_poradi"].round(2).to_string())
        LOG.info("Nemenyi: kritický rozdíl pořadí CD = %.2f (q_0.05 = %.3f)", fn["CD"], fn["q_alfa"])
        nejlepsi = fn["prumerne_poradi"].index[0]
        nevyznamne = [m for m in mcc_tabulka.columns
                      if m != nejlepsi and not fn["vyznamne"].loc[nejlepsi, m]]
        LOG.info("Modely, které se od nejlépe hodnoceného (%s) významně neliší: %s",
                 nejlepsi, ", ".join(nevyznamne) or "žádné")
        testy["friedman"] = {"chi2_F": fn["chi2_F"], "p": fn["p"], "CD": fn["CD"],
                             "prumerne_poradi": fn["prumerne_poradi"].to_dict()}

    prvni, druhy = tabulka.index[:2]
    w = wilcoxon_test(mcc_tabulka[prvni], mcc_tabulka[druhy])
    m = mcnemar_test(y, vysledky[prvni].oof_predikce[0], vysledky[druhy].oof_predikce[0])
    LOG.info("Wilcoxonův párový test %s vs. %s (MCC v repeticích): p = %.3g", prvni, druhy, w["p"])
    LOG.info("McNemarův test %s vs. %s (OOF predikce 1. repetice): n01 = %d, n10 = %d, M = %.2f, p = %.3g",
             prvni, druhy, m["n01"], m["n10"], m["M"], m["p"])
    testy["wilcoxon"] = {"modely": [prvni, druhy], **w}
    testy["mcnemar"] = {"modely": [prvni, druhy], **m}

    graf_porovnani(mcc_tabulka, adresar_logu / "porovnani_modelu.png")
    graf_roc(y, vysledky, adresar_logu / "roc_krivky.png")
    return vysledky, tabulka, testy


def natrenuj_finalni(cfg, nazev, X, y, adresar_logu, vysledek_cv=None):
    LOG.info("=== Finální model: %s ===", nazev)
    model = sestav_model(cfg, nazev)
    model.fit(X, y)
    pipeline = model.estimator_
    predzpracovani = pipeline.named_steps["predzpracovani"]
    LOG.info("Příznaky na vstupu klasifikátoru (%d): %s", len(predzpracovani.get_feature_names_out()),
             ", ".join(predzpracovani.get_feature_names_out()))
    LOG.info("Rozhodovací práh (max. MCC ve vnitřní CV): %.3f", model.best_threshold_)

    klasifikator = pipeline.named_steps["klasifikator"]
    if hasattr(klasifikator, "coef_"):
        koef = pd.Series(klasifikator.coef_.ravel(), index=predzpracovani.get_feature_names_out())
        LOG.info("Koeficienty logistické regrese (standardizované příznaky):\n%s",
                 koef.sort_values().round(3).to_string())

    # resubstituce: jen pro kontrolu přeučení, NE pro odhad úspěšnosti
    resub = indexy_klasifikace(y, model.predict(X), model.predict_proba(X)[:, 1])
    LOG.info("Resubstituce (trénovací data): MCC = %.3f, Acc = %.3f, Se = %.3f, Sp = %.3f",
             resub["MCC"], resub["Acc"], resub["Se"], resub["Sp"])

    vysledky = {"model": nazev, "definice": cfg["kandidati"][nazev], "prah": float(model.best_threshold_),
                "resubstituce": resub}
    if vysledek_cv is not None:
        r = vysledek_cv.repetice
        odhad = {ix: {"prumer": float(r[ix].mean()), "sd": float(r[ix].std(ddof=1))}
                 for ix in ["MCC", "AUC", "Acc", "BAcc", "Se", "Sp", "PPV", "NPV", "F1", "kappa"]}
        vysledky["odhad_cv"] = odhad
        LOG.info("Odhad úspěšnosti na nových datech (CV): MCC = %.3f ± %.3f (sd přes repetice), "
                 "fold-level sd = %.3f", odhad["MCC"]["prumer"], odhad["MCC"]["sd"],
                 vysledek_cv.foldy["MCC"].std(ddof=1))
        LOG.info("Rozdíl MCC resubstituce - CV = %.3f (míra přeučení)", resub["MCC"] - odhad["MCC"]["prumer"])
        graf_matice_zamen(y, vysledek_cv.oof_predikce[0], adresar_logu / "matice_zamen_cv.png",
                          f"{nazev} – OOF predikce (CV)")

    graf_prah(model, adresar_logu / "prah_mcc.png")
    export = exportuj_model(model, metadata={
        "model": nazev,
        "vytvoreno": time.strftime("%Y-%m-%d %H:%M:%S"),
        "odhad_mcc_cv": vysledky.get("odhad_cv", {}).get("MCC"),
    })
    return export, vysledky


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(KORENOVY_ADRESAR / "config" / "config.json"))
    parser.add_argument("--bez-porovnani", action="store_true",
                        help="přeskočit porovnání kandidátů a natrénovat jen finální model")
    parser.add_argument("--procesy", type=int, default=-1,
                        help="počet paralelních procesů křížové validace (-1 = všechna jádra)")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning)
    cfg = nacti_konfiguraci(args.config)
    cesty = {k: KORENOVY_ADRESAR / v for k, v in cfg["cesty"].items()}
    nastav_logovani(cesty["logy"])
    np.random.seed(cfg["seed"])

    X, y = nacti_data(cesty["data"])
    popis_dat(X, y)

    vysledky_cv, testy, nazev = None, {}, cfg["finalni_model"]
    if not args.bez_porovnani:
        vysledky_cv, tabulka, testy = porovnej_kandidaty(cfg, X, y, cesty["logy"], args.procesy)
        if nazev == "auto":
            nazev = tabulka.index[0]
            LOG.info("Automaticky zvolen model s nejvyšším průměrným MCC: %s", nazev)
    elif nazev == "auto":
        parser.error("S volbou --bez-porovnani musí být v config.json zadán konkrétní 'finalni_model'.")

    export, vysledky = natrenuj_finalni(cfg, nazev, X, y, cesty["logy"],
                                        vysledky_cv[nazev] if vysledky_cv else None)
    uloz_model(export, cesty["model"])
    LOG.info("Model uložen: %s", cesty["model"].relative_to(KORENOVY_ADRESAR))

    vysledky["testy"] = testy
    with open(cesty["logy"] / "vysledky.json", "w", encoding="utf-8") as f:
        json.dump(vysledky, f, ensure_ascii=False, indent=2, default=float)


if __name__ == "__main__":
    main()
