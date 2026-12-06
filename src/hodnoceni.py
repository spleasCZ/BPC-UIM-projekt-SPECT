"""Hodnocení klasifikátorů (indexy z přednášky „Hodnocení ASU“) a statistické testy.

Pozitivní třída = 1 (abnormální nález).
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef, roc_auc_score


def _podil(citatel, jmenovatel):
    return float(citatel / jmenovatel) if jmenovatel else float("nan")


def indexy_klasifikace(y_true, y_pred, y_skore=None):
    """Vrátí slovník indexů úspěšnosti binární klasifikace.

    MCC, Acc, Err, Se (TPR), Sp (TNR), PPV, NPV, FPR, FNR, F1, vyvážená
    správnost, Cohenovo kappa (shoda modelu s referencí) a AUC (pokud jsou
    k dispozici spojitá skóre).
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    n = tp + tn + fp + fn

    se = _podil(tp, tp + fn)
    sp = _podil(tn, tn + fp)
    vysledek = {
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "Acc": _podil(tp + tn, n),
        "Err": _podil(fp + fn, n),
        "Se": se,
        "Sp": sp,
        "PPV": _podil(tp, tp + fp),
        "NPV": _podil(tn, tn + fn),
        "FPR": _podil(fp, fp + tn),
        "FNR": _podil(fn, fn + tp),
        "F1": _podil(2 * tp, 2 * tp + fp + fn),
        "BAcc": (se + sp) / 2,
        "kappa": float(cohen_kappa_score(y_true, y_pred)) if len(np.unique(np.r_[y_true, y_pred])) > 1 else 0.0,
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    }
    if y_skore is not None and len(np.unique(y_true)) == 2:
        vysledek["AUC"] = float(roc_auc_score(y_true, y_skore))
    return vysledek


def mcnemar_test(y_true, pred_a, pred_b):
    """McNemarův test (s korekcí na spojitost) shody chybovosti dvou klasifikátorů.

    n01 = správně A a chybně B, n10 = chybně A a správně B.
    M = (|n01 - n10| - 1)^2 / (n01 + n10) ~ chi^2(1).
    """
    y_true = np.asarray(y_true)
    spravne_a = np.asarray(pred_a) == y_true
    spravne_b = np.asarray(pred_b) == y_true
    n01 = int(np.sum(spravne_a & ~spravne_b))
    n10 = int(np.sum(~spravne_a & spravne_b))
    if n01 + n10 == 0:
        return {"n01": n01, "n10": n10, "M": 0.0, "p": 1.0}
    m = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return {"n01": n01, "n10": n10, "M": float(m), "p": float(stats.chi2.sf(m, df=1))}


def friedman_nemenyi(tabulka, alfa=0.05, vyssi_je_lepsi=True):
    """Friedmanův test + Nemenyiho post-hoc test.

    tabulka : DataFrame, řádky = repetice (bloky), sloupce = klasifikátory,
              hodnoty = výsledek (např. MCC) dané repetice.
    Pořadí 1 = nejlepší klasifikátor v dané repetici (shody -> průměrné pořadí).
    Dva klasifikátory se liší významně, pokud |R_y - R_z| > CD, kde
    CD = q_alfa * sqrt(k (k + 1) / (6 n)) je kritický rozdíl průměrných pořadí.
    """
    n, k = tabulka.shape
    hodnoty = -tabulka.to_numpy() if vyssi_je_lepsi else tabulka.to_numpy()
    poradi = np.apply_along_axis(stats.rankdata, 1, hodnoty)
    soucet_poradi = poradi.sum(axis=0)
    prumerne_poradi = pd.Series(poradi.mean(axis=0), index=tabulka.columns)

    chi2_f = 12.0 / (n * k * (k + 1)) * np.sum(soucet_poradi ** 2) - 3.0 * n * (k + 1)
    p_friedman = float(stats.chi2.sf(chi2_f, df=k - 1))

    # q_alfa pro Nemenyiho test = kvantil studentizovaného rozpětí / sqrt(2)
    q_alfa = float(stats.studentized_range.ppf(1 - alfa, k, np.inf) / np.sqrt(2))
    cd = q_alfa * np.sqrt(k * (k + 1) / (6.0 * n))
    rozdily = pd.DataFrame(
        np.abs(prumerne_poradi.to_numpy()[:, None] - prumerne_poradi.to_numpy()[None, :]),
        index=tabulka.columns, columns=tabulka.columns,
    )
    return {
        "chi2_F": float(chi2_f),
        "p": p_friedman,
        "prumerne_poradi": prumerne_poradi.sort_values(),
        "q_alfa": q_alfa,
        "CD": float(cd),
        "rozdily_poradi": rozdily,
        "vyznamne": rozdily > cd,
    }


def wilcoxon_test(a, b):
    """Wilcoxonův párový test (výsledky dvou klasifikátorů v opakováních CV)."""
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a, b):
        return {"W": 0.0, "p": 1.0}
    w, p = stats.wilcoxon(a, b)
    return {"W": float(w), "p": float(p)}
