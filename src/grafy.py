"""Grafy výsledků trénování (ukládají se do složky logs/)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402


def graf_porovnani(tabulka_mcc, cesta):
    """Krabicový graf MCC přes repetice CV pro každý kandidátní model."""
    poradi = tabulka_mcc.mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot([tabulka_mcc[m] for m in poradi], showmeans=True)
    ax.set_xticks(range(1, len(poradi) + 1), poradi, rotation=20, ha="right")
    ax.set_ylabel("MCC (out-of-fold, jedna repetice CV)")
    ax.set_title("Porovnání kandidátních modelů – opakovaná stratifikovaná 5-fold CV")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(cesta, dpi=150)
    plt.close(fig)


def graf_roc(y, vysledky, cesta):
    """ROC křivky z out-of-fold skóre (první repetice CV) pro každý model."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for nazev, v in vysledky.items():
        fpr, tpr, _ = roc_curve(y, v.oof_skore[0])
        auc = v.repetice["AUC"].iloc[0]
        ax.plot(fpr, tpr, label=f"{nazev} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="náhodná klasifikace")
    ax.set_xlabel("1 − Sp (FPR)")
    ax.set_ylabel("Se (TPR)")
    ax.set_title("ROC křivky (out-of-fold predikce)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cesta, dpi=150)
    plt.close(fig)


def graf_prah(model_s_prahem, cesta):
    """Závislost MCC na rozhodovacím prahu (vnitřní CV finálního modelu)."""
    vysledky = model_s_prahem.cv_results_
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(vysledky["thresholds"], vysledky["scores"])
    ax.axvline(model_s_prahem.best_threshold_, color="C3", ls="--",
               label=f"zvolený práh = {model_s_prahem.best_threshold_:.3f}")
    ax.axvline(0.5, color="gray", ls=":", label="výchozí práh 0,5")
    ax.set_xlabel("Práh pravděpodobnosti třídy 1 (abnormální nález)")
    ax.set_ylabel("MCC (průměr přes foldy CV)")
    ax.set_title("Volba rozhodovacího prahu")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cesta, dpi=150)
    plt.close(fig)


def graf_matice_zamen(y, predikce, cesta, titulek):
    """Matice záměn (řádky = skutečnost, sloupce = predikce; pozitivní třída 1 první)."""
    y, predikce = np.asarray(y), np.asarray(predikce)
    m = np.array([[np.sum((y == 1) & (predikce == 1)), np.sum((y == 1) & (predikce == 0))],
                  [np.sum((y == 0) & (predikce == 1)), np.sum((y == 0) & (predikce == 0))]])
    popisky = [["TP", "FN"], ["FP", "TN"]]
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{popisky[i][j]}\n{m[i, j]}", ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["Y = 1 (abnorm.)", "Y = 0 (norm.)"])
    ax.set_yticks([0, 1], ["T = 1\n(abnorm.)", "T = 0\n(norm.)"])
    ax.set_xlabel("Predikce modelu (Y)")
    ax.set_ylabel("Skutečnost (T)")
    ax.set_title(titulek)
    fig.tight_layout()
    fig.savefig(cesta, dpi=150)
    plt.close(fig)
