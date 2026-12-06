"""Výpočet matice záměn a Matthewsova korelačního koeficientu (MCC).

Pozn.: Pokud máte k dispozici originální `utils/metrics.py` ze šablony předmětu,
použijte ten. Zbytek projektu na tomto souboru nezávisí (vlastní metriky jsou
v `src/hodnoceni.py`), funkce odsud volá pouze `testing.py`.
"""

import numpy as np


def matice_zamen(y_true, y_pred):
    """Matice záměn pro binární klasifikaci (pozitivní třída = 1).

    Uspořádání odpovídá přednášce: řádky = skutečnost (T), sloupce = predikce (Y),
    pozitivní třída je první::

                  Y = 1   Y = 0
        T = 1  [[  TP,     FN ],
        T = 0   [  FP,     TN ]]
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true a y_pred musí mít stejnou délku.")

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return np.array([[tp, fn], [fp, tn]])


def mcc(y_true, y_pred):
    """Matthewsův korelační koeficient v rozsahu <-1, 1>.

    Je-li jmenovatel nulový (např. model predikuje jen jednu třídu), vrací 0.
    """
    (tp, fn), (fp, tn) = matice_zamen(y_true, y_pred)
    citatel = tp * tn - fp * fn
    jmenovatel = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if jmenovatel == 0:
        return 0.0
    return float(citatel / jmenovatel)
