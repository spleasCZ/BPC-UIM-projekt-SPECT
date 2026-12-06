import unittest

import numpy as np
import pandas as pd

from src.hodnoceni import friedman_nemenyi, indexy_klasifikace, mcnemar_test


def _predikce_z_matice(tp, fn, fp, tn):
    y_true = np.r_[np.ones(tp + fn), np.zeros(fp + tn)].astype(int)
    y_pred = np.r_[np.ones(tp), np.zeros(fn), np.ones(fp), np.zeros(tn)].astype(int)
    return y_true, y_pred


class TestIndexy(unittest.TestCase):
    def test_priklad_lvh_z_prednasky(self):
        # Detekce hypertrofie LK pomocí EKG (přednáška, str. 13)
        y_true, y_pred = _predikce_z_matice(tp=169, fn=75, fp=24, tn=124)
        ix = indexy_klasifikace(y_true, y_pred)
        # přednáška uvádí zaokrouhlené hodnoty 74.74 %, 0.875, 0.623, 0.692, 0.838
        self.assertAlmostEqual(ix["Acc"], (169 + 124) / 392)
        self.assertAlmostEqual(ix["PPV"], 169 / (169 + 24))
        self.assertAlmostEqual(ix["NPV"], 124 / (124 + 75))
        self.assertAlmostEqual(ix["Se"], 169 / (169 + 75))
        self.assertAlmostEqual(ix["Sp"], 124 / (124 + 24))
        self.assertAlmostEqual(ix["FPR"], 1 - ix["Sp"])
        self.assertAlmostEqual(ix["FNR"], 1 - ix["Se"])

    def test_vsichni_pozitivni(self):
        # Varianta B z přednášky: vše klasifikováno jako LVH+ -> Se = 1, Sp = 0, MCC = 0
        y_true, y_pred = _predikce_z_matice(tp=245, fn=0, fp=148, tn=0)
        ix = indexy_klasifikace(y_true, y_pred)
        self.assertEqual(ix["Se"], 1.0)
        self.assertEqual(ix["Sp"], 0.0)
        self.assertEqual(ix["MCC"], 0.0)
        self.assertAlmostEqual(ix["Acc"], 245 / 393)


class TestStatistickeTesty(unittest.TestCase):
    def test_friedman_priklad_z_prednasky(self):
        # Přednáška str. 20 (v 2. repetici je v přednášce shoda fA a fC -> 85.91 u obou)
        tabulka = pd.DataFrame({
            "fA": [85.83, 85.91, 86.12, 85.82, 86.28, 86.42, 85.91, 86.10, 85.95, 86.12],
            "fB": [75.86, 73.18, 69.08, 74.05, 74.71, 65.90, 76.25, 75.10, 70.50, 73.95],
            "fC": [84.19, 85.91, 83.83, 85.11, 86.38, 81.20, 86.38, 86.75, 88.03, 87.18],
        })
        vysledek = friedman_nemenyi(tabulka)
        self.assertAlmostEqual(vysledek["chi2_F"], 15.05, places=2)
        self.assertLess(vysledek["p"], 0.05)
        self.assertTrue(vysledek["vyznamne"].loc["fA", "fB"])
        self.assertTrue(vysledek["vyznamne"].loc["fB", "fC"])
        self.assertFalse(vysledek["vyznamne"].loc["fA", "fC"])

    def test_mcnemar(self):
        y = np.array([1] * 20)
        a = np.array([1] * 20)                 # vše správně
        b = np.array([1] * 5 + [0] * 15)       # 15 chyb, kde A má pravdu
        vysledek = mcnemar_test(y, a, b)
        self.assertEqual((vysledek["n01"], vysledek["n10"]), (15, 0))
        self.assertAlmostEqual(vysledek["M"], (15 - 1) ** 2 / 15)
        self.assertLess(vysledek["p"], 0.05)
        self.assertEqual(mcnemar_test(y, a, a)["p"], 1.0)


if __name__ == "__main__":
    unittest.main()
