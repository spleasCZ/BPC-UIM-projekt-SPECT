import unittest

import numpy as np
from sklearn.metrics import matthews_corrcoef

from utils import matice_zamen, mcc


class TestMetrics(unittest.TestCase):
    def test_matice_zamen_usporadani(self):
        y_true = [1, 1, 1, 0, 0, 1]
        y_pred = [1, 0, 1, 1, 0, 1]
        # [[TP, FN], [FP, TN]]
        np.testing.assert_array_equal(matice_zamen(y_true, y_pred), [[3, 1], [1, 1]])

    def test_mcc_shoda_se_sklearn(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            y_true = rng.integers(0, 2, 50)
            y_pred = rng.integers(0, 2, 50)
            self.assertAlmostEqual(mcc(y_true, y_pred), matthews_corrcoef(y_true, y_pred))

    def test_mcc_mezni_pripady(self):
        self.assertEqual(mcc([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)
        self.assertEqual(mcc([1, 0, 1, 0], [0, 1, 0, 1]), -1.0)
        # model predikující jen většinovou třídu -> MCC = 0 (nulový jmenovatel)
        self.assertEqual(mcc([1, 1, 1, 0], [1, 1, 1, 1]), 0.0)

    def test_ruzne_delky(self):
        with self.assertRaises(ValueError):
            matice_zamen([1, 0], [1])


if __name__ == "__main__":
    unittest.main()
