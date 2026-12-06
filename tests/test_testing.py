"""Test celého řetězce testing.py (vyžaduje natrénovaný model v models/)."""

import unittest

import numpy as np
import pandas as pd

import testing


@unittest.skipUnless(testing.MODEL_PATH.exists(), "Model není natrénovaný (spusťte train.py).")
class TestTesting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = testing.nacti_model()
        cls.data = pd.read_csv(testing.DATA_PATH)

    def test_predikce_pro_kazdy_radek(self):
        y_pred = testing.predikuj(self.model, testing.predzpracuj(self.data, self.model))
        self.assertEqual(len(y_pred), len(self.data))
        self.assertTrue(np.isin(y_pred, [0, 1]).all())

    def test_target_neovlivni_predikci(self):
        upravena = self.data.copy()
        upravena["target"] = 0
        a = testing.predikuj(self.model, testing.predzpracuj(self.data, self.model))
        b = testing.predikuj(self.model, testing.predzpracuj(upravena, self.model))
        np.testing.assert_array_equal(a, b)

    def test_extremni_a_chybejici_hodnoty(self):
        data = self.data.head(4).copy()
        priznaky = [c for c in data.columns if c != "target"]
        data.loc[data.index[0], priznaky] = np.nan
        data.loc[data.index[1], priznaky[0]] = 1e9
        data.loc[data.index[2], priznaky[1]] = -1e9
        y_pred = testing.predikuj(self.model, testing.predzpracuj(data, self.model))
        self.assertEqual(len(y_pred), 4)


if __name__ == "__main__":
    unittest.main()
