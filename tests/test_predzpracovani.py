import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from dataio import nacti_data
from src.predzpracovani import PredzpracovaniPerfuze, serad_priznaky

DATA = Path(__file__).resolve().parents[1] / "data" / "train.csv"


class TestPredzpracovani(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = nacti_data(DATA)

    def _predzpracovani(self, **parametry):
        return PredzpracovaniPerfuze(**parametry).fit(self.X, self.y)

    def test_razeni_priznaku(self):
        self.assertEqual(serad_priznaky(["oblast10_zatez", "target", "oblast02_klid", "oblast10_klid"]),
                         ["oblast02_klid", "oblast10_klid", "oblast10_zatez"])

    def test_zadny_radek_neodstranen_a_bez_nan(self):
        for imputace in ("median", "knn"):
            for skore_defektu in (False, True):
                p = self._predzpracovani(imputace=imputace, skore_defektu=skore_defektu,
                                         ischemie=skore_defektu)
                Z = p.transform(self.X)
                self.assertEqual(Z.shape[0], len(self.X))
                self.assertFalse(np.isnan(Z).any())
                self.assertEqual(Z.shape[1], len(p.get_feature_names_out()))

    def test_nezalezi_na_poradi_sloupcu_a_target_se_ignoruje(self):
        p = self._predzpracovani(skore_defektu=True)
        zamichane = self.X.sample(frac=1.0, axis=1, random_state=1).copy()
        zamichane["target"] = 1 - self.y  # target nesmí ovlivnit výsledek
        np.testing.assert_allclose(p.transform(zamichane), p.transform(self.X))

    def test_chybejici_hodnoty_a_sloupce(self):
        p = self._predzpracovani(skore_defektu=True)
        X = self.X.head(5).copy()
        X.iloc[0, :] = np.nan                         # řádek bez jediné hodnoty
        X = X.drop(columns=["oblast05_klid"])         # chybějící sloupec
        Z = p.transform(X)
        self.assertEqual(Z.shape[0], 5)
        self.assertFalse(np.isnan(Z).any())

    def test_orez_odlehlych_hodnot_na_meze_z_trenovacich_dat(self):
        p = self._predzpracovani(rozdily=False, skore_defektu=False)
        X = self.X.head(2).copy()
        X.loc[X.index[0], "oblast01_klid"] = 1e6
        X.loc[X.index[1], "oblast01_klid"] = -50
        Z = p.transform(X)
        sloupec = p.priznaky_.index("oblast01_klid")
        self.assertEqual(Z[0, sloupec], p.horni_mez_[sloupec])
        self.assertEqual(Z[1, sloupec], p.dolni_mez_[sloupec])

    def test_skore_defektu_bez_y(self):
        # bez znalosti tříd se jako „normální databáze“ použijí všechna data
        p = PredzpracovaniPerfuze(skore_defektu=True, ischemie=True).fit(self.X)
        self.assertFalse(np.isnan(p.transform(self.X)).any())

    def test_skore_ischemie(self):
        p = self._predzpracovani(zakladni=False, rozdily=False, ischemie=True)
        self.assertEqual(list(p.get_feature_names_out()),
                         ["ischemie_soucet", "ischemie_max", "pocet_ischemickych_oblasti_z"])
        # pacient, jemuž po zátěži výrazně klesne prokrvení jedné oblasti
        X = self.X.head(1).copy()
        X[[c for c in X.columns if c.endswith("_klid")]] = 70.0
        X[[c for c in X.columns if c.endswith("_zatez")]] = 70.0
        bez_zmeny = p.transform(X)[0]
        X["oblast13_zatez"] = 40.0
        ischemie = p.transform(X)[0]
        self.assertGreater(ischemie[0], bez_zmeny[0])
        self.assertGreater(ischemie[1], p.prah_defektu)
        self.assertEqual(ischemie[2], bez_zmeny[2] + 1)


if __name__ == "__main__":
    unittest.main()
