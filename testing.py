"""Vyhodnocení natrénovaného modelu na nezávislých testovacích datech.

Skript načte testovací CSV, předzpracuje ho parametry naučenými na trénovacích
datech, načte uložený model (bez nového trénování), provede predikci pro každý
řádek a vypíše matici záměn a MCC.

Doplněné funkce šablony: nacti_model(), predzpracuj(), predikuj().
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Všechny cesty jsou relativní k umístění tohoto souboru (nezávisí na pracovním adresáři).
KORENOVY_ADRESAR = Path(__file__).resolve().parent
if str(KORENOVY_ADRESAR) not in sys.path:
    sys.path.insert(0, str(KORENOVY_ADRESAR))  # kvůli importu src/ při načítání modelu

from utils import matice_zamen, mcc  # noqa: E402

DATA_PATH = KORENOVY_ADRESAR / "data" / "train.csv"   # vyučující přepíše na testovací soubor
MODEL_PATH = KORENOVY_ADRESAR / "models" / "model.joblib"
CILOVY_SLOUPEC = "target"


def nacti_model():
    """Načte uložený model: naučené předzpracování, klasifikátor a rozhodovací práh."""
    return joblib.load(MODEL_PATH)


def predzpracuj(data, model):
    """Předzpracuje data parametry naučenými na trénovacích datech.

    Sloupec `target` se z příznaků odstraní (do predikce nevstupuje). Ošetření
    odlehlých hodnot (ořez na meze z trénovacích dat), imputace chybějících
    hodnot, odvozené příznaky a standardizace se provedou naučeným
    transformátorem. Žádný řádek se neodstraňuje.
    """
    X = data.drop(columns=[CILOVY_SLOUPEC], errors="ignore")
    return model["predzpracovani"].transform(X)


def predikuj(model, X):
    """Vrátí predikované třídy 0/1 (1 = abnormální nález) pro každý řádek X."""
    pravdepodobnost = model["klasifikator"].predict_proba(X)[:, 1]
    return (pravdepodobnost >= model["prah"]).astype(int)


def main():
    data = pd.read_csv(DATA_PATH, sep=",", encoding="utf-8", decimal=".")
    y_true = data[CILOVY_SLOUPEC].astype(int).to_numpy()

    model = nacti_model()
    X = predzpracuj(data, model)
    y_pred = predikuj(model, X)

    assert len(y_pred) == len(data), "Predikce musí vzniknout pro každý vzorek."
    assert np.isin(y_pred, [0, 1]).all()

    print("Matice záměn:")
    print(matice_zamen(y_true, y_pred))
    print(f"MCC: {mcc(y_true, y_pred):.4f}")


if __name__ == "__main__":
    main()
