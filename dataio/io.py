"""Načítání dat a ukládání/načítání natrénovaného modelu."""

from pathlib import Path

import joblib
import pandas as pd

CILOVY_SLOUPEC = "target"


def nacti_csv(cesta):
    """Načte CSV (oddělovač ',', UTF-8, desetinná tečka); prázdná pole -> NaN."""
    return pd.read_csv(cesta, sep=",", encoding="utf-8", decimal=".")


def rozdel_priznaky_a_cil(data, cilovy_sloupec=CILOVY_SLOUPEC):
    """Vrátí (X, y). Pokud v datech cílový sloupec není, y je None."""
    if cilovy_sloupec in data.columns:
        y = data[cilovy_sloupec].astype(int).to_numpy()
        X = data.drop(columns=[cilovy_sloupec])
    else:
        y = None
        X = data.copy()
    return X, y


def nacti_data(cesta, cilovy_sloupec=CILOVY_SLOUPEC):
    """Načte CSV a rovnou ho rozdělí na příznaky a cílovou proměnnou."""
    return rozdel_priznaky_a_cil(nacti_csv(cesta), cilovy_sloupec)


def uloz_model(model, cesta):
    """Uloží model (libovolný picklovatelný objekt) pomocí joblib."""
    cesta = Path(cesta)
    cesta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, cesta)


def nacti_ulozeny_model(cesta):
    """Načte model uložený funkcí `uloz_model`."""
    return joblib.load(Path(cesta))
