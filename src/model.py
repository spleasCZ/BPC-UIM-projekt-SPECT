"""Definice kandidátních modelů, ladění rozhodovacího prahu a export modelu.

Každý model je pipeline: předzpracování -> standardizace -> klasifikátor.
Pipeline je obalena `TunedThresholdClassifierCV`, který pomocí opakované
stratifikované křížové validace na trénovacích datech nastaví rozhodovací
práh tak, aby maximalizoval MCC (místo výchozího prahu 0,5, který je při
nevyvážených třídách nevhodný).
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, matthews_corrcoef
from sklearn.model_selection import RepeatedStratifiedKFold, TunedThresholdClassifierCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.predzpracovani import PredzpracovaniPerfuze

MCC_SCORER = make_scorer(matthews_corrcoef)


def vytvor_klasifikator(typ, parametry=None, seed=0):
    """Vytvoří (nenaučený) klasifikátor daného typu s danými hyperparametry."""
    p = dict(parametry or {})
    if typ == "LR":
        return LogisticRegression(class_weight="balanced", max_iter=10000, **p)
    if typ == "SVM":
        # pravděpodobnosti SVM pomocí Plattovy kalibrace (sigmoida) z vnitřní 5-fold CV
        return CalibratedClassifierCV(SVC(class_weight="balanced", random_state=seed, **p),
                                      method="sigmoid", cv=5, ensemble=False)
    if typ == "NB":
        return GaussianNB(**p)
    if typ == "kNN":
        return KNeighborsClassifier(**p)
    if typ == "RF":
        return RandomForestClassifier(class_weight="balanced_subsample", random_state=seed, n_jobs=1, **p)
    if typ == "ET":
        return ExtraTreesClassifier(class_weight="balanced_subsample", random_state=seed, n_jobs=1, **p)
    if typ == "MLP":
        return MLPClassifier(max_iter=5000, random_state=seed, **p)
    if typ == "VOTE":
        # soft voting: průměr pravděpodobností dílčích modelů
        clenove = [(nazev, vytvor_klasifikator(t, par, seed)) for nazev, t, par in
                   ((c["nazev"], c["typ"], c.get("parametry")) for c in p.pop("clenove"))]
        return VotingClassifier(clenove, voting="soft", **p)
    raise ValueError(f"Neznámý typ klasifikátoru: {typ!r}")


def vytvor_pipeline(typ, parametry=None, predzpracovani=None, seed=0):
    """Pipeline předzpracování -> standardizace -> klasifikátor."""
    return Pipeline([
        ("predzpracovani", PredzpracovaniPerfuze(random_state=seed, **(predzpracovani or {}))),
        ("standardizace", StandardScaler()),
        ("klasifikator", vytvor_klasifikator(typ, parametry, seed)),
    ])


def vytvor_model_s_prahem(pipeline, n_splits=5, n_repeats=5, seed=0):
    """Obalí pipeline laděním prahu na MCC (vnitřní opakovaná stratifikovaná CV)."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return TunedThresholdClassifierCV(pipeline, scoring=MCC_SCORER, cv=cv,
                                      response_method="predict_proba", store_cv_results=True)


def exportuj_model(model_s_prahem, metadata=None):
    """Rozloží naučený model na části, které používá `testing.py`.

    - predzpracovani: naučené předzpracování (ořez, imputace, odvozené příznaky, standardizace)
    - klasifikator:   naučený klasifikátor
    - prah:           rozhodovací práh pro pravděpodobnost třídy 1
    """
    pipeline = model_s_prahem.estimator_
    return {
        "predzpracovani": pipeline[:-1],
        "klasifikator": pipeline[-1],
        "prah": float(model_s_prahem.best_threshold_),
        "priznaky": list(pipeline.named_steps["predzpracovani"].priznaky_),
        "metadata": dict(metadata or {}),
    }


def predikuj_exportovanym(model, X_predzpracovane):
    """Predikce tříd 0/1 z již předzpracovaných dat (pravděpodobnost >= práh -> 1)."""
    pravdepodobnost = model["klasifikator"].predict_proba(X_predzpracovane)[:, 1]
    return (pravdepodobnost >= model["prah"]).astype(int)


def pravdepodobnost_exportovanym(model, X_predzpracovane):
    return np.asarray(model["klasifikator"].predict_proba(X_predzpracovane)[:, 1])
