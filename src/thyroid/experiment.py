"""The evaluation protocols.

holdout  the 2023 design: one 70/30 split (random_state=109, 840 test rows),
         classical models trained on SMOTE-balanced data, networks on the
         original imbalanced data. The networks are also trained on the
         balanced data, so all models can be compared on equal terms.
cv       the comparison this repository argues for: repeated stratified
         5-fold cross-validation, with preprocessing and SMOTE fitted inside
         each training fold and every model trained on the same balanced data.
independent_test
         a final check on patients no model or setting has seen: train on
         all 2,800 .data patients, score once on the 972 .test patients.

In both, the test rows are never resampled and never used to fit the
preprocessing, so every score is measured on real, unseen patients.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from .data import CLASSES, Preprocessor, encode_labels
from .models import classical_models
from .neural import TorchClassifier, neural_models

HYPER = CLASSES.index("hyperthyroid")  # integer label of the rarest class


def scores(y_true, y_pred) -> dict:
    """The four metrics reported for every model.

    accuracy             share of all patients classified correctly; high even
                         for a model that ignores the rare classes
    balanced_accuracy    mean of the three per-class recalls
    macro_f1             mean of the three per-class F1 scores, the main ranking
    hyperthyroid_recall  share of hyperthyroid patients the model finds
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "hyperthyroid_recall": recall_score(y_true, y_pred, labels=[HYPER], average="macro"),
    }


def all_models(seed: int, include_neural: bool) -> dict:
    """Name -> unfitted model: the majority-class baseline, the classical models and, optionally, the networks."""
    # The baseline always answers "negative". Any model worth having must beat it.
    models = {"Majority class (baseline)": DummyClassifier(strategy="most_frequent")}
    models.update(classical_models(seed))
    if include_neural:
        models.update(neural_models(seed))
    return models


def _fit_predict(model, X_train, y_train, X_test):
    """Train a fresh copy of the model and return its predictions on X_test.

    A fresh copy keeps one fold's training from carrying over into the next.
    scikit-learn's clone() does not handle TorchClassifier, so that one is
    rebuilt from its settings instead.
    """
    model = clone(model) if not isinstance(model, TorchClassifier) else TorchClassifier(
        model.network, model.epochs, seed=model.seed)
    return model.fit(X_train, y_train).predict(X_test)


def holdout(X_raw: pd.DataFrame, y_raw: pd.Series, seed: int = 0, include_neural: bool = True) -> pd.DataFrame:
    """Score every model on the 2023 70/30 split. One row per model and training set."""
    y = encode_labels(y_raw)
    # Same split as 2023 (random_state=109), so results are directly comparable.
    Xtr_raw, Xte_raw, y_train, y_test = train_test_split(X_raw, y, test_size=0.30, random_state=109)
    # Preprocessing and SMOTE learn from the training rows only.
    prep = Preprocessor().fit(Xtr_raw)
    X_train, X_test = prep.transform(Xtr_raw), prep.transform(Xte_raw)
    X_bal, y_bal = SMOTE(random_state=seed).fit_resample(X_train, y_train)

    rows = []
    for name, model in all_models(seed, include_neural).items():
        # The baseline always sees the real class mix: on balanced data
        # "the most common class" means nothing. The networks run twice.
        if isinstance(model, DummyClassifier):
            settings = [False]
        elif isinstance(model, TorchClassifier):
            settings = [False, True]
        else:
            settings = [True]
        for balanced in settings:
            start = time.perf_counter()
            pred = _fit_predict(model, *(X_bal, y_bal) if balanced else (X_train, y_train), X_test)
            rows.append({"model": name, "trained_on": "SMOTE" if balanced else "original",
                         **scores(y_test, pred), "seconds": time.perf_counter() - start})
    return pd.DataFrame(rows)


def independent_test(X_raw: pd.DataFrame, y_raw: pd.Series, Xt_raw: pd.DataFrame, yt_raw: pd.Series,
                     seed: int = 0, include_neural: bool = True):
    """Train on all 2,800 .data patients and score once on the 972 .test patients.

    The same recipe as the hold-out protocol: preprocessing and SMOTE fitted
    on the training patients only, classical models on balanced data, the
    baseline on the real class mix, networks on both. No setting is chosen
    by looking at these patients. Returns the scores and each model's
    predictions, keyed by (model, trained_on).
    """
    y_train, y_test = encode_labels(y_raw), encode_labels(yt_raw)
    prep = Preprocessor().fit(X_raw)
    X_train, X_test = prep.transform(X_raw), prep.transform(Xt_raw)
    X_bal, y_bal = SMOTE(random_state=seed).fit_resample(X_train, y_train)

    rows, predictions = [], {}
    for name, model in all_models(seed, include_neural).items():
        if isinstance(model, DummyClassifier):
            settings = [False]
        elif isinstance(model, TorchClassifier):
            settings = [False, True]
        else:
            settings = [True]
        for balanced in settings:
            trained_on = "SMOTE" if balanced else "original"
            start = time.perf_counter()
            pred = _fit_predict(model, *(X_bal, y_bal) if balanced else (X_train, y_train), X_test)
            predictions[(name, trained_on)] = pred
            rows.append({"model": name, "trained_on": trained_on,
                         **scores(y_test, pred), "seconds": time.perf_counter() - start})
    return pd.DataFrame(rows), predictions, y_test


def cross_validate(X_raw: pd.DataFrame, y_raw: pd.Series, seed: int = 0, n_repeats: int = 3,
                   include_neural: bool = True, progress=print) -> pd.DataFrame:
    """Score every model on each fold of repeated stratified 5-fold cross-validation.

    Returns one row per fold and model (5 * n_repeats folds). "Stratified"
    keeps the share of each class the same in every fold, so each test fold
    holds about 15 of the 77 hyperthyroid patients.
    """
    y = encode_labels(y_raw)
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed)
    models = all_models(seed, include_neural)
    rows = []
    for k, (tr, te) in enumerate(folds.split(X_raw, y)):
        # Everything learned from data is refitted inside each fold, on that
        # fold's training rows. Fitting it once on all 2,800 rows would let
        # the test rows shape the features (data leakage).
        prep = Preprocessor().fit(X_raw.iloc[tr])
        X_train, X_test = prep.transform(X_raw.iloc[tr]), prep.transform(X_raw.iloc[te])
        # A different SMOTE seed per fold, so the synthetic rows are not
        # the same pattern repeated.
        X_bal, y_bal = SMOTE(random_state=seed + k).fit_resample(X_train, y[tr])
        for name, model in models.items():
            if isinstance(model, DummyClassifier):
                pred = _fit_predict(model, X_train, y[tr], X_test)
            else:
                pred = _fit_predict(model, X_bal, y_bal, X_test)
            rows.append({"fold": k, "model": name, **scores(y[te], pred)})
        progress(f"fold {k + 1}/{folds.get_n_splits()} done")
    return pd.DataFrame(rows)


def summarise(cv: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric across folds, best macro F1 first."""
    metrics = ["macro_f1", "balanced_accuracy", "hyperthyroid_recall", "accuracy"]
    out = cv.groupby("model", sort=False)[metrics].agg(["mean", "std"])
    return out.sort_values(("macro_f1", "mean"), ascending=False)
