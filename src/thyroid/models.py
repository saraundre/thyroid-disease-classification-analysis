"""The classical classifiers, with the hyperparameters the 2023 grid searches selected."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

N_CONTINUOUS = 5  # the first five features are hormone assays and age; the rest are binary flags


class HybridNB(BaseEstimator, ClassifierMixin):
    """Gaussian naive Bayes on the continuous features, Bernoulli on the binary ones.

    Neither variant fits this data alone: Gaussian NB assumes every feature is
    normally distributed, which a yes/no flag never is, and Bernoulli NB
    ignores the size of a measurement. The two probability estimates are
    blended with weight alpha on the Bernoulli side. The continuous features
    are standardised first; the flags are rounded to 0 or 1, since
    oversampling can leave them fractional.
    """

    def __init__(self, alpha: float = 0.5, var_smoothing: float = 1e-9):
        self.alpha = alpha
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.scaler_ = StandardScaler().fit(X[:, :N_CONTINUOUS])
        self.gaussian_ = GaussianNB(var_smoothing=self.var_smoothing).fit(self._continuous(X), y)
        self.bernoulli_ = BernoulliNB().fit(X[:, N_CONTINUOUS:] > 0.5, y)
        self.classes_ = self.gaussian_.classes_
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        gaussian = self.gaussian_.predict_proba(self._continuous(X))
        bernoulli = self.bernoulli_.predict_proba(X[:, N_CONTINUOUS:] > 0.5)
        return (1 - self.alpha) * gaussian + self.alpha * bernoulli

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def _continuous(self, X):
        return self.scaler_.transform(X[:, :N_CONTINUOUS])


def classical_models(seed: int = 0) -> dict:
    """Name -> unfitted estimator. Scale-sensitive models get a StandardScaler in front."""
    scaled = lambda est: make_pipeline(StandardScaler(), est)  # noqa: E731
    return {
        "Decision tree": DecisionTreeClassifier(max_depth=12, random_state=seed),
        "Random forest": RandomForestClassifier(
            n_estimators=200, max_depth=18, max_features="sqrt", bootstrap=False,
            random_state=seed, n_jobs=1),
        "SVM (RBF)": scaled(SVC(C=1000, gamma="auto", random_state=seed)),
        "Gaussian NB": GaussianNB(),
        "Bernoulli NB": BernoulliNB(),
        "Hybrid NB": HybridNB(alpha=0.464, var_smoothing=0.0658),
        "Logistic regression": scaled(LogisticRegression(penalty=None, max_iter=1000)),
        "LDA": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "k-nearest neighbours": scaled(KNeighborsClassifier(n_neighbors=1, p=1.2)),
        "MLP": scaled(MLPClassifier(
            hidden_layer_sizes=(80, 69, 58, 47, 36, 25, 14), activation="tanh", alpha=0.1,
            max_iter=500, random_state=seed)),
    }


def fresh(model):
    return clone(model)
