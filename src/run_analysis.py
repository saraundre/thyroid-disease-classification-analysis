"""Extra analyses behind the technical report, written to results/analysis/.

    python src/run_analysis.py        # classical models only, about a minute on a laptop CPU

holdout_per_class.csv   precision, recall and F1 for every class and classical model, 2023 split
holdout_confusion.csv   confusion counts for every classical model, 2023 split
paired_folds.csv        head-to-head comparisons across the 15 cross-validation folds
hybrid_alpha.csv        the hybrid naive Bayes across blend weights, same 15 folds
hybrid_alpha_folds.csv  the same, fold by fold
rf_importance.csv       permutation importance of each feature for the random forest

Uses the same split, folds, preprocessing, SMOTE seeds and models as
run_experiments.py, and reads results/cv_folds.csv for the paired comparison.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make the thyroid package importable without installing it.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from imblearn.over_sampling import SMOTE  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split  # noqa: E402

from thyroid.data import CLASSES, FEATURES, Preprocessor, download, encode_labels, load  # noqa: E402
from thyroid.experiment import scores  # noqa: E402
from thyroid.models import HybridNB, classical_models  # noqa: E402

# Pairs compared fold by fold: (model A, model B, metric).
PAIRS = [
    ("Random forest", "Decision tree", "macro_f1"),
    ("Random forest", "MLP", "macro_f1"),
    ("Hybrid NB", "Logistic regression", "balanced_accuracy"),
    ("Hybrid NB", "LDA", "balanced_accuracy"),
    ("Hybrid NB", "Logistic regression", "hyperthyroid_recall"),
    ("Hybrid NB", "LDA", "hyperthyroid_recall"),
    ("Hybrid NB", "Random forest", "hyperthyroid_recall"),
]

ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.464, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def holdout_details(X_raw, y, seed):
    """Per-class scores and confusion counts for each classical model on the 2023 split."""
    Xtr_raw, Xte_raw, y_train, y_test = train_test_split(X_raw, y, test_size=0.30, random_state=109)
    prep = Preprocessor().fit(Xtr_raw)
    X_train, X_test = prep.transform(Xtr_raw), prep.transform(Xte_raw)
    X_bal, y_bal = SMOTE(random_state=seed).fit_resample(X_train, y_train)

    per_class, confusion, fitted = [], [], {}
    labels = list(range(len(CLASSES)))
    for name, model in classical_models(seed).items():
        model = clone(model).fit(X_bal, y_bal)
        pred = model.predict(X_test)
        fitted[name] = model
        p, r, f, n = precision_recall_fscore_support(y_test, pred, labels=labels, zero_division=0)
        for i, cls in enumerate(CLASSES):
            per_class.append({"model": name, "class": cls, "precision": p[i], "recall": r[i],
                              "f1": f[i], "patients": n[i], "found": int(((pred == i) & (y_test == i)).sum())})
        cm = confusion_matrix(y_test, pred, labels=labels)
        for i, true in enumerate(CLASSES):
            for j, predicted in enumerate(CLASSES):
                confusion.append({"model": name, "true": true, "predicted": predicted, "count": int(cm[i, j])})
        per_class.append({"model": name, "class": "macro F1 (check)", "f1": scores(y_test, pred)["macro_f1"]})
    return pd.DataFrame(per_class), pd.DataFrame(confusion), fitted["Random forest"], X_test, y_test


def rf_importance(rf, X_test, y_test, seed):
    """Drop in macro F1 on the test rows when one feature's values are shuffled, 20 shuffles each."""
    result = permutation_importance(
        rf, X_test, y_test, n_repeats=20, random_state=seed,
        scoring=lambda est, X, y: f1_score(y, est.predict(X), average="macro"))
    out = pd.DataFrame({"feature": FEATURES, "importance_mean": result.importances_mean,
                        "importance_std": result.importances_std})
    return out.sort_values("importance_mean", ascending=False)


def hybrid_alpha_sweep(X_raw, y, seed, n_repeats):
    """Cross-validated scores for the hybrid naive Bayes at each blend weight, on the same folds as run_experiments.py."""
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed)
    rows = []
    for k, (tr, te) in enumerate(folds.split(X_raw, y)):
        prep = Preprocessor().fit(X_raw.iloc[tr])
        X_train, X_test = prep.transform(X_raw.iloc[tr]), prep.transform(X_raw.iloc[te])
        X_bal, y_bal = SMOTE(random_state=seed + k).fit_resample(X_train, y[tr])
        settings = [(f"alpha {a:g}", a, 0.0658) for a in ALPHAS]
        # The Gaussian half alone with scikit-learn's default smoothing, to
        # separate the effect of the tuned smoothing from that of the split.
        settings.append(("alpha 0, default smoothing", 0.0, 1e-9))
        for label, alpha, smoothing in settings:
            pred = HybridNB(alpha=alpha, var_smoothing=smoothing).fit(X_bal, y_bal).predict(X_test)
            rows.append({"fold": k, "setting": label, **scores(y[te], pred)})
    cv = pd.DataFrame(rows)
    metrics = ["macro_f1", "balanced_accuracy", "hyperthyroid_recall", "accuracy"]
    return cv, cv.groupby("setting", sort=False)[metrics].agg(["mean", "std"])


def paired_folds(cv_folds: pd.DataFrame, pairs=PAIRS, column="model") -> pd.DataFrame:
    """For each pair, the mean difference A - B across folds and how many folds A wins, ties and loses."""
    rows = []
    for a, b, metric in pairs:
        wide = cv_folds.pivot(index="fold", columns=column, values=metric)
        d = wide[a] - wide[b]
        rows.append({"model_a": a, "model_b": b, "metric": metric, "mean_difference": d.mean(),
                     "a_wins": int((d > 1e-12).sum()), "ties": int((d.abs() <= 1e-12).sum()),
                     "b_wins": int((d < -1e-12).sum())})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    X_raw, y_names = load(download(args.data))
    y = encode_labels(y_names)
    out = Path(args.results) / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    per_class, confusion, rf, X_test, y_test = holdout_details(X_raw, y, args.seed)
    check = per_class["class"] == "macro F1 (check)"
    per_class[~check].astype({"patients": int, "found": int}).to_csv(
        out / "holdout_per_class.csv", index=False, float_format="%.4f")
    confusion.to_csv(out / "holdout_confusion.csv", index=False)
    print("Hold-out macro F1 (should match results/holdout.csv)")
    print(per_class[check][["model", "f1"]].round(4).to_string(index=False))

    imp = rf_importance(rf, X_test, y_test, args.seed)
    imp.to_csv(out / "rf_importance.csv", index=False, float_format="%.4f")
    print("\nRandom forest permutation importance (drop in macro F1)\n" + imp.round(4).to_string(index=False))

    sweep_folds, sweep = hybrid_alpha_sweep(X_raw, y, args.seed, args.repeats)
    sweep_folds.to_csv(out / "hybrid_alpha_folds.csv", index=False, float_format="%.4f")
    sweep.to_csv(out / "hybrid_alpha.csv", float_format="%.4f")
    print("\nHybrid naive Bayes by blend weight alpha\n" + sweep.round(3).to_string())

    # Does adding the Bernoulli half (alpha 0.464) beat the Gaussian half alone (alpha 0)?
    blend = [("alpha 0.464", "alpha 0", m) for m in ("macro_f1", "balanced_accuracy", "hyperthyroid_recall", "accuracy")]
    paired = pd.concat([paired_folds(pd.read_csv(Path(args.results) / "cv_folds.csv")),
                        paired_folds(sweep_folds, blend, column="setting")], ignore_index=True)
    paired.to_csv(out / "paired_folds.csv", index=False, float_format="%.4f")
    print("\nPaired comparisons across folds\n" + paired.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
