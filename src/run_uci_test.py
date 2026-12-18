"""Final independent test on the UCI .test files, written to results/uci_test/.

    python src/run_uci_test.py                # all models, about 35 minutes on a laptop CPU
    python src/run_uci_test.py --no-neural    # classical models only, about a minute
    python src/run_uci_test.py --pairs-only   # recompute paired.csv from a saved predictions.csv

Every model is trained on the 2,800 patients in the .data files with the
settings used throughout, then scored once on the 972 patients in the .test
files. None of these patients was used to choose any setting, so this is the
cleanest estimate of how the models do on new patients.

scores.csv       the four metrics for every model, with 95% bootstrap intervals
per_class.csv    precision, recall and F1 per class, with patients found
confusion.csv    confusion counts for every model
paired.csv       paired bootstrap differences between selected models
predictions.csv  every model's prediction for every test patient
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

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support  # noqa: E402

from thyroid.data import CLASSES, download, load  # noqa: E402
from thyroid.experiment import independent_test, scores  # noqa: E402

N_BOOTSTRAP = 2000

# Paired comparisons: (model A, model B, metric). Both models are scored on
# the same resampled patients, so the interval is for the difference itself.
PAIRS = [
    ("Random forest", "Decision tree", "macro_f1"),
    ("Random forest", "MLP", "macro_f1"),
    ("Random forest", "k-nearest neighbours", "macro_f1"),
    ("Hybrid NB", "Logistic regression", "hyperthyroid_recall"),
    ("Hybrid NB", "LDA", "hyperthyroid_recall"),
    ("Hybrid NB", "Random forest", "hyperthyroid_recall"),
    ("Random forest", "NN 2: LSTM", "macro_f1"),
    ("Random forest", "NN 2: LSTM", "balanced_accuracy"),
    ("Random forest", "NN 2: LSTM", "hyperthyroid_recall"),
]
METRICS = ["accuracy", "balanced_accuracy", "macro_f1", "hyperthyroid_recall"]


def _fast_scores(y_true, y_pred, k: int) -> np.ndarray:
    """accuracy, balanced accuracy, macro F1, hyperthyroid recall from a confusion matrix.

    Equivalent to experiment.scores() (a class with no predictions gets
    precision 0), but fast enough to run thousands of times.
    """
    cm = np.bincount(k * y_true + y_pred, minlength=k * k).reshape(k, k).astype(float)
    tp, support, predicted = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(k), where=(precision + recall) > 0)
    present = support > 0
    return np.array([tp.sum() / cm.sum(), recall[present].mean(), f1.mean(), recall[CLASSES.index("hyperthyroid")]])


def bootstrap_intervals(y_true, y_pred, rng) -> dict:
    """95% intervals for each metric, from resampling the test patients with replacement.

    The generator is re-seeded for every model, so all models are scored on
    the same resamples and their intervals are comparable.
    """
    n, k = len(y_true), len(CLASSES)
    draws = np.array([_fast_scores(y_true[idx], y_pred[idx], k)
                      for idx in (rng.integers(0, n, n) for _ in range(N_BOOTSTRAP))])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    names = METRICS
    # Sanity check: on the full test set the fast scores match scikit-learn's.
    assert np.allclose(_fast_scores(y_true, y_pred, k), [scores(y_true, y_pred)[m] for m in names])
    out = {}
    for i, name in enumerate(names):
        out[f"{name}_low"], out[f"{name}_high"] = low[i], high[i]
    return out


def paired_differences(y_true, pred_a, pred_b, metric: str, rng) -> dict:
    """Difference A - B on the full test set, and its 95% bootstrap interval over shared resamples."""
    n, k, m = len(y_true), len(CLASSES), METRICS.index(metric)
    diffs = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        diffs.append(_fast_scores(y_true[idx], pred_a[idx], k)[m] - _fast_scores(y_true[idx], pred_b[idx], k)[m])
    observed = _fast_scores(y_true, pred_a, k)[m] - _fast_scores(y_true, pred_b, k)[m]
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"difference": observed, "low": low, "high": high}


def paired_table(y_test, smote: dict, seed: int) -> pd.DataFrame:
    """paired_differences() for every pair in PAIRS whose two models were run (all trained on SMOTE)."""
    return pd.DataFrame([{"model_a": a, "model_b": b, "metric": metric,
                          **paired_differences(y_test, smote[a], smote[b], metric, np.random.default_rng(seed))}
                         for a, b, metric in PAIRS if a in smote and b in smote])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "results" / "uci_test"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-neural", action="store_true", help="skip the four PyTorch networks")
    p.add_argument("--pairs-only", action="store_true",
                   help="skip training: recompute paired.csv from --out/predictions.csv")
    args = p.parse_args(argv)

    if args.pairs_only:
        saved = pd.read_csv(Path(args.out) / "predictions.csv")
        code = {name: i for i, name in enumerate(CLASSES)}
        y_test = saved["true"].map(code).to_numpy()
        smote = {col[:-len(" (SMOTE)")]: saved[col].map(code).to_numpy()
                 for col in saved.columns if col.endswith(" (SMOTE)")}
        paired = paired_table(y_test, smote, args.seed)
        paired.to_csv(Path(args.out) / "paired.csv", index=False, float_format="%.4f")
        print(paired.round(3).to_string(index=False))
        return 0

    data = download(args.data)
    X, y = load(data)
    Xt, yt = load(data, test=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"train {len(y)} patients, test {len(yt)}: " + ", ".join(f"{k} {v}" for k, v in yt.value_counts().items()))

    table, predictions, y_test = independent_test(X, y, Xt, yt, seed=args.seed, include_neural=not args.no_neural)

    labels = list(range(len(CLASSES)))
    intervals, per_class, confusion = [], [], []
    for (name, trained_on), pred in predictions.items():
        intervals.append(bootstrap_intervals(y_test, pred, np.random.default_rng(args.seed)))
        pr, rc, f1, n = precision_recall_fscore_support(y_test, pred, labels=labels, zero_division=0)
        cm = confusion_matrix(y_test, pred, labels=labels)
        for i, cls in enumerate(CLASSES):
            per_class.append({"model": name, "trained_on": trained_on, "class": cls, "precision": pr[i],
                              "recall": rc[i], "f1": f1[i], "patients": int(n[i]), "found": int(cm[i, i])})
            for j, predicted in enumerate(CLASSES):
                confusion.append({"model": name, "trained_on": trained_on, "true": cls,
                                  "predicted": predicted, "count": int(cm[i, j])})

    table = pd.concat([table, pd.DataFrame(intervals)], axis=1).sort_values("macro_f1", ascending=False)
    table.to_csv(out / "scores.csv", index=False, float_format="%.4f")
    pd.DataFrame(per_class).to_csv(out / "per_class.csv", index=False, float_format="%.4f")
    pd.DataFrame(confusion).to_csv(out / "confusion.csv", index=False)

    smote = {name: pred for (name, trained_on), pred in predictions.items() if trained_on == "SMOTE"}
    paired = paired_table(y_test, smote, args.seed)
    paired.to_csv(out / "paired.csv", index=False, float_format="%.4f")
    pd.DataFrame({"true": [CLASSES[i] for i in y_test],
                  **{f"{name} ({trained_on})": [CLASSES[i] for i in pred]
                     for (name, trained_on), pred in predictions.items()}}).to_csv(
        out / "predictions.csv", index=False)

    cols = ["model", "trained_on", "macro_f1", "macro_f1_low", "macro_f1_high", "balanced_accuracy",
            "hyperthyroid_recall", "accuracy"]
    print(table[cols].round(3).to_string(index=False))
    print("\nPaired differences (A - B) with 95% bootstrap intervals\n" + paired.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
