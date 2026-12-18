"""Run both evaluation protocols and write the results to results/.

    python src/run_experiments.py                 # hold-out with all models, CV with the classical models
    python src/run_experiments.py --no-neural     # classical models only, a few minutes
    python src/run_experiments.py --cv-neural     # networks in the CV as well (slow on a CPU: hours)

The hold-out run trains each network twice and takes about half an hour on a
laptop CPU, most of it for network 4 (500 epochs).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the thyroid package importable without installing it.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from thyroid.data import download, load  # noqa: E402
from thyroid.experiment import cross_validate, holdout, summarise  # noqa: E402


def main(argv=None) -> int:
    """Parse the options, run both protocols and write three CSV files to --out."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data"), help="folder for the UCI files (downloaded if missing)")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--repeats", type=int, default=3, help="repeats of 5-fold cross-validation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-neural", action="store_true", help="skip the four PyTorch networks")
    p.add_argument("--cv-neural", action="store_true", help="include the networks in cross-validation")
    args = p.parse_args(argv)

    # Load the records (downloading only if data/ is empty) and check them
    # against the published checksums.
    X, y = load(download(args.data))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(y)} records: " + ", ".join(f"{k} {v}" for k, v in y.value_counts().items()))

    # 1. The fixed 70/30 split used in 2023 -> holdout.csv
    hold = holdout(X, y, seed=args.seed, include_neural=not args.no_neural)
    hold.to_csv(out / "holdout.csv", index=False, float_format="%.4f")
    print("\nHold-out split (840 test rows)\n" + hold.round(4).to_string(index=False))

    # 2. Repeated stratified 5-fold cross-validation -> cv_folds.csv (every
    #    fold) and cv_summary.csv (mean and standard deviation per model).
    cv = cross_validate(X, y, seed=args.seed, n_repeats=args.repeats,
                        include_neural=args.cv_neural and not args.no_neural)
    cv.to_csv(out / "cv_folds.csv", index=False, float_format="%.4f")
    summary = summarise(cv)
    summary.to_csv(out / "cv_summary.csv", float_format="%.4f")
    print(f"\nRepeated stratified 5-fold CV ({args.repeats} repeats)\n" + summary.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
