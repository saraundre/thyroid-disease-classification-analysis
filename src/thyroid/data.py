"""Loading and preparing the UCI (Garavan Institute) thyroid records.

The two source files, allhypo.data and allhyper.data, describe the same 2,800
patients in the same order and differ only in their diagnosis column. They are
joined row by row into one three-class label: hypothyroid, hyperthyroid or
negative.

UCI also ships allhypo.test and allhyper.test: 972 further patients in the
same format, none of whom appear in the .data files. They are used only for
the final independent test (run_uci_test.py), never for training or tuning.

Typical use:

    X_raw, y = load(download("data"))
    prep = Preprocessor().fit(X_raw_train)      # learn from training rows only
    X_train = prep.transform(X_raw_train)
    X_test = prep.transform(X_raw_test)
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# Source files
# ---------------------------------------------------------------------------

UCI_ZIP = "https://archive.ics.uci.edu/static/public/102/thyroid+disease.zip"

# SHA-256 of the files as published by UCI (the .data files are also those
# used in 2023). A moved or changed file fails loudly here instead of
# silently changing the results.
FILES = {
    "allhypo.data": "273bfa43c6ad226204cb42d17365143723786db447b074abb71a23a632c1ff53",
    "allhyper.data": "0f51a31e457233ce24b38a8ee4f47089a240e76af547eaa8595461be98e36f75",
}
TEST_FILES = {
    "allhypo.test": "4dc8a3964d76944ad84e7c242c7155684a3d603576245f2ed64e2c6d072d9422",
    "allhyper.test": "6a4812e382d013c3ebf6e06e21e84686aa78f1391cad4c75867c9bbcaf5d573b",
}

# The files have no header row. These are the 30 columns in file order, as
# listed in the UCI documentation. Each "... measured" column says whether the
# assay next to it was taken; the assay value itself is "?" when it was not.
RAW_COLUMNS = [
    "age", "sex", "on thyroxine", "query on thyroxine", "on antithyroid medication",
    "sick", "pregnant", "thyroid surgery", "I131 treatment", "query hypothyroid",
    "query hyperthyroid", "lithium", "goitre", "tumor", "hypopituitary", "psych",
    "TSH measured", "TSH", "T3 measured", "T3", "TT4 measured", "TT4",
    "T4U measured", "T4U", "FTI measured", "FTI", "TBG measured", "TBG",
    "referral source", "diagnosis",
]

# ---------------------------------------------------------------------------
# Features and classes
# ---------------------------------------------------------------------------

# Age and the hormone assays kept as features, each with the transform that
# made it closest to symmetric in the 2023 analysis. Left out:
#   TT4  almost a linear function of FTI and T4U (FTI is computed from TT4
#        and T4U), which the variance inflation factors confirmed.
#   TBG  missing for every patient.
# The "... measured" columns are also left out: once missing values are
# imputed, they only repeat whether a value was missing.
NUMERIC = {"age": np.sqrt, "TSH": np.log1p, "T3": np.sqrt, "T4U": np.log1p, "FTI": np.sqrt}

# Yes/no fields from the patient record. Sex is stored as M/F, the rest as t/f.
# Sex must stay first: Preprocessor.transform() encodes it separately.
FLAGS = [
    "sex", "on thyroxine", "query on thyroxine", "on antithyroid medication", "sick",
    "pregnant", "thyroid surgery", "I131 treatment", "query hypothyroid",
    "query hyperthyroid", "lithium", "goitre", "tumor", "hypopituitary", "psych",
]

# Feature order matters: models.HybridNB relies on the five continuous features
# coming first.
FEATURES = list(NUMERIC) + FLAGS  # 5 continuous then 15 binary, 20 in all
CLASSES = ["hyperthyroid", "hypothyroid", "negative"]  # alphabetical, as LabelEncoder sorts

# Diagnoses grouped into the two disease classes. Everything else is negative.
# "goitre" in allhyper is toxic goitre. "secondary toxic" (overactivity driven
# by the pituitary) occurs once, in allhyper.test only; the UCI notes list it
# with the hyperthyroid conditions.
HYPO = {"compensated hypothyroid", "primary hypothyroid", "secondary hypothyroid"}
HYPER = {"hyperthyroid", "T3 toxic", "goitre", "secondary toxic"}

MAX_PLAUSIBLE_AGE = 120


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def download(data_dir: str | Path) -> Path:
    """Fetch the four source files from the UCI repository if they are not already there.

    The repository ships all four in data/, so this only runs when they
    have been deleted or a different folder is given. Returns the folder.
    """
    data_dir = Path(data_dir)
    names = {**FILES, **TEST_FILES}
    if all((data_dir / f).exists() for f in names):
        return data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(UCI_ZIP, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for name in names:
        (data_dir / name).write_bytes(archive.read(name))
    return data_dir


def _read(path: Path) -> pd.DataFrame:
    """Read one source file into a DataFrame, with "?" read as missing.

    The last field holds both the diagnosis and the record number, for
    example "negative.|3733". It is split into a "diagnosis" column (trailing
    full stop removed) and an integer "record" column.
    """
    df = pd.read_csv(path, names=RAW_COLUMNS, na_values=["?"], index_col=False)
    diagnosis = df.pop("diagnosis").str.split("|", expand=True)
    df["diagnosis"] = diagnosis[0].str.rstrip(".")
    df["record"] = diagnosis[1].astype(int)
    return df


def verify(data_dir: str | Path, files: dict = FILES) -> None:
    """Raise ValueError if any of the given source files differs from the published UCI file."""
    for name, expected in files.items():
        actual = hashlib.sha256((Path(data_dir) / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{name} does not match the published UCI file (SHA-256 {actual})")


def load(data_dir: str | Path, test: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Return the records as raw features and a three-class label.

    test=False gives the 2,800 patients in the .data files, used for all
    training and model comparison. test=True gives the 972 patients in the
    .test files, kept for the final independent test.

    The features are returned unprocessed (missing values included), so that
    Preprocessor can be fitted on training rows only.
    """
    data_dir = Path(data_dir)
    suffix = "test" if test else "data"
    verify(data_dir, TEST_FILES if test else FILES)
    hypo = _read(data_dir / f"allhypo.{suffix}")
    hyper = _read(data_dir / f"allhyper.{suffix}")
    # The join below is by position, so first make sure row i is the same
    # patient in both files.
    if not (hypo["record"].equals(hyper["record"])):
        raise ValueError(f"allhypo.{suffix} and allhyper.{suffix} are not in the same record order")

    # allhypo gives the hypothyroid diagnosis and allhyper the hyperthyroid
    # one. No patient has a positive diagnosis in both files, so the order of
    # the two checks does not change any label.
    label = np.where(
        hypo["diagnosis"].isin(HYPO), "hypothyroid",
        np.where(hyper["diagnosis"].isin(HYPER), "hyperthyroid", "negative"),
    )
    # The feature columns are identical in both files; take them from either.
    X = hypo[list(NUMERIC) + FLAGS].copy()
    y = pd.Series(label, name="label")
    return X, y


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

class Preprocessor(BaseEstimator, TransformerMixin):
    """Impute, transform and encode the raw columns into the 20 model features.

    Every statistic (medians for the assays, the most common value for the
    flags) is learned in fit() from the training rows only, so nothing about
    the test rows leaks into the features.
    """

    def fit(self, X: pd.DataFrame, y=None):
        """Learn the fill-in values from the training rows. y is ignored."""
        clean = self._clean(X)
        # Medians rather than means: the hormone assays are heavily skewed.
        self.medians_ = clean[list(NUMERIC)].median()
        self.modes_ = clean[FLAGS].mode().iloc[0]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Return an (n_rows, 20) float array in FEATURES order."""
        clean = self._clean(X)
        # Fill gaps with the values learned in fit(), never with statistics
        # of the rows being transformed.
        clean[list(NUMERIC)] = clean[list(NUMERIC)].fillna(self.medians_)
        clean[FLAGS] = clean[FLAGS].fillna(self.modes_)

        out = pd.DataFrame(index=clean.index)
        # Continuous features: apply each column's symmetry transform.
        for name, fn in NUMERIC.items():
            out[name] = fn(clean[name].astype(float))
        # Binary features as 0.0 / 1.0: sex is 1 for male, every other flag
        # is 1 for "t" (true).
        out["sex"] = (clean["sex"] == "M").astype(float)
        for name in FLAGS[1:]:
            out[name] = (clean[name] == "t").astype(float)
        return out[FEATURES].to_numpy()

    @staticmethod
    def _clean(X: pd.DataFrame) -> pd.DataFrame:
        """Copy X and mark impossible values as missing, so they are imputed."""
        clean = X.copy()
        # One record gives an age of 455, a data-entry error. Treat it as missing.
        clean.loc[clean["age"] > MAX_PLAUSIBLE_AGE, "age"] = np.nan
        return clean


def encode_labels(y: pd.Series) -> np.ndarray:
    """Map class names to integers in CLASSES order: hyperthyroid 0, hypothyroid 1, negative 2."""
    return y.map({name: i for i, name in enumerate(CLASSES)}).to_numpy()
