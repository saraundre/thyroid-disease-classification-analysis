"""Loading and preparing the UCI (Garavan Institute) thyroid records.

The two source files, allhypo.data and allhyper.data, describe the same 2,800
patients in the same order and differ only in their diagnosis column. They are
joined row by row into one three-class label: hypothyroid, hyperthyroid or
negative.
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

UCI_ZIP = "https://archive.ics.uci.edu/static/public/102/thyroid+disease.zip"
# SHA-256 of the two files as published by UCI (and as used in 2023). A moved
# or changed file fails loudly here instead of silently changing the results.
FILES = {
    "allhypo.data": "273bfa43c6ad226204cb42d17365143723786db447b074abb71a23a632c1ff53",
    "allhyper.data": "0f51a31e457233ce24b38a8ee4f47089a240e76af547eaa8595461be98e36f75",
}

RAW_COLUMNS = [
    "age", "sex", "on thyroxine", "query on thyroxine", "on antithyroid medication",
    "sick", "pregnant", "thyroid surgery", "I131 treatment", "query hypothyroid",
    "query hyperthyroid", "lithium", "goitre", "tumor", "hypopituitary", "psych",
    "TSH measured", "TSH", "T3 measured", "T3", "TT4 measured", "TT4",
    "T4U measured", "T4U", "FTI measured", "FTI", "TBG measured", "TBG",
    "referral source", "diagnosis",
]

# Hormone assays kept as features, and the transform that made each one closest
# to symmetric in the 2023 analysis. TT4 is left out: it is almost a linear
# function of FTI and T4U (FTI is computed from TT4 and T4U), which the
# variance inflation factors confirmed.
NUMERIC = {"age": np.sqrt, "TSH": np.log1p, "T3": np.sqrt, "T4U": np.log1p, "FTI": np.sqrt}

FLAGS = [
    "sex", "on thyroxine", "query on thyroxine", "on antithyroid medication", "sick",
    "pregnant", "thyroid surgery", "I131 treatment", "query hypothyroid",
    "query hyperthyroid", "lithium", "goitre", "tumor", "hypopituitary", "psych",
]

FEATURES = list(NUMERIC) + FLAGS  # 5 continuous then 15 binary, 20 in all
CLASSES = ["hyperthyroid", "hypothyroid", "negative"]  # alphabetical, as LabelEncoder sorts

HYPO = {"compensated hypothyroid", "primary hypothyroid", "secondary hypothyroid"}
HYPER = {"hyperthyroid", "T3 toxic", "goitre"}

MAX_PLAUSIBLE_AGE = 120


def download(data_dir: str | Path) -> Path:
    """Fetch the two source files from the UCI repository if they are not already there.

    The repository ships both files in data/, so this only runs when they
    have been deleted or a different folder is given.
    """
    data_dir = Path(data_dir)
    if all((data_dir / f).exists() for f in FILES):
        return data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(UCI_ZIP, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for name in FILES:
        (data_dir / name).write_bytes(archive.read(name))
    return data_dir


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, names=RAW_COLUMNS, na_values=["?"], index_col=False)
    diagnosis = df.pop("diagnosis").str.split("|", expand=True)
    df["diagnosis"] = diagnosis[0].str.rstrip(".")
    df["record"] = diagnosis[1].astype(int)
    return df


def verify(data_dir: str | Path) -> None:
    for name, expected in FILES.items():
        actual = hashlib.sha256((Path(data_dir) / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{name} does not match the published UCI file (SHA-256 {actual})")


def load(data_dir: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Return the 2,800 records as raw features and a three-class label."""
    data_dir = Path(data_dir)
    verify(data_dir)
    hypo = _read(data_dir / "allhypo.data")
    hyper = _read(data_dir / "allhyper.data")
    if not (hypo["record"].equals(hyper["record"])):
        raise ValueError("allhypo.data and allhyper.data are not in the same record order")

    label = np.where(
        hypo["diagnosis"].isin(HYPO), "hypothyroid",
        np.where(hyper["diagnosis"].isin(HYPER), "hyperthyroid", "negative"),
    )
    X = hypo[list(NUMERIC) + FLAGS].copy()
    y = pd.Series(label, name="label")
    return X, y


class Preprocessor(BaseEstimator, TransformerMixin):
    """Impute, transform and encode the raw columns into the 20 model features.

    Every statistic (medians for the assays, the most common value for the
    flags) is learned in fit() from the training rows only, so nothing about
    the test rows leaks into the features.
    """

    def fit(self, X: pd.DataFrame, y=None):
        clean = self._clean(X)
        self.medians_ = clean[list(NUMERIC)].median()
        self.modes_ = clean[FLAGS].mode().iloc[0]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        clean = self._clean(X)
        clean[list(NUMERIC)] = clean[list(NUMERIC)].fillna(self.medians_)
        clean[FLAGS] = clean[FLAGS].fillna(self.modes_)
        out = pd.DataFrame(index=clean.index)
        for name, fn in NUMERIC.items():
            out[name] = fn(clean[name].astype(float))
        out["sex"] = (clean["sex"] == "M").astype(float)
        for name in FLAGS[1:]:
            out[name] = (clean[name] == "t").astype(float)
        return out[FEATURES].to_numpy()

    @staticmethod
    def _clean(X: pd.DataFrame) -> pd.DataFrame:
        clean = X.copy()
        # One record gives an age of 455, a data-entry error. Treat it as missing.
        clean.loc[clean["age"] > MAX_PLAUSIBLE_AGE, "age"] = np.nan
        return clean


def encode_labels(y: pd.Series) -> np.ndarray:
    return y.map({name: i for i, name in enumerate(CLASSES)}).to_numpy()
