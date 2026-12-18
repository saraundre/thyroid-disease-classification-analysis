"""Checks on data loading, preprocessing and the models. Run with: python -m unittest discover tests"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from thyroid.data import CLASSES, FEATURES, Preprocessor, _read, encode_labels, load  # noqa: E402
from thyroid.models import HybridNB, classical_models  # noqa: E402

DATA = ROOT / "data"


class Loading(unittest.TestCase):
    """Data loading and preprocessing, on the real UCI files in data/."""

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load(DATA)  # loaded once for all tests in this class

    def test_counts(self):
        """The joined label gives the known class sizes."""
        self.assertEqual(len(self.y), 2800)
        self.assertEqual(self.y.value_counts().to_dict(),
                         {"negative": 2503, "hypothyroid": 220, "hyperthyroid": 77})

    def test_independent_test_files(self):
        """The .test files give 972 patients, none of them in the .data files."""
        Xt, yt = load(DATA, test=True)
        self.assertEqual(yt.value_counts().to_dict(),
                         {"negative": 876, "hypothyroid": 71, "hyperthyroid": 25})
        records = lambda name: set(_read(DATA / name)["record"])  # noqa: E731
        self.assertFalse(records("allhypo.data") & records("allhypo.test"))

    def test_twenty_features(self):
        """Preprocessing gives 20 columns with no missing values left."""
        X = Preprocessor().fit(self.X).transform(self.X)
        self.assertEqual(X.shape, (2800, 20))
        self.assertEqual(len(FEATURES), 20)
        self.assertFalse(np.isnan(X).any())

    def test_flags_are_binary(self):
        """Every column after the first five is 0 or 1."""
        X = Preprocessor().fit(self.X).transform(self.X)
        self.assertTrue(set(np.unique(X[:, 5:])) <= {0.0, 1.0})

    def test_implausible_age_is_treated_as_missing(self):
        """The age of 455 is imputed, so no transformed age exceeds sqrt(120)."""
        X = Preprocessor().fit(self.X).transform(self.X)
        self.assertLess(X[:, 0].max(), np.sqrt(120) + 1e-9)

    def test_imputation_uses_training_rows_only(self):
        """Fill-in values depend on the rows passed to fit() and on no others."""
        train = self.X.iloc[:1000]
        prep = Preprocessor().fit(train)
        self.assertEqual(prep.medians_["TSH"], train["TSH"].median())
        # Changing rows outside the training set must not change what was learned.
        shifted = self.X.copy()
        shifted.loc[1000:, "TSH"] = 1e6
        self.assertEqual(Preprocessor().fit(shifted.iloc[:1000]).medians_["TSH"], prep.medians_["TSH"])
        self.assertNotEqual(Preprocessor().fit(shifted).medians_["TSH"], prep.medians_["TSH"])

    def test_label_encoding(self):
        """Class names map to their index in CLASSES."""
        self.assertEqual(CLASSES, sorted(CLASSES))
        self.assertEqual(list(encode_labels(self.y[:3])), [CLASSES.index(v) for v in self.y[:3]])


class Models(unittest.TestCase):
    """The models, on small random data shaped like the real features (5 continuous, 15 binary)."""

    def test_hybrid_nb_blends_two_models(self):
        """The blended probabilities have one column per class and sum to 1."""
        rng = np.random.default_rng(0)
        X = np.hstack([rng.normal(size=(60, 5)), rng.integers(0, 2, size=(60, 15))]).astype(float)
        y = np.repeat([0, 1, 2], 20)
        proba = HybridNB(alpha=0.5).fit(X, y).predict_proba(X)
        self.assertEqual(proba.shape, (60, 3))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)

    def test_every_classical_model_fits(self):
        """All ten classical models train and predict one label per row."""
        rng = np.random.default_rng(1)
        X = np.hstack([rng.normal(size=(90, 5)), rng.integers(0, 2, size=(90, 15))]).astype(float)
        y = np.repeat([0, 1, 2], 30)
        for name, model in classical_models().items():
            with self.subTest(model=name):
                self.assertEqual(model.fit(X, y).predict(X).shape, (90,))


if __name__ == "__main__":
    unittest.main()
