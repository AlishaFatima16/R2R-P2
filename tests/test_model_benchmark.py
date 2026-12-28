"""All checks use the real, checksum-verified Tier A panel."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score

from advisory_model.benchmark import (
    TEST_START,
    candidates,
    development,
    expanding_folds,
    select,
)
from advisory_panel import feature_columns, load_panel


class TestModelSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = load_panel()
        cls.dev = development(cls.panel)

    def test_expanding_and_purged(self):
        previous = set()
        folds = list(expanding_folds(self.dev))
        self.assertEqual(len(folds), 4)
        for train, valid in folds:
            self.assertTrue(previous < set(train))
            previous = set(train)
            tr, va = self.dev.iloc[train], self.dev.iloc[valid]
            self.assertEqual(tr.label_window_end.max(), va.snapshot.min())
            self.assertTrue(set(train).isdisjoint(valid))
            self.assertLessEqual(va.label_window_end.max(), TEST_START)
            self.assertEqual(len(train), (self.dev.label_window_end <= va.snapshot.min()).sum())
            self.assertEqual(va.snapshot.dt.year.nunique(), 1)

    def test_no_held_out_inputs(self):
        self.assertLess(self.dev.snapshot.max(), TEST_START)
        self.assertEqual(self.dev.label_window_end.max(), TEST_START)
        with self.assertRaises(ValueError):
            list(expanding_folds(self.panel))
        pd.testing.assert_frame_equal(development(self.dev), self.dev)
        self.assertFalse(set(feature_columns()) & {
            "package", "label", "new_groups_in_window", "new_groups_backfilled", "snapshot",
            "label_window_end", "selection_biased", "tier", "package_entry",
        })

    def test_fold_preprocessing(self):
        train, _ = next(expanding_folds(self.dev))
        x = self.dev.iloc[train][feature_columns()]
        pipeline = dict(candidates())["logistic_C1.0"]
        pipeline.fit(x, self.dev.label.iloc[train])
        self.assertEqual(pipeline[1].n_samples_seen_, len(train))
        self.assertEqual(list(pipeline[0].statistics_), list(x.median()))

    def test_selection_and_saved_pipelines(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            info = select(self.panel, path)
            pred = pd.read_csv(path / "validation_predictions.csv", parse_dates=["snapshot"])
            self.assertFalse(pred.duplicated(["package", "snapshot"]).any())
            self.assertLess(pred.snapshot.max(), TEST_START)
            self.assertEqual(len(pred), (self.dev.snapshot.dt.year >= 2020).sum())
            scores = pd.read_csv(path / "fold_scores.csv")
            for row in scores.itertuples():
                fold = pred[pred.fold == row.fold]
                self.assertAlmostEqual(row.ap, average_precision_score(fold.label, fold[row.model]))
            means = scores.groupby("model").ap.mean()
            self.assertAlmostEqual(means[info["selected"]], means[list(dict(candidates()))].max())
            self.assertIn("persistence", means)
            self.assertEqual(info["best_overall"], means.idxmax())
            for family in info["family_models"]:
                fitted = joblib.load(path / f"{family}.joblib")
                self.assertEqual(list(fitted.feature_names_in_), feature_columns())
                probs = fitted.predict_proba(self.dev[feature_columns()])[:, 1]
                self.assertTrue(((probs >= 0) & (probs <= 1)).all())
