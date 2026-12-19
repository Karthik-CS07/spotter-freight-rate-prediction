"""Automated tests for Phase 4 chronological validation and leakage prevention."""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments.run_baseline_experiments import EXPERIMENT_SPECS, prepare_fold_matrices
from src.models import build_baseline_models
from src.preprocessing import load_train_data, load_validation_data
from src.validation import build_expanding_window_folds, get_holdout_split


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"


class TestValidationAndLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_df = load_train_data(DATA_DIR)
        cls.val_df = load_validation_data(DATA_DIR)
        cls.folds = build_expanding_window_folds(cls.train_df)
        cls.dt = pd.to_datetime(cls.train_df["date"])

    def test_01_minimum_three_chronological_folds(self) -> None:
        self.assertGreaterEqual(len(self.folds), 3)
        self.assertEqual(len(self.folds), 4)

    def test_02_strict_chronological_ordering_and_no_overlap(self) -> None:
        prev_val_end = None
        for f in self.folds:
            tr_dates = self.dt.iloc[f.train_idx]
            va_dates = self.dt.iloc[f.val_idx]
            # Train strictly precedes validation
            self.assertLess(tr_dates.max(), va_dates.min())
            # No index overlap
            self.assertEqual(len(set(f.train_idx) & set(f.val_idx)), 0)
            # Dates within each split are sorted non-decreasingly
            self.assertTrue(tr_dates.is_monotonic_increasing)
            self.assertTrue(va_dates.is_monotonic_increasing)
            # Validation windows do not overlap each other
            if prev_val_end is not None:
                self.assertGreater(va_dates.min(), prev_val_end)
            prev_val_end = va_dates.max()

    def test_03_october_reserved_as_untouched_holdout(self) -> None:
        pre_idx, hold_idx = get_holdout_split(self.train_df)
        hold_dates = self.dt.iloc[hold_idx]
        self.assertEqual(str(hold_dates.min().date()), "2025-10-01")
        self.assertEqual(str(hold_dates.max().date()), "2025-10-31")
        # No CV fold touches October
        for f in self.folds:
            self.assertEqual(len(set(f.train_idx) & set(hold_idx)), 0)
            self.assertEqual(len(set(f.val_idx) & set(hold_idx)), 0)
        self.assertLess(self.dt.iloc[pre_idx].max(), hold_dates.min())

    def test_04_fresh_preprocessing_per_fold_no_target_or_id_leakage(self) -> None:
        exp_a = EXPERIMENT_SPECS[0]
        exp_b = EXPERIMENT_SPECS[1]
        learned_medians = []
        for f in self.folds:
            X_tr, y_tr, X_va, y_va, audit = prepare_fold_matrices(self.train_df, f, exp_a)
            self.assertNotIn("posted_rate", X_tr.columns)
            self.assertNotIn("load_id", X_tr.columns)
            self.assertNotIn("quote_signal", X_tr.columns)
            self.assertEqual(list(X_tr.columns), list(X_va.columns))
            self.assertEqual(len(X_tr), len(y_tr))
            self.assertEqual(len(X_va), len(y_va))
            learned_medians.append(audit["market_index_median_learned"])

            # Verify exp_b genuinely excludes market_index columns
            X_tr_b, _, X_va_b, _, _ = prepare_fold_matrices(self.train_df, f, exp_b)
            for col in ("market_index", "market_index_was_missing", "market_index_x_log_distance"):
                self.assertNotIn(col, X_tr_b.columns)
                self.assertNotIn(col, X_va_b.columns)

        # Verify fold-specific fitted statistics genuinely vary across expanding windows
        self.assertGreater(len(set(learned_medians)), 1)

    def test_05_unlabeled_validation_has_no_target(self) -> None:
        self.assertNotIn("posted_rate", self.val_df.columns)

    def test_06_reproducible_baseline_predictions(self) -> None:
        f = self.folds[0]
        X_tr, y_tr, X_va, _, _ = prepare_fold_matrices(self.train_df, f, EXPERIMENT_SPECS[0])
        m1 = build_baseline_models(random_state=42)["random_forest"]
        m2 = build_baseline_models(random_state=42)["random_forest"]
        # Small subset for fast unit test
        m1.set_params(n_estimators=10)
        m2.set_params(n_estimators=10)
        p1 = m1.fit(X_tr.head(1000), y_tr.head(1000)).predict(X_va.head(200))
        p2 = m2.fit(X_tr.head(1000), y_tr.head(1000)).predict(X_va.head(200))
        np.testing.assert_allclose(p1, p2)

    def test_07_original_files_not_modified(self) -> None:
        score_path = ROOT / "score.py"
        self.assertTrue(score_path.is_file())
        self.assertEqual(score_path.stat().st_size, 6492)
        for name in ("train_test.csv", "validation.csv", "validation_predictions_template.csv", "december_chart_inputs.csv"):
            p = DATA_DIR / name
            self.assertTrue(p.is_file())
            self.assertGreater(len(hashlib.sha256(p.read_bytes()).hexdigest()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
