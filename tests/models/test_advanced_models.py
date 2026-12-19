"""Unit tests for Phase 5 advanced models, target transforms, and prediction safety."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.models.advanced_models import (
    MIN_POSITIVE_RATE,
    build_estimator,
    ensure_positive_finite,
    get_phase5_model_specs,
    inverse_transform_target,
    transform_target,
)
from src.preprocessing import PreprocessingConfig, PreprocessingPipeline, load_train_data
from src.validation import build_expanding_window_folds


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"


class TestAdvancedModels(unittest.TestCase):
    def test_01_log1p_expm1_round_trip(self) -> None:
        y = np.array([0.0, 57.22, 1250.5, 25533.0])
        d = np.array([100.0, 200.0, 500.0, 2000.0])
        y_t = transform_target(y, d, "log1p")
        np.testing.assert_allclose(y_t, np.log1p(y))
        y_inv = inverse_transform_target(y_t, d, "log1p")
        np.testing.assert_allclose(y_inv, y, rtol=1e-12, atol=1e-12)

    def test_02_log1p_rejects_negative_targets_and_overflow(self) -> None:
        with self.assertRaises(ValueError):
            transform_target(np.array([-10.0, 100.0]), np.array([100.0, 100.0]), "log1p")
        with self.assertRaises(ValueError):
            inverse_transform_target(np.array([25.0]), np.array([100.0]), "log1p")

    def test_03_rate_per_mile_round_trip(self) -> None:
        y = np.array([645.41, 1802.54, 4200.0])
        d = np.array([274.3, 967.8, 1950.0])
        y_t = transform_target(y, d, "rate_per_mile")
        np.testing.assert_allclose(y_t, y / d)
        y_inv = inverse_transform_target(y_t, d, "rate_per_mile")
        np.testing.assert_allclose(y_inv, y, rtol=1e-12, atol=1e-12)

    def test_04_invalid_and_nonpositive_distance_rejected(self) -> None:
        for bad_d in [0.0, -50.0, np.nan, np.inf, -np.inf]:
            with self.assertRaises(ValueError):
                transform_target(np.array([1000.0]), np.array([bad_d]), "rate_per_mile")
            with self.assertRaises(ValueError):
                inverse_transform_target(np.array([2.0]), np.array([bad_d]), "rate_per_mile")

    def test_05_ensure_positive_finite_safety_step(self) -> None:
        raw = np.array([-50.0, 0.0, 0.005, 1234.56])
        safe = ensure_positive_finite(raw)
        self.assertTrue(np.isfinite(safe).all())
        self.assertTrue((safe > 0).all())
        self.assertEqual(safe[0], MIN_POSITIVE_RATE)
        self.assertEqual(safe[1], MIN_POSITIVE_RATE)
        self.assertEqual(safe[2], MIN_POSITIVE_RATE)
        self.assertEqual(safe[3], 1234.56)

        with self.assertRaises(ValueError):
            ensure_positive_finite(np.array([100.0, np.nan]))
        with self.assertRaises(ValueError):
            ensure_positive_finite(np.array([100.0, np.inf]))

    def test_06_row_count_order_reproducibility_and_no_leakage(self) -> None:
        train_df = load_train_data(DATA_DIR)
        fold = build_expanding_window_folds(train_df)[0]
        f_tr = train_df.iloc[fold.train_idx].head(1200).copy()
        f_va = train_df.iloc[fold.val_idx].head(250).copy()

        pipe = PreprocessingPipeline(
            PreprocessingConfig(handle_negative_weights="abs", include_quote_signal=False)
        )
        X_tr, y_tr, _ = pipe.fit_transform_train(f_tr)
        X_va, _ = pipe.transform(f_va)
        self.assertNotIn("posted_rate", X_tr.columns)
        self.assertNotIn("load_id", X_tr.columns)
        self.assertNotIn("quote_signal", X_tr.columns)

        d_tr = f_tr["distance"].to_numpy(dtype=float)
        d_va = f_va["distance"].to_numpy(dtype=float)
        y_t = transform_target(y_tr, d_tr, "rate_per_mile")

        spec = next(s for s in get_phase5_model_specs(42) if s.name == "hgb_l1_rpm")
        m1 = build_estimator(spec)
        m2 = build_estimator(spec)
        p1 = ensure_positive_finite(inverse_transform_target(m1.fit(X_tr, y_t).predict(X_va), d_va, "rate_per_mile"))
        p2 = ensure_positive_finite(inverse_transform_target(m2.fit(X_tr, y_t).predict(X_va), d_va, "rate_per_mile"))

        self.assertEqual(len(p1), len(f_va))
        self.assertTrue(np.isfinite(p1).all())
        self.assertTrue((p1 > 0).all())
        np.testing.assert_allclose(p1, p2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
