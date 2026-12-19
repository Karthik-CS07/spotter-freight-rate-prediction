"""Automated tests for Phase 6 October holdout evaluation safety and reproducibility."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.advanced_models import (
    build_estimator,
    ensure_positive_finite,
    get_phase5_model_specs,
    inverse_transform_target,
    transform_target,
)
from src.preprocessing import PreprocessingConfig, PreprocessingPipeline, load_train_data
from src.validation import get_holdout_split


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"


class TestOctoberHoldout(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_df = load_train_data(DATA_DIR)
        cls.pre_idx, cls.hold_idx = get_holdout_split(cls.train_df)
        cls.fit_df = cls.train_df.iloc[cls.pre_idx].copy()
        cls.hold_df = cls.train_df.iloc[cls.hold_idx].copy()

    def test_01_chronological_holdout_separation(self) -> None:
        dt_fit = pd.to_datetime(self.fit_df["date"])
        dt_hold = pd.to_datetime(self.hold_df["date"])
        self.assertLess(dt_fit.max(), dt_hold.min())
        self.assertEqual(str(dt_fit.min().date()), "2025-01-01")
        self.assertEqual(str(dt_fit.max().date()), "2025-09-30")
        self.assertEqual(str(dt_hold.min().date()), "2025-10-01")
        self.assertEqual(str(dt_hold.max().date()), "2025-10-31")
        self.assertEqual(len(set(self.pre_idx) & set(self.hold_idx)), 0)
        self.assertEqual(len(self.pre_idx) + len(self.hold_idx), len(self.train_df))

    def test_02_preprocessing_fit_only_on_train_no_leakage(self) -> None:
        pipe = PreprocessingPipeline(
            PreprocessingConfig(handle_negative_weights="abs", include_quote_signal=False)
        )
        pipe.fit(self.fit_df.drop(columns=["posted_rate"]))
        X_hold, hold_ids = pipe.transform(self.hold_df)
        self.assertNotIn("posted_rate", X_hold.columns)
        self.assertNotIn("load_id", X_hold.columns)
        self.assertNotIn("quote_signal", X_hold.columns)
        self.assertEqual(len(X_hold), len(self.hold_df))
        self.assertTrue((hold_ids.values == self.hold_df["load_id"].values).all())
        self.assertFalse(X_hold.isna().any().any())
        self.assertTrue(np.isfinite(X_hold.to_numpy(dtype=float)).all())

    def test_03_reproducible_finite_positive_predictions(self) -> None:
        pipe = PreprocessingPipeline(
            PreprocessingConfig(handle_negative_weights="abs", include_quote_signal=False)
        )
        X_tr, y_tr, _ = pipe.fit_transform_train(self.fit_df.head(1500))
        X_ho, _ = pipe.transform(self.hold_df.head(300))
        d_tr = self.fit_df.head(1500)["distance"].to_numpy(dtype=float)
        d_ho = self.hold_df.head(300)["distance"].to_numpy(dtype=float)

        spec = next(s for s in get_phase5_model_specs(42) if s.name == "hgb_l1_rpm")
        y_t = transform_target(y_tr, d_tr, spec.target_mode)
        p1 = ensure_positive_finite(
            inverse_transform_target(build_estimator(spec).fit(X_tr, y_t).predict(X_ho), d_ho, spec.target_mode)
        )
        p2 = ensure_positive_finite(
            inverse_transform_target(build_estimator(spec).fit(X_tr, y_t).predict(X_ho), d_ho, spec.target_mode)
        )
        self.assertEqual(len(p1), 300)
        self.assertTrue(np.isfinite(p1).all())
        self.assertTrue((p1 > 0).all())
        np.testing.assert_allclose(p1, p2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
