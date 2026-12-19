"""Unit tests for the Phase 3 preprocessing and feature-engineering pipeline."""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import (
    PreprocessingConfig,
    PreprocessingPipeline,
    load_december_inputs,
    load_train_data,
    load_validation_data,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestPreprocessingPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.csv_files = [
            DATA_DIR / "train_test.csv",
            DATA_DIR / "validation.csv",
            DATA_DIR / "validation_predictions_template.csv",
            DATA_DIR / "december_chart_inputs.csv",
        ]
        cls.hashes_before = {p.name: _sha256(p) for p in cls.csv_files}
        cls.train_df = load_train_data(DATA_DIR)
        cls.val_df = load_validation_data(DATA_DIR)
        cls.dec_df = load_december_inputs(DATA_DIR)

        cls.pipe = PreprocessingPipeline(
            PreprocessingConfig(handle_negative_weights="abs", include_quote_signal=False)
        )
        cls.X_train, cls.y_train, cls.train_ids = cls.pipe.fit_transform_train(cls.train_df)
        cls.X_val, cls.val_ids = cls.pipe.transform(cls.val_df)
        cls.X_dec, cls.dec_ids = cls.pipe.transform(cls.dec_df)

    def test_01_train_shape_and_target_separation(self) -> None:
        self.assertEqual(len(self.X_train), len(self.train_df))
        self.assertEqual(len(self.y_train), len(self.train_df))
        self.assertNotIn("posted_rate", self.X_train.columns)
        self.assertNotIn("load_id", self.X_train.columns)
        self.assertNotIn("quote_signal", self.X_train.columns)

    def test_02_validation_shape_and_ids_aligned(self) -> None:
        self.assertEqual(len(self.X_val), len(self.val_df))
        self.assertIsNotNone(self.val_ids)
        self.assertTrue((self.val_ids.values == self.val_df["load_id"].values).all())

    def test_03_december_shape_and_lookup(self) -> None:
        self.assertEqual(len(self.X_dec), 31)
        self.assertIsNone(self.dec_ids)
        # All 31 December rows should receive coords via training lookup
        self.assertEqual(int(self.X_dec["coords_from_lookup"].sum()), 31)
        # All 31 December rows have missing market_index flagged
        self.assertEqual(int(self.X_dec["market_index_was_missing"].sum()), 31)
        # Lexington -> Fort Wayne are known cities
        self.assertEqual(int(self.X_dec["pickup_is_unseen"].sum()), 0)
        self.assertEqual(int(self.X_dec["delivery_is_unseen"].sum()), 0)

    def test_04_unseen_cities_handled_without_error(self) -> None:
        self.assertGreater(int(self.X_val["pickup_is_unseen"].sum()), 0)
        self.assertGreater(int(self.X_val["delivery_is_unseen"].sum()), 0)
        unseen_rows = self.X_val[self.X_val["pickup_is_unseen"] == 1]
        self.assertTrue((unseen_rows["pickup_train_freq"] == 0.0).all())
        # Synthetic completely unseen city without coordinates
        synthetic = self.dec_df.head(1).copy()
        synthetic["pickup"] = "Neverland"
        synthetic["equipment"] = "Hovercraft"
        X_syn, _ = self.pipe.transform(synthetic)
        self.assertEqual(int(X_syn["pickup_is_unseen"].iloc[0]), 1)
        self.assertEqual(float(X_syn["equip_Dry_Van"].iloc[0]), 0.0)
        self.assertEqual(float(X_syn["equip_Flatbed"].iloc[0]), 0.0)
        self.assertEqual(float(X_syn["equip_Reefer"].iloc[0]), 0.0)

    def test_05_missing_values_handled(self) -> None:
        self.assertEqual(int(self.X_train["weight_was_missing"].sum()), 300)
        self.assertEqual(int(self.X_val["weight_was_missing"].sum()), 165)
        self.assertEqual(int(self.X_train["market_index_was_missing"].sum()), 374)
        self.assertEqual(int(self.X_val["market_index_was_missing"].sum()), 249)

    def test_06_negative_weights_handled_consistently(self) -> None:
        self.assertEqual(int(self.X_train["weight_was_negative"].sum()), 292)
        self.assertEqual(int(self.X_val["weight_was_negative"].sum()), 145)
        self.assertTrue((self.X_train["weight"] > 0).all())
        self.assertTrue((self.X_val["weight"] > 0).all())
        self.assertTrue((self.X_dec["weight"] > 0).all())

    def test_07_columns_match_across_datasets(self) -> None:
        self.assertEqual(list(self.X_train.columns), list(self.X_val.columns))
        self.assertEqual(list(self.X_train.columns), list(self.X_dec.columns))

    def test_08_no_nan_or_inf_anywhere(self) -> None:
        for name, df in [("train", self.X_train), ("val", self.X_val), ("dec", self.X_dec)]:
            self.assertFalse(df.isna().any().any(), f"NaN found in {name}")
            self.assertTrue(np.isfinite(df.to_numpy(dtype=float)).all(), f"Inf found in {name}")

    def test_09_optional_quote_signal_config(self) -> None:
        pipe_qs = PreprocessingPipeline(
            PreprocessingConfig(handle_negative_weights="abs", include_quote_signal=True)
        )
        X_tr_qs, _, _ = pipe_qs.fit_transform_train(self.train_df)
        X_va_qs, _ = pipe_qs.transform(self.val_df)
        X_de_qs, _ = pipe_qs.transform(self.dec_df)
        self.assertIn("quote_signal", X_tr_qs.columns)
        self.assertEqual(list(X_tr_qs.columns), list(X_va_qs.columns))
        self.assertEqual(list(X_tr_qs.columns), list(X_de_qs.columns))
        self.assertEqual(int(X_de_qs["quote_signal_was_missing"].sum()), 31)

    def test_10_original_csvs_unchanged(self) -> None:
        hashes_after = {p.name: _sha256(p) for p in self.csv_files}
        self.assertEqual(self.hashes_before, hashes_after)

    def test_11_no_target_leakage_on_fit_independence(self) -> None:
        # Fitting with posted_rate dropped must produce identical X_train (clean fit never reads target)
        pipe_no_target = PreprocessingPipeline(
            PreprocessingConfig(handle_negative_weights="abs", include_quote_signal=False)
        )
        pipe_no_target.fit(self.train_df.drop(columns=["posted_rate"]))
        X_tr_2, _ = pipe_no_target.transform(self.train_df.drop(columns=["posted_rate"]))
        pd.testing.assert_frame_equal(self.X_train, X_tr_2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
