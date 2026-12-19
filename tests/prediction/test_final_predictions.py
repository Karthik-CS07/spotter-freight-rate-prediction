"""Automated tests for Phase 7 final training outputs and integrity."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import (
    load_december_inputs,
    load_prediction_template,
    load_validation_data,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
VAL_OUT = ROOT / "validation_predictions.csv"
DEC_OUT = ROOT / "outputs" / "december_predictions.csv"
META_PATH = ROOT / "reports" / "phase7" / "phase7_metadata.json"


class TestFinalPredictions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.val_df = load_validation_data(DATA_DIR)
        cls.tmpl_df = load_prediction_template(DATA_DIR)
        cls.dec_in = load_december_inputs(DATA_DIR)
        cls.val_pred = pd.read_csv(VAL_OUT)
        cls.dec_pred = pd.read_csv(DEC_OUT)
        cls.meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    def test_01_metadata_training_counts_and_configs(self) -> None:
        self.assertEqual(self.meta["train_rows"], 48_000)
        self.assertEqual(self.meta["random_state"], 42)
        p = self.meta["primary_model"]
        c = self.meta["companion_december_model"]
        self.assertEqual(p["name"], "gbr_huber_rpm")
        self.assertEqual(p["config"], "exp_a_default")
        self.assertEqual(p["feature_count"], 51)
        self.assertNotIn("quote_signal", p["feature_names"])
        self.assertNotIn("posted_rate", p["feature_names"])
        self.assertNotIn("load_id", p["feature_names"])
        self.assertIn("market_index", p["feature_names"])

        self.assertEqual(c["name"], "gbr_huber_rpm")
        self.assertEqual(c["config"], "exp_b_no_market_index")
        self.assertEqual(c["feature_count"], 48)
        for col in ("market_index", "market_index_was_missing", "market_index_x_log_distance", "quote_signal"):
            self.assertNotIn(col, c["feature_names"])

    def test_02_validation_schema_count_and_id_alignment(self) -> None:
        self.assertEqual(list(self.val_pred.columns), ["load_id", "predicted_rate"])
        self.assertEqual(len(self.val_pred), 12_000)
        self.assertFalse(self.val_pred["load_id"].isna().any())
        self.assertFalse(self.val_pred["load_id"].duplicated().any())
        self.assertTrue((self.val_pred["load_id"].astype(str).values == self.tmpl_df["load_id"].astype(str).values).all())
        self.assertEqual(set(self.val_pred["load_id"].astype(str)), set(self.val_df["load_id"].astype(str)))

    def test_03_validation_predictions_finite_and_positive(self) -> None:
        vals = pd.to_numeric(self.val_pred["predicted_rate"], errors="raise").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(vals).all())
        self.assertTrue((vals > 0).all())

    def test_04_december_schema_count_and_row_alignment(self) -> None:
        expected_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
        self.assertEqual(list(self.dec_pred.columns), expected_cols)
        self.assertEqual(len(self.dec_pred), 31)
        for col in expected_cols[:-1]:
            self.assertTrue(
                (self.dec_pred[col].astype(str).values == self.dec_in[col].astype(str).values).all(),
                f"Mismatch in December column: {col}",
            )

    def test_05_december_predictions_finite_and_positive(self) -> None:
        vals = pd.to_numeric(self.dec_pred["predicted_rate"], errors="raise").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(vals).all())
        self.assertTrue((vals > 0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
