"""Phase 7: Train final approved models on all 48,000 rows and generate outputs.

1. Primary model: gbr_huber_rpm + exp_a_default (51 features) -> validation_predictions.csv
2. Companion model: gbr_huber_rpm + exp_b_no_market_index (48 features) -> outputs/december_predictions.csv

Original files in data/ and score.py are NEVER modified. score.py is NOT executed here.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from src.models.advanced_models import (
    DEFAULT_RANDOM_STATE,
    MIN_POSITIVE_RATE,
    build_estimator,
    ensure_positive_finite,
    get_phase5_model_specs,
    inverse_transform_target,
    transform_target,
)
from src.preprocessing import (
    PreprocessingConfig,
    PreprocessingPipeline,
    load_december_inputs,
    load_prediction_template,
    load_train_data,
    load_validation_data,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports" / "phase7"

VALIDATION_OUTPUT_PATH = ROOT / "validation_predictions.csv"
DECEMBER_OUTPUT_PATH = OUTPUTS_DIR / "december_predictions.csv"

MARKET_INDEX_COLS = (
    "market_index",
    "market_index_was_missing",
    "market_index_x_log_distance",
)

EXPECTED_VAL_COLUMNS = ["load_id", "predicted_rate"]
EXPECTED_DEC_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]


def _pred_stats(arr: np.ndarray, safety_affected: int) -> dict[str, Any]:
    return {
        "count": int(len(arr)),
        "min": round(float(arr.min()), 4),
        "q25": round(float(np.quantile(arr, 0.25)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(arr.mean()), 4),
        "q75": round(float(np.quantile(arr, 0.75)), 4),
        "max": round(float(arr.max()), 4),
        "std": round(float(arr.std()), 4),
        "any_nan_or_inf": bool(not np.isfinite(arr).all()),
        "any_non_positive": bool((arr <= 0).any()),
        "safety_floor_affected_count": int(safety_affected),
    }


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_train_data(DATA_DIR)
    val_df = load_validation_data(DATA_DIR)
    template_df = load_prediction_template(DATA_DIR)
    dec_df = load_december_inputs(DATA_DIR)

    assert len(train_df) == 48_000, f"Expected 48,000 train rows, got {len(train_df)}"
    assert len(val_df) == 12_000, f"Expected 12,000 validation rows, got {len(val_df)}"
    assert len(template_df) == 12_000, f"Expected 12,000 template rows, got {len(template_df)}"
    assert len(dec_df) == 31, f"Expected 31 December rows, got {len(dec_df)}"

    spec = next(s for s in get_phase5_model_specs(DEFAULT_RANDOM_STATE) if s.name == "gbr_huber_rpm")
    d_train = train_df["distance"].astype(float).to_numpy()
    y_train = train_df["posted_rate"].astype(float).to_numpy()
    y_train_rpm = transform_target(y_train, d_train, spec.target_mode)

    # ------------------------------------------------------------------
    # 1. Primary Model: gbr_huber_rpm + exp_a_default (51 features)
    # ------------------------------------------------------------------
    t0 = time.time()
    print("=== Training Primary Model: gbr_huber_rpm (exp_a_default, 51 features) ===")
    pipe_primary = PreprocessingPipeline(
        PreprocessingConfig(handle_negative_weights="abs", include_quote_signal=False)
    )
    X_train_primary, _, _ = pipe_primary.fit_transform_train(train_df)
    X_val_primary, val_ids = pipe_primary.transform(val_df)
    assert X_train_primary.shape == (48_000, 51)
    assert X_val_primary.shape == (12_000, 51)
    assert "quote_signal" not in X_train_primary.columns
    assert "posted_rate" not in X_train_primary.columns
    assert "load_id" not in X_train_primary.columns

    primary_model = build_estimator(spec)
    primary_model.fit(X_train_primary, y_train_rpm)

    d_val = val_df["distance"].astype(float).to_numpy()
    val_raw_pred = inverse_transform_target(
        primary_model.predict(X_val_primary), d_val, spec.target_mode
    )
    val_safety_affected = int((val_raw_pred < MIN_POSITIVE_RATE).sum())
    val_pred = ensure_positive_finite(val_raw_pred, min_rate=MIN_POSITIVE_RATE)
    primary_elapsed = time.time() - t0

    # Align strictly to template load_id order
    pred_lookup = pd.DataFrame({"load_id": val_ids.astype(str).values, "predicted_rate": val_pred})
    val_out = template_df[["load_id"]].copy()
    val_out["load_id"] = val_out["load_id"].astype(str)
    val_out = val_out.merge(pred_lookup, on="load_id", how="left", validate="one_to_one")
    assert list(val_out.columns) == EXPECTED_VAL_COLUMNS
    assert len(val_out) == 12_000
    assert (val_out["load_id"].values == template_df["load_id"].astype(str).values).all()
    assert val_out["predicted_rate"].notna().all()
    assert np.isfinite(val_out["predicted_rate"].to_numpy()).all()
    assert (val_out["predicted_rate"] > 0).all()

    val_out.to_csv(VALIDATION_OUTPUT_PATH, index=False)
    print(f"Saved {VALIDATION_OUTPUT_PATH} ({len(val_out):,} rows) in {primary_elapsed:.1f}s")

    # ------------------------------------------------------------------
    # 2. Companion December Model: gbr_huber_rpm + exp_b_no_market_index (48 features)
    # ------------------------------------------------------------------
    t1 = time.time()
    print("\n=== Training Companion December Model: gbr_huber_rpm (exp_b_no_market_index, 48 features) ===")
    pipe_dec = PreprocessingPipeline(
        PreprocessingConfig(handle_negative_weights="abs", include_quote_signal=False)
    )
    X_train_dec_full, _, _ = pipe_dec.fit_transform_train(train_df)
    X_dec_full, dec_ids = pipe_dec.transform(dec_df)
    assert dec_ids is None

    drop_cols = [c for c in MARKET_INDEX_COLS if c in X_train_dec_full.columns]
    X_train_dec = X_train_dec_full.drop(columns=drop_cols)
    X_dec = X_dec_full.drop(columns=drop_cols)
    assert X_train_dec.shape == (48_000, 48)
    assert X_dec.shape == (31, 48)
    for col in MARKET_INDEX_COLS:
        assert col not in X_train_dec.columns
        assert col not in X_dec.columns
    assert "quote_signal" not in X_train_dec.columns

    dec_model = build_estimator(spec)
    dec_model.fit(X_train_dec, y_train_rpm)

    d_dec = dec_df["distance"].astype(float).to_numpy()
    dec_raw_pred = inverse_transform_target(
        dec_model.predict(X_dec), d_dec, spec.target_mode
    )
    dec_safety_affected = int((dec_raw_pred < MIN_POSITIVE_RATE).sum())
    dec_pred = ensure_positive_finite(dec_raw_pred, min_rate=MIN_POSITIVE_RATE)
    dec_elapsed = time.time() - t1

    # Preserve original 6 December input columns and order exactly
    dec_out = dec_df[EXPECTED_DEC_COLUMNS[:-1]].copy()
    dec_out["predicted_rate"] = dec_pred
    assert list(dec_out.columns) == EXPECTED_DEC_COLUMNS
    assert len(dec_out) == 31
    assert dec_out["predicted_rate"].notna().all()
    assert np.isfinite(dec_out["predicted_rate"].to_numpy()).all()
    assert (dec_out["predicted_rate"] > 0).all()

    dec_out.to_csv(DECEMBER_OUTPUT_PATH, index=False)
    print(f"Saved {DECEMBER_OUTPUT_PATH} ({len(dec_out):,} rows) in {dec_elapsed:.1f}s")

    # ------------------------------------------------------------------
    # Save reproducible run metadata
    # ------------------------------------------------------------------
    val_stats = _pred_stats(val_out["predicted_rate"].to_numpy(), val_safety_affected)
    dec_stats = _pred_stats(dec_out["predicted_rate"].to_numpy(), dec_safety_affected)

    meta = {
        "python_version": sys.version,
        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "random_state": DEFAULT_RANDOM_STATE,
        "train_rows": int(len(train_df)),
        "primary_model": {
            "name": spec.name,
            "config": "exp_a_default",
            "target_mode": spec.target_mode,
            "params": spec.params,
            "feature_count": int(X_train_primary.shape[1]),
            "feature_names": list(X_train_primary.columns),
            "elapsed_sec": round(primary_elapsed, 2),
            "output_path": str(VALIDATION_OUTPUT_PATH),
            "output_columns": EXPECTED_VAL_COLUMNS,
            "template_order_exact_match": True,
            "stats": val_stats,
        },
        "companion_december_model": {
            "name": spec.name,
            "config": "exp_b_no_market_index",
            "target_mode": spec.target_mode,
            "params": spec.params,
            "feature_count": int(X_train_dec.shape[1]),
            "dropped_columns": list(drop_cols),
            "feature_names": list(X_train_dec.columns),
            "elapsed_sec": round(dec_elapsed, 2),
            "output_path": str(DECEMBER_OUTPUT_PATH),
            "output_columns": EXPECTED_DEC_COLUMNS,
            "stats": dec_stats,
            "rationale": "Schema-compatible companion model used solely because december_chart_inputs.csv omits market_index.",
        },
        "safety_step": {
            "function": "ensure_positive_finite",
            "min_positive_rate": MIN_POSITIVE_RATE,
        },
    }
    meta_path = REPORT_DIR / "phase7_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved metadata to {meta_path}")
    print("\n=== Validation Prediction Stats ===")
    print(json.dumps(val_stats, indent=2))
    print("\n=== December Prediction Stats ===")
    print(json.dumps(dec_stats, indent=2))


if __name__ == "__main__":
    main()
