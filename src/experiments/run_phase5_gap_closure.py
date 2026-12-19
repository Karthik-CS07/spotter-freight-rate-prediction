"""Phase 5 Gap Closure: controlled feature ablations & equal-weight ensembles.

Runs strictly on the exact 4 Phase 4 expanding-window chronological folds (Jun–Sep 2025),
fits a fresh PreprocessingPipeline inside every fold, keeps October 2025 untouched, and
never reads validation.csv or december_chart_inputs.csv.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.models.advanced_models import (
    DEFAULT_RANDOM_STATE,
    MIN_POSITIVE_RATE,
    build_estimator,
    ensure_positive_finite,
    get_phase5_model_specs,
    inverse_transform_target,
    transform_target,
)
from src.models.baseline_models import build_baseline_models
from src.preprocessing import PreprocessingConfig, PreprocessingPipeline, load_train_data
from src.validation import build_expanding_window_folds


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "phase5"

MARKET_INDEX_COLS = (
    "market_index",
    "market_index_was_missing",
    "market_index_x_log_distance",
)

ABLATION_CONFIGS = [
    {
        "name": "exp_a_default",
        "handle_negative_weights": "abs",
        "include_quote_signal": False,
        "exclude_market_index": False,
    },
    {
        "name": "exp_b_no_market_index",
        "handle_negative_weights": "abs",
        "include_quote_signal": False,
        "exclude_market_index": True,
    },
    {
        "name": "exp_c_signed_weights",
        "handle_negative_weights": "keep",
        "include_quote_signal": False,
        "exclude_market_index": False,
    },
]


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mean_bias": float((y_pred - y_true).mean()),
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_train_data(ROOT / "data")
    folds = build_expanding_window_folds(train_df)

    all_specs = {s.name: s for s in get_phase5_model_specs(DEFAULT_RANDOM_STATE)}
    target_models = ["gbr_huber_rpm", "hgb_l1_rpm"]

    ablation_rows: list[dict[str, Any]] = []
    # Store default-feature fold predictions for equal-weight ensemble checks
    default_preds: dict[str, dict[str, np.ndarray]] = {}
    fold_y_true: dict[str, np.ndarray] = {}

    for cfg in ABLATION_CONFIGS:
        exp_name = cfg["name"]
        print(f"\n=== Gap-Closure Ablation: {exp_name} ===")
        for fold in folds:
            t0 = time.time()
            fold_train = train_df.iloc[fold.train_idx].copy()
            fold_val = train_df.iloc[fold.val_idx].copy()

            pipe = PreprocessingPipeline(
                PreprocessingConfig(
                    handle_negative_weights=cfg["handle_negative_weights"],
                    include_quote_signal=cfg["include_quote_signal"],
                )
            )
            X_tr, y_tr_s, _ = pipe.fit_transform_train(fold_train)
            X_va, _ = pipe.transform(fold_val)
            if cfg["exclude_market_index"]:
                drop_cols = [c for c in MARKET_INDEX_COLS if c in X_tr.columns]
                X_tr = X_tr.drop(columns=drop_cols)
                X_va = X_va.drop(columns=drop_cols)

            y_tr = y_tr_s.to_numpy(dtype=float)
            y_va = fold_val["posted_rate"].astype(float).to_numpy()
            d_tr = fold_train["distance"].astype(float).to_numpy()
            d_va = fold_val["distance"].astype(float).to_numpy()
            fold_y_true[fold.name] = y_va

            for m_name in target_models:
                spec = all_specs[m_name]
                y_tr_t = transform_target(y_tr, d_tr, spec.target_mode)
                est = build_estimator(spec)
                est.fit(X_tr, y_tr_t)
                raw_pred = inverse_transform_target(est.predict(X_va), d_va, spec.target_mode)
                pred = ensure_positive_finite(raw_pred, min_rate=MIN_POSITIVE_RATE)

                m = _metrics(y_va, pred)
                ablation_rows.append(
                    {
                        "phase_stage": "gap_closure_ablation",
                        "experiment": exp_name,
                        "model": m_name,
                        "fold": fold.fold,
                        "fold_name": fold.name,
                        "feature_count": int(X_tr.shape[1]),
                        **m,
                    }
                )
                if exp_name == "exp_a_default":
                    default_preds.setdefault(m_name, {})[fold.name] = pred
                print(
                    f"  {fold.name} | {m_name:<14s} | MAE={m['mae']:7.2f} | RMSE={m['rmse']:7.2f} | R2={m['r2']:+.4f}"
                )

            # Also fit ExtraTrees baseline on default features for blend_50_gbr_et
            if exp_name == "exp_a_default":
                et = build_baseline_models(random_state=DEFAULT_RANDOM_STATE)["extra_trees"]
                et.fit(X_tr, y_tr)
                et_pred = ensure_positive_finite(et.predict(X_va), min_rate=MIN_POSITIVE_RATE)
                default_preds.setdefault("extra_trees_baseline", {})[fold.name] = et_pred
                m_et = _metrics(y_va, et_pred)
                ablation_rows.append(
                    {
                        "phase_stage": "gap_closure_ensemble_base",
                        "experiment": exp_name,
                        "model": "extra_trees_baseline",
                        "fold": fold.fold,
                        "fold_name": fold.name,
                        "feature_count": int(X_tr.shape[1]),
                        **m_et,
                    }
                )
                print(
                    f"  {fold.name} | extra_trees_b  | MAE={m_et['mae']:7.2f} | RMSE={m_et['rmse']:7.2f} | R2={m_et['r2']:+.4f} ({time.time()-t0:.1f}s)"
                )

    # Equal-weight ensembles (fixed 50/50 — zero outer-fold weight optimization)
    ensemble_rows: list[dict[str, Any]] = []
    blends = [
        ("blend_50_gbr_hgb", "gbr_huber_rpm", "hgb_l1_rpm"),
        ("blend_50_gbr_et", "gbr_huber_rpm", "extra_trees_baseline"),
    ]
    print("\n=== Gap-Closure Equal-Weight Ensembles (exp_a_default) ===")
    for blend_name, m1, m2 in blends:
        for fold in folds:
            y_va = fold_y_true[fold.name]
            p_blend = ensure_positive_finite(
                0.5 * default_preds[m1][fold.name] + 0.5 * default_preds[m2][fold.name],
                min_rate=MIN_POSITIVE_RATE,
            )
            m = _metrics(y_va, p_blend)
            ensemble_rows.append(
                {
                    "phase_stage": "gap_closure_ensemble",
                    "experiment": "exp_a_default",
                    "model": blend_name,
                    "fold": fold.fold,
                    "fold_name": fold.name,
                    "feature_count": 51,
                    **m,
                }
            )
            print(
                f"  {fold.name} | {blend_name:<18s} | MAE={m['mae']:7.2f} | RMSE={m['rmse']:7.2f} | R2={m['r2']:+.4f}"
            )

    # Save clearly labeled advanced_model_results.csv (original Phase 5 + gap-closure)
    orig_df = pd.read_csv(REPORT_DIR / "phase5_results.csv")
    orig_tagged = orig_df.assign(
        phase_stage="phase5_original",
        experiment="exp_a_default",
        feature_count=51,
    )[["phase_stage", "experiment", "model", "fold", "fold_name", "feature_count", "mae", "rmse", "r2", "mean_bias"]]

    gap_df = pd.DataFrame(ablation_rows + ensemble_rows)
    combined_df = pd.concat([orig_tagged, gap_df], ignore_index=True)
    combined_df.to_csv(REPORT_DIR / "advanced_model_results.csv", index=False)

    ablation_summary = (
        pd.DataFrame(ablation_rows)
        .query("phase_stage == 'gap_closure_ablation'")
        .groupby(["experiment", "model", "feature_count"], as_index=False)
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            r2_mean=("r2", "mean"),
        )
        .sort_values(["model", "mae_mean"])
    )
    ablation_summary.to_csv(REPORT_DIR / "gap_closure_ablation_summary.csv", index=False)

    # Ensemble comparison summary (including individual components)
    comp_df = gap_df[
        gap_df["model"].isin(
            ["gbr_huber_rpm", "hgb_l1_rpm", "extra_trees_baseline", "blend_50_gbr_hgb", "blend_50_gbr_et"]
        )
        & (gap_df["experiment"] == "exp_a_default")
    ]
    ensemble_summary = (
        comp_df.groupby(["model"], as_index=False)
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            r2_mean=("r2", "mean"),
        )
        .sort_values("mae_mean")
    )
    ensemble_summary.to_csv(REPORT_DIR / "gap_closure_ensemble_results.csv", index=False)

    # Write consolidated experiment_config.json
    orig_cfg = json.loads((REPORT_DIR / "phase5_config.json").read_text(encoding="utf-8"))
    exp_cfg = {
        "random_state": DEFAULT_RANDOM_STATE,
        "python_version": sys.version,
        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "prediction_safety": {
            "min_positive_rate": MIN_POSITIVE_RATE,
            "max_log1p_exp_input": 20.0,
            "distance_validation": "strictly finite and > 0 (raises ValueError otherwise)",
            "note": "ensure_positive_finite() is applied strictly to predictions, never to training targets.",
        },
        "folds": orig_cfg["folds"],
        "reserved_holdout": {"start": "2025-10-01", "end": "2025-10-31", "rows": 4853},
        "original_phase5_models": orig_cfg["models"],
        "gap_closure_ablations": {
            "models": target_models,
            "experiments": ABLATION_CONFIGS,
        },
        "gap_closure_ensembles": [
            {"name": name, "components": [m1, m2], "weights": [0.5, 0.5], "tuning": "none (fixed equal-weight)"}
            for name, m1, m2 in blends
        ],
    }
    (REPORT_DIR / "experiment_config.json").write_text(json.dumps(exp_cfg, indent=2), encoding="utf-8")

    print("\n=== GAP-CLOSURE ABLATION SUMMARY ===")
    print(ablation_summary.to_string(index=False))
    print("\n=== GAP-CLOSURE ENSEMBLE SUMMARY ===")
    print(ensemble_summary.to_string(index=False))


if __name__ == "__main__":
    main()
