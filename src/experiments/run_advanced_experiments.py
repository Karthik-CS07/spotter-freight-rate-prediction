"""Run Phase 5 advanced model & target-strategy comparison on exact Phase 4 folds.

Uses strictly expanding-window chronological folds (Jun, Jul, Aug, Sep 2025),
fits a fresh PreprocessingPipeline (exp_a_default: quote_signal excluded) inside
every fold, keeps October 2025 untouched, and never reads validation.csv or
december_chart_inputs.csv.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.models.advanced_models import (
    DEFAULT_RANDOM_STATE,
    build_estimator,
    get_phase5_model_specs,
    inverse_transform_target,
    transform_target,
)
from src.preprocessing import PreprocessingConfig, PreprocessingPipeline, load_train_data
from src.validation import build_expanding_window_folds


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "phase5"
CHARTS_DIR = REPORT_DIR / "charts"

PRIMARY = "#064A56"
SECONDARY = "#E07A5F"
TERTIARY = "#3D7A8A"
GRID_COLOR = "#D9E2E4"

# Phase 4 benchmark (exp_a_default)
PHASE4_BENCHMARK = {
    "extra_trees": {"mae_mean": 160.5530, "rmse_mean": 657.4932, "r2_mean": 0.8146},
    "ridge": {"mae_mean": 168.4549, "rmse_mean": 652.4118, "r2_mean": 0.8176},
}


def compute_segment_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    abs_err = np.abs(err)

    def _mae(mask: np.ndarray) -> float:
        return float(abs_err[mask].mean()) if mask.any() else float("nan")

    m_low = y_true < 2000.0
    m_mid = (y_true >= 2000.0) & (y_true <= 6500.0)
    m_high = y_true > 6500.0

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mean_bias": float(err.mean()),
        "mae_lt_2k": _mae(m_low),
        "mae_2k_6500": _mae(m_mid),
        "mae_gt_6500": _mae(m_high),
        "pct_underpred_gt_6500": float((err[m_high] < 0).mean() * 100.0) if m_high.any() else float("nan"),
        "count_gt_6500": int(m_high.sum()),
    }


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#9DAFB3",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )


def generate_charts(
    results_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    best_model: str,
    best_oof: pd.DataFrame,
) -> None:
    _configure_style()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Model comparison horizontal bar chart (Mean MAE ± Std vs Phase 4 benchmark)
    ordered = summary_df.sort_values("mae_mean", ascending=True).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    colors = [SECONDARY if m == best_model else PRIMARY for m in ordered["model"]]
    ax.barh(ordered["model"], ordered["mae_mean"], xerr=ordered["mae_std"], capsize=3, color=colors, alpha=0.9)
    ax.axvline(
        PHASE4_BENCHMARK["extra_trees"]["mae_mean"],
        color="#C0392B",
        linestyle="--",
        linewidth=1.6,
        label=f"Phase 4 ExtraTrees benchmark (${PHASE4_BENCHMARK['extra_trees']['mae_mean']:.2f})",
    )
    ax.set_title("Phase 5 Models: Mean MAE ± Std Across 4 Chronological Folds")
    ax.set_xlabel("Mean Absolute Error ($)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_model_mae_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Target mode comparison for HGB L2 vs L1
    hgb = summary_df[summary_df["model"].str.startswith("hgb_")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    modes = ["raw", "log1p", "rate_per_mile"]
    x = np.arange(len(modes))
    w = 0.35
    for idx, (loss, color) in enumerate([("l2", TERTIARY), ("l1", SECONDARY)]):
        vals_mae = [hgb[hgb["model"] == f"hgb_{loss}_{m if m != 'rate_per_mile' else 'rpm'}"]["mae_mean"].iloc[0] for m in modes]
        vals_rmse = [hgb[hgb["model"] == f"hgb_{loss}_{m if m != 'rate_per_mile' else 'rpm'}"]["rmse_mean"].iloc[0] for m in modes]
        axes[0].bar(x + (idx - 0.5) * w, vals_mae, width=w, color=color, label=f"HGB {loss.upper()}")
        axes[1].bar(x + (idx - 0.5) * w, vals_rmse, width=w, color=color, label=f"HGB {loss.upper()}")
    for ax, metric in zip(axes, ["Mean MAE ($)", "Mean RMSE ($)"]):
        ax.set_xticks(x)
        ax.set_xticklabels(modes)
        ax.set_ylabel(metric)
        ax.set_title(f"Target Transformation Impact: {metric}")
        ax.legend()
    fig.suptitle("HistGradientBoosting: Loss (L1 vs L2) × Target Strategy", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_target_strategy_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Fold-by-fold MAE for top 4 models + Ridge
    top_models = summary_df.sort_values("mae_mean").head(4)["model"].tolist()
    if "ridge_raw" not in top_models:
        top_models.append("ridge_raw")
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    palette = [SECONDARY, PRIMARY, TERTIARY, "#2C3E50", "#9DAFB3"]
    for i, m in enumerate(top_models):
        grp = results_df[results_df["model"] == m].sort_values("fold")
        ax.plot(grp["fold_name"], grp["mae"], marker="o", linewidth=2.1, color=palette[i % len(palette)], label=m)
    ax.set_title("Chronological Fold Stability: Top Phase 5 Models vs Ridge")
    ax.set_ylabel("MAE ($)")
    ax.set_xlabel("Validation Fold")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_fold_stability_top_models.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. Best model Actual vs Predicted + Residuals
    sample = best_oof.sample(min(len(best_oof), 6000), random_state=DEFAULT_RANDOM_STATE)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    axes[0].scatter(sample["y_true"], sample["y_pred"], s=8, alpha=0.22, color=PRIMARY, edgecolors="none")
    lim = max(float(sample["y_true"].max()), float(sample["y_pred"].max()))
    axes[0].plot([0, lim], [0, lim], linestyle="--", color=SECONDARY, linewidth=1.7)
    axes[0].set_title(f"Actual vs Predicted ({best_model})")
    axes[0].set_xlabel("Actual posted_rate ($)")
    axes[0].set_ylabel("Predicted posted_rate ($)")

    resid = np.clip(best_oof["y_pred"] - best_oof["y_true"], -2000, 2000)
    axes[1].hist(resid, bins=60, color=TERTIARY, alpha=0.85, edgecolor="white")
    axes[1].axvline(0, color=SECONDARY, linestyle="--", linewidth=1.6)
    axes[1].set_title("Residual Distribution (clipped ±$2,000)")
    axes[1].set_xlabel("Predicted − Actual ($)")
    axes[1].set_ylabel("Count")
    fig.suptitle(f"Best Phase 5 Model Diagnostics: {best_model}", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_best_model_diagnostics.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_train_data(ROOT / "data")
    folds = build_expanding_window_folds(train_df)
    specs = get_phase5_model_specs(DEFAULT_RANDOM_STATE)

    # Pre-build fold matrices with FRESH PreprocessingPipeline fitted ONLY on each fold's train set
    fold_data = []
    for fold in folds:
        fold_train = train_df.iloc[fold.train_idx].copy()
        fold_val = train_df.iloc[fold.val_idx].copy()
        pipe = PreprocessingPipeline(
            PreprocessingConfig(handle_negative_weights="abs", include_quote_signal=False)
        )
        X_tr, y_tr, _ = pipe.fit_transform_train(fold_train)
        X_va, _ = pipe.transform(fold_val)
        y_va = fold_val["posted_rate"].astype(float).to_numpy()
        d_tr = fold_train["distance"].astype(float).to_numpy()
        d_va = fold_val["distance"].astype(float).to_numpy()
        fold_data.append((fold, X_tr, y_tr.to_numpy(dtype=float), d_tr, X_va, y_va, d_va))
        print(
            f"Prepared {fold.name}: train={X_tr.shape}, val={X_va.shape}, "
            f"weight_med={pipe.cleaner.metadata()['weight_median']}"
        )

    rows: list[dict[str, Any]] = []
    oof_store: dict[str, list[pd.DataFrame]] = {}

    for spec in specs:
        t0 = time.time()
        print(f"\n--- {spec.name} ({spec.target_mode}) ---")
        for fold, X_tr, y_tr, d_tr, X_va, y_va, d_va in fold_data:
            y_tr_t = transform_target(y_tr, d_tr, spec.target_mode)
            est = build_estimator(spec)
            est.fit(X_tr, y_tr_t)
            pred_t = est.predict(X_va)
            y_pred = inverse_transform_target(pred_t, d_va, spec.target_mode)

            m = compute_segment_metrics(y_va, y_pred)
            rows.append(
                {
                    "model": spec.name,
                    "family": spec.family,
                    "target_mode": spec.target_mode,
                    "fold": fold.fold,
                    "fold_name": fold.name,
                    "train_rows": fold.train_rows,
                    "val_rows": fold.val_rows,
                    **m,
                }
            )
            oof_store.setdefault(spec.name, []).append(
                pd.DataFrame({"fold": fold.name, "y_true": y_va, "y_pred": y_pred})
            )
            print(
                f"  {fold.name}: MAE={m['mae']:7.2f} | RMSE={m['rmse']:7.2f} | "
                f"R2={m['r2']:+.4f} | bias={m['mean_bias']:+6.2f} | >6.5k MAE={m['mae_gt_6500']:7.1f}"
            )
        print(f"  Elapsed: {time.time() - t0:.1f}s")

    results_df = pd.DataFrame(rows)
    results_df.to_csv(REPORT_DIR / "phase5_results.csv", index=False)

    summary_df = (
        results_df.groupby(["model", "family", "target_mode"], as_index=False)
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            mean_bias=("mean_bias", "mean"),
            mae_lt_2k=("mae_lt_2k", "mean"),
            mae_2k_6500=("mae_2k_6500", "mean"),
            mae_gt_6500=("mae_gt_6500", "mean"),
            pct_underpred_gt_6500=("pct_underpred_gt_6500", "mean"),
        )
        .sort_values("mae_mean", ascending=True)
        .reset_index(drop=True)
    )
    summary_df.to_csv(REPORT_DIR / "phase5_summary.csv", index=False)

    best_row = summary_df.iloc[0]
    best_model = str(best_row["model"])
    best_oof = pd.concat(oof_store[best_model], ignore_index=True)

    generate_charts(results_df, summary_df, best_model, best_oof)

    config_out = {
        "random_state": DEFAULT_RANDOM_STATE,
        "python_version": sys.version,
        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "phase4_benchmark": PHASE4_BENCHMARK,
        "folds": [f.metadata() for f in folds],
        "models": [
            {
                "name": s.name,
                "family": s.family,
                "target_mode": s.target_mode,
                "description": s.description,
                "params": s.params,
            }
            for s in specs
        ],
        "best_model": {
            "model": best_model,
            "target_mode": str(best_row["target_mode"]),
            "mae_mean": float(best_row["mae_mean"]),
            "mae_std": float(best_row["mae_std"]),
            "rmse_mean": float(best_row["rmse_mean"]),
            "r2_mean": float(best_row["r2_mean"]),
            "mean_bias": float(best_row["mean_bias"]),
        },
    }
    (REPORT_DIR / "phase5_config.json").write_text(
        json.dumps(config_out, indent=2), encoding="utf-8"
    )

    print("\n=== PHASE 5 SUMMARY (sorted by Mean MAE) ===")
    print(
        summary_df[
            ["model", "mae_mean", "mae_std", "rmse_mean", "r2_mean", "mean_bias", "mae_gt_6500"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
