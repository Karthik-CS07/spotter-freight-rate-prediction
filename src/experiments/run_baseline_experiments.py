"""Run Phase 4 chronological baseline experiments with zero preprocessing leakage.

For every (experiment, fold):
    1. Instantiates a fresh PreprocessingPipeline.
    2. Fits it strictly on fold training rows.
    3. Transforms fold training and fold validation rows.
    4. Fits each baseline model only on transformed fold training data.
    5. Computes MAE, RMSE, and R^2 on fold validation data (actual posted_rate).

Never reads data/validation.csv or data/december_chart_inputs.csv for training or metrics.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.models import build_baseline_models, get_baseline_params
from src.preprocessing import PreprocessingConfig, PreprocessingPipeline, load_train_data
from src.validation import ChronologicalFold, build_expanding_window_folds


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "phase4"
CHARTS_DIR = REPORT_DIR / "charts"
RANDOM_STATE = 42

MARKET_INDEX_COLS = (
    "market_index",
    "market_index_was_missing",
    "market_index_x_log_distance",
)

PRIMARY = "#064A56"
SECONDARY = "#E07A5F"
TERTIARY = "#3D7A8A"
QUATERNARY = "#5C6F78"
GRID_COLOR = "#D9E2E4"


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    description: str
    handle_negative_weights: str
    include_quote_signal: bool
    exclude_market_index: bool


EXPERIMENT_SPECS: list[ExperimentSpec] = [
    ExperimentSpec(
        name="exp_a_default",
        description="Default Phase 3: abs(weight), market_index included, quote_signal excluded",
        handle_negative_weights="abs",
        include_quote_signal=False,
        exclude_market_index=False,
    ),
    ExperimentSpec(
        name="exp_b_no_market_index",
        description="Market index excluded: drops market_index, market_index_was_missing, market_index_x_log_distance",
        handle_negative_weights="abs",
        include_quote_signal=False,
        exclude_market_index=True,
    ),
    ExperimentSpec(
        name="exp_c_signed_weights",
        description="Signed negative weights preserved (handle_negative_weights='keep')",
        handle_negative_weights="keep",
        include_quote_signal=False,
        exclude_market_index=False,
    ),
    ExperimentSpec(
        name="exp_d_with_quote_signal",
        description="Ablation: include_quote_signal=True (check cross-fold stability)",
        handle_negative_weights="abs",
        include_quote_signal=True,
        exclude_market_index=False,
    ),
]


def prepare_fold_matrices(
    train_df: pd.DataFrame,
    fold: ChronologicalFold,
    exp: ExperimentSpec,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, dict[str, Any]]:
    """Instantiate and fit a FRESH PreprocessingPipeline strictly on the fold's train split."""
    fold_train = train_df.iloc[fold.train_idx].copy()
    fold_val = train_df.iloc[fold.val_idx].copy()

    pipe = PreprocessingPipeline(
        PreprocessingConfig(
            handle_negative_weights=exp.handle_negative_weights,
            include_quote_signal=exp.include_quote_signal,
        )
    )
    X_tr, y_tr, _ = pipe.fit_transform_train(fold_train)
    X_va, _ = pipe.transform(fold_val)
    y_va = fold_val["posted_rate"].astype(float).copy()

    if exp.exclude_market_index:
        drop_cols = [c for c in MARKET_INDEX_COLS if c in X_tr.columns]
        X_tr = X_tr.drop(columns=drop_cols)
        X_va = X_va.drop(columns=drop_cols)

    # Hard leakage safety assertions
    for forbidden in ("posted_rate", "load_id"):
        if forbidden in X_tr.columns or forbidden in X_va.columns:
            raise AssertionError(f"Forbidden column '{forbidden}' found in fold matrix.")

    fold_audit = {
        "fold": fold.name,
        "feature_count": int(X_tr.shape[1]),
        "weight_median_learned": pipe.cleaner.metadata()["weight_median"],
        "market_index_median_learned": pipe.cleaner.metadata()["market_index_median"],
        "known_city_coords_learned": pipe.cleaner.metadata()["known_city_coords_count"],
    }
    return X_tr, y_tr, X_va, y_va, fold_audit


def compute_error_analysis(oof_df: pd.DataFrame) -> dict[str, Any]:
    y_true = oof_df["y_true"].to_numpy(dtype=float)
    y_pred = oof_df["y_pred"].to_numpy(dtype=float)
    err = y_pred - y_true  # positive = overprediction, negative = underprediction
    abs_err = np.abs(err)

    bins = [0, 1000, 2000, 3000, 4500, 6500, float("inf")]
    labels = ["$0-1k", "$1k-2k", "$2k-3k", "$3k-4.5k", "$4.5k-6.5k", ">$6.5k"]
    tmp = oof_df.copy()
    tmp["error"] = err
    tmp["abs_error"] = abs_err
    tmp["rate_bin"] = pd.cut(tmp["y_true"], bins=bins, labels=labels, right=True)

    by_bin = []
    for lbl in labels:
        sub = tmp[tmp["rate_bin"] == lbl]
        if sub.empty:
            continue
        by_bin.append(
            {
                "rate_bin": lbl,
                "count": int(len(sub)),
                "mae": round(float(sub["abs_error"].mean()), 2),
                "rmse": round(float(np.sqrt(np.mean(sub["error"] ** 2))), 2),
                "mean_bias_pred_minus_true": round(float(sub["error"].mean()), 2),
                "pct_underpredicted": round(float((sub["error"] < 0).mean() * 100.0), 2),
            }
        )

    largest = (
        tmp.nlargest(10, "abs_error")[
            ["fold", "load_id", "date", "pickup", "delivery", "equipment", "distance", "y_true", "y_pred", "error"]
        ]
        .assign(
            y_true=lambda d: d["y_true"].round(2),
            y_pred=lambda d: d["y_pred"].round(2),
            error=lambda d: d["error"].round(2),
        )
        .to_dict(orient="records")
    )

    return {
        "overall_mean_bias": round(float(err.mean()), 2),
        "overall_median_bias": round(float(np.median(err)), 2),
        "pct_underpredicted": round(float((err < 0).mean() * 100.0), 2),
        "pct_overpredicted": round(float((err > 0).mean() * 100.0), 2),
        "p90_abs_error": round(float(np.quantile(abs_err, 0.90)), 2),
        "p95_abs_error": round(float(np.quantile(abs_err, 0.95)), 2),
        "p99_abs_error": round(float(np.quantile(abs_err, 0.99)), 2),
        "max_abs_error": round(float(abs_err.max()), 2),
        "by_rate_bin": by_bin,
        "top_10_largest_errors": largest,
    }


def _configure_plot_style() -> None:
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
    best_exp: str,
    best_model: str,
    best_oof: pd.DataFrame,
) -> None:
    _configure_plot_style()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Fold MAE comparison (Experiment A)
    exp_a = results_df[results_df["experiment"] == "exp_a_default"]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    palette = {
        "dummy_median": "#9DAFB3",
        "ridge": TERTIARY,
        "random_forest": PRIMARY,
        "extra_trees": SECONDARY,
    }
    for model_name, grp in exp_a.groupby("model"):
        grp = grp.sort_values("fold")
        ax.plot(
            grp["fold_name"],
            grp["mae"],
            marker="o",
            linewidth=2.2,
            color=palette.get(model_name, PRIMARY),
            label=model_name,
        )
    ax.set_title("Experiment A (Default): MAE by Chronological Fold")
    ax.set_ylabel("MAE ($)")
    ax.set_xlabel("Chronological Validation Fold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_fold_mae_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Experiment ablation MAE (non-dummy models)
    sub = summary_df[summary_df["model"] != "dummy_median"].copy()
    models = ["ridge", "random_forest", "extra_trees"]
    exps = [e.name for e in EXPERIMENT_SPECS]
    x = np.arange(len(models))
    width = 0.2
    colors = [PRIMARY, TERTIARY, QUATERNARY, SECONDARY]
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    for i, exp_name in enumerate(exps):
        vals = []
        errs = []
        for m in models:
            row = sub[(sub["model"] == m) & (sub["experiment"] == exp_name)].iloc[0]
            vals.append(row["mae_mean"])
            errs.append(row["mae_std"])
        ax.bar(
            x + (i - 1.5) * width,
            vals,
            width=width,
            yerr=errs,
            capsize=3,
            color=colors[i],
            label=exp_name,
            alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_title("Controlled Feature Experiments: Mean MAE ± Std Across 4 Folds")
    ax.set_ylabel("MAE ($)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_experiment_ablation_mae.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Actual vs Predicted (best baseline, OOF sample)
    sample = best_oof.sample(min(len(best_oof), 6000), random_state=RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(7.5, 6.8))
    ax.scatter(sample["y_true"], sample["y_pred"], s=9, alpha=0.22, color=PRIMARY, edgecolors="none")
    lim = max(float(sample["y_true"].max()), float(sample["y_pred"].max()))
    ax.plot([0, lim], [0, lim], linestyle="--", color=SECONDARY, linewidth=1.8, label="Perfect prediction")
    ax.set_title(f"Actual vs Predicted — {best_model} ({best_exp})")
    ax.set_xlabel("Actual posted_rate ($)")
    ax.set_ylabel("Predicted posted_rate ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_best_baseline_actual_vs_pred.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. Residual distribution (best baseline)
    resid = best_oof["y_pred"] - best_oof["y_true"]
    clipped = np.clip(resid, -2500, 2500)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].hist(clipped, bins=60, color=TERTIARY, alpha=0.85, edgecolor="white")
    axes[0].axvline(0, color=SECONDARY, linestyle="--", linewidth=1.6)
    axes[0].set_title("Residual Distribution (clipped ±$2,500)")
    axes[0].set_xlabel("Predicted − Actual ($)")
    axes[0].set_ylabel("Count")

    axes[1].scatter(sample["y_pred"], sample["y_pred"] - sample["y_true"], s=8, alpha=0.2, color=PRIMARY)
    axes[1].axhline(0, color=SECONDARY, linestyle="--", linewidth=1.6)
    axes[1].set_ylim(-5000, 3000)
    axes[1].set_title("Residuals vs Predicted Rate")
    axes[1].set_xlabel("Predicted posted_rate ($)")
    axes[1].set_ylabel("Predicted − Actual ($)")

    fig.suptitle(f"Error Diagnostics — {best_model} ({best_exp})", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_best_baseline_residuals.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_train_data(ROOT / "data")
    folds = build_expanding_window_folds(train_df)

    rows: list[dict[str, Any]] = []
    fold_audits: dict[str, list[dict[str, Any]]] = {}
    oof_store: dict[tuple[str, str], list[pd.DataFrame]] = {}

    for exp in EXPERIMENT_SPECS:
        print(f"\n=== Running {exp.name}: {exp.description} ===")
        fold_audits[exp.name] = []
        for fold in folds:
            X_tr, y_tr, X_va, y_va, audit = prepare_fold_matrices(train_df, fold, exp)
            fold_audits[exp.name].append(audit)
            print(
                f"  Fold {fold.fold} ({fold.name}): "
                f"train={fold.train_rows:,} ({fold.train_start}..{fold.train_end}), "
                f"val={fold.val_rows:,} ({fold.val_start}..{fold.val_end}), "
                f"features={X_tr.shape[1]}"
            )

            models = build_baseline_models(random_state=RANDOM_STATE)
            val_meta = train_df.iloc[fold.val_idx][
                ["load_id", "date", "pickup", "delivery", "equipment", "distance"]
            ].reset_index(drop=True)

            for model_name, model in models.items():
                model.fit(X_tr, y_tr)
                preds = model.predict(X_va)
                mae = float(mean_absolute_error(y_va, preds))
                rmse = float(root_mean_squared_error(y_va, preds))
                r2 = float(r2_score(y_va, preds))
                rows.append(
                    {
                        "experiment": exp.name,
                        "model": model_name,
                        "fold": fold.fold,
                        "fold_name": fold.name,
                        "train_rows": fold.train_rows,
                        "val_rows": fold.val_rows,
                        "feature_count": int(X_tr.shape[1]),
                        "mae": mae,
                        "rmse": rmse,
                        "r2": r2,
                    }
                )
                if exp.name in ("exp_a_default", "exp_b_no_market_index", "exp_c_signed_weights"):
                    key = (exp.name, model_name)
                    oof_part = val_meta.copy()
                    oof_part["fold"] = fold.name
                    oof_part["y_true"] = y_va.to_numpy(dtype=float)
                    oof_part["y_pred"] = np.asarray(preds, dtype=float)
                    oof_store.setdefault(key, []).append(oof_part)
                print(
                    f"    {model_name:<14s} | MAE={mae:8.2f} | RMSE={rmse:8.2f} | R2={r2:+.4f}"
                )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(REPORT_DIR / "baseline_results.csv", index=False)

    summary_df = (
        results_df.groupby(["experiment", "model"], as_index=False)
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            feature_count=("feature_count", "first"),
        )
        .sort_values(["experiment", "mae_mean"])
        .reset_index(drop=True)
    )
    summary_df.to_csv(REPORT_DIR / "baseline_summary.csv", index=False)

    # Best leakage-safe baseline (exclude quote_signal ablation exp_d from default selection)
    safe_summary = summary_df[summary_df["experiment"] != "exp_d_with_quote_signal"].copy()
    best_row = safe_summary.sort_values("mae_mean").iloc[0]
    best_exp = str(best_row["experiment"])
    best_model = str(best_row["model"])
    best_oof = pd.concat(oof_store[(best_exp, best_model)], ignore_index=True)

    error_info = compute_error_analysis(best_oof)
    (REPORT_DIR / "error_analysis.json").write_text(
        json.dumps(
            {"best_experiment": best_exp, "best_model": best_model, **error_info},
            indent=2,
        ),
        encoding="utf-8",
    )

    generate_charts(results_df, summary_df, best_exp, best_model, best_oof)

    config_out = {
        "random_state": RANDOM_STATE,
        "python_version": sys.version,
        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "models": get_baseline_params(RANDOM_STATE),
        "experiments": [
            {
                "name": e.name,
                "description": e.description,
                "handle_negative_weights": e.handle_negative_weights,
                "include_quote_signal": e.include_quote_signal,
                "exclude_market_index": e.exclude_market_index,
            }
            for e in EXPERIMENT_SPECS
        ],
        "folds": [f.metadata() for f in folds],
        "reserved_holdout": {
            "start": "2025-10-01",
            "end": "2025-10-31",
            "note": "Kept completely untouched for final chronological holdout evaluation in Phase 5.",
        },
        "fold_preprocessing_audit": fold_audits,
        "best_leakage_safe_baseline": {
            "experiment": best_exp,
            "model": best_model,
            "mae_mean": float(best_row["mae_mean"]),
            "mae_std": float(best_row["mae_std"]),
            "rmse_mean": float(best_row["rmse_mean"]),
            "rmse_std": float(best_row["rmse_std"]),
            "r2_mean": float(best_row["r2_mean"]),
            "r2_std": float(best_row["r2_std"]),
        },
    }
    (REPORT_DIR / "experiment_config.json").write_text(
        json.dumps(config_out, indent=2), encoding="utf-8"
    )
    print("\nPhase 4 experiments completed successfully.")
    print(f"Best leakage-safe baseline: {best_model} ({best_exp}) | MAE={best_row['mae_mean']:.2f}")


if __name__ == "__main__":
    main()
