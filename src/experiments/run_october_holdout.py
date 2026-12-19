"""Phase 6: Untouched October 2025 Holdout Evaluation & Detailed Error Analysis.

Trains strictly on January–September 2025 using a fresh PreprocessingPipeline
(exp_a_default, 51 features, quote_signal excluded) and evaluates once on the
untouched October 2025 holdout. Never reads data/validation.csv or
data/december_chart_inputs.csv.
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
    MIN_POSITIVE_RATE,
    build_estimator,
    ensure_positive_finite,
    get_phase5_model_specs,
    inverse_transform_target,
    transform_target,
)
from src.models.baseline_models import build_baseline_models
from src.preprocessing import PreprocessingConfig, PreprocessingPipeline, load_train_data
from src.validation import get_holdout_split


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "phase6"
CHARTS_DIR = REPORT_DIR / "charts"

PRIMARY = "#064A56"
SECONDARY = "#E07A5F"
TERTIARY = "#3D7A8A"
MUTED = "#7F8C8D"
GRID_COLOR = "#D9E2E4"

PHASE5_CV_REFERENCE = {
    "gbr_huber_rpm": {"mae_mean": 116.1337, "mae_std": 23.1772, "rmse_mean": 642.3642, "r2_mean": 0.8232},
    "blend_50_gbr_hgb": {"mae_mean": 117.2268, "mae_std": 25.1712, "rmse_mean": 642.4568, "r2_mean": 0.8232},
    "hgb_l1_rpm": {"mae_mean": 119.0740, "mae_std": 27.0452, "rmse_mean": 642.7354, "r2_mean": 0.8230},
    "extra_trees_default": {"mae_mean": 160.5530, "mae_std": 29.7517, "rmse_mean": 657.4932, "r2_mean": 0.8146},
}


def compute_overall_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true  # positive = overprediction, negative = underprediction
    abs_err = np.abs(err)
    rel_err = abs_err / np.maximum(y_true, 1e-9)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mean_error": float(err.mean()),
        "median_abs_error": float(np.median(abs_err)),
        "p90_abs_error": float(np.quantile(abs_err, 0.90)),
        "p95_abs_error": float(np.quantile(abs_err, 0.95)),
        "pct_within_10": float((rel_err <= 0.10).mean() * 100.0),
        "pct_within_20": float((rel_err <= 0.20).mean() * 100.0),
        "pct_within_30": float((rel_err <= 0.30).mean() * 100.0),
    }


def _group_stats(df: pd.DataFrame, group_col: str, order: list[str] | None = None) -> list[dict[str, Any]]:
    rows = []
    keys = order if order is not None else sorted(df[group_col].dropna().unique().tolist())
    for k in keys:
        sub = df[df[group_col] == k]
        if sub.empty:
            continue
        err = sub["error"].to_numpy(dtype=float)
        abs_err = np.abs(err)
        y_t = sub["y_true"].to_numpy(dtype=float)
        mape = float((abs_err / np.maximum(y_t, 1e-9)).mean() * 100.0)
        rows.append(
            {
                "group": str(k),
                "count": int(len(sub)),
                "mae": round(float(abs_err.mean()), 2),
                "rmse": round(float(np.sqrt(np.mean(err ** 2))), 2),
                "mean_error": round(float(err.mean()), 2),
                "mape_pct": round(mape, 2),
                "pct_underpredicted": round(float((err < 0).mean() * 100.0), 2),
            }
        )
    return rows


def run_detailed_error_analysis(eval_df: pd.DataFrame) -> dict[str, Any]:
    df = eval_df.copy()
    df["error"] = df["y_pred"] - df["y_true"]
    df["abs_error"] = df["error"].abs()

    # A. Target-rate ranges
    rate_bins = [0, 1000, 2000, 4000, 6500, float("inf")]
    rate_labels = ["<$1,000", "$1,000-$2,000", "$2,000-$4,000", "$4,000-$6,500", ">$6,500"]
    df["rate_band"] = pd.cut(df["y_true"], bins=rate_bins, labels=rate_labels, right=True)
    by_rate = _group_stats(df, "rate_band", rate_labels)

    # B. Equipment type
    by_equip = _group_stats(df, "equipment", ["Dry Van", "Flatbed", "Reefer"])

    # C. Distance bands
    dist_bins = [0, 300, 700, 1200, 2000, float("inf")]
    dist_labels = ["0-300 mi", "300-700 mi", "700-1,200 mi", "1,200-2,000 mi", ">2,000 mi"]
    df["distance_band"] = pd.cut(df["distance"], bins=dist_bins, labels=dist_labels, right=True)
    by_dist = _group_stats(df, "distance_band", dist_labels)

    # D. Weight bands (including missing & originally negative)
    def _weight_group(row: pd.Series) -> str:
        if pd.isna(row["raw_weight"]):
            return "Missing"
        if row["raw_weight"] < 0:
            return "Originally Negative"
        w = float(row["raw_weight"])
        if w < 20000:
            return "<20k lb"
        if w < 30000:
            return "20k-30k lb"
        if w < 40000:
            return "30k-40k lb"
        return ">=40k lb"

    w_order = ["<20k lb", "20k-30k lb", "30k-40k lb", ">=40k lb", "Originally Negative", "Missing"]
    df["weight_band"] = df.apply(_weight_group, axis=1)
    by_weight = _group_stats(df, "weight_band", w_order)

    # E. City generalization
    df["city_status"] = np.where(
        (df["pickup_is_unseen"] == 1) | (df["delivery_is_unseen"] == 1),
        "Touches Unseen City",
        "Both Cities Known",
    )
    by_city = _group_stats(df, "city_status", ["Both Cities Known", "Touches Unseen City"])

    # High-rate (> $6,500) detail
    high = df[df["y_true"] > 6500.0]
    high_summary = {
        "count": int(len(high)),
        "share_of_holdout_pct": round(100.0 * len(high) / len(df), 3),
        "mae": round(float(high["abs_error"].mean()), 2) if len(high) else None,
        "rmse": round(float(np.sqrt(np.mean(high["error"] ** 2))), 2) if len(high) else None,
        "mean_error": round(float(high["error"].mean()), 2) if len(high) else None,
        "pct_underpredicted": round(float((high["error"] < 0).mean() * 100.0), 2) if len(high) else None,
        "non_high_mae": round(float(df.loc[df["y_true"] <= 6500.0, "abs_error"].mean()), 2),
        "non_high_rmse": round(float(np.sqrt(np.mean(df.loc[df["y_true"] <= 6500.0, "error"] ** 2))), 2),
    }

    # F. Top 20 largest absolute errors
    top20 = (
        df.nlargest(20, "abs_error")[
            [
                "load_id",
                "date",
                "pickup",
                "delivery",
                "equipment",
                "distance",
                "y_true",
                "y_pred",
                "error",
                "abs_error",
            ]
        ]
        .assign(
            y_true=lambda d: d["y_true"].round(2),
            y_pred=lambda d: d["y_pred"].round(2),
            error=lambda d: d["error"].round(2),
            abs_error=lambda d: d["abs_error"].round(2),
        )
        .to_dict(orient="records")
    )

    return {
        "by_rate_band": by_rate,
        "by_equipment": by_equip,
        "by_distance_band": by_dist,
        "by_weight_band": by_weight,
        "by_city_status": by_city,
        "high_rate_summary": high_summary,
        "top_20_errors": top20,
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
    metrics_df: pd.DataFrame,
    best_model: str,
    best_eval_df: pd.DataFrame,
    err_info: dict[str, Any],
) -> None:
    _configure_style()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Model comparison: Phase 5 CV MAE vs October Holdout MAE
    models = metrics_df["model"].tolist()
    x = np.arange(len(models))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    cv_vals = [PHASE5_CV_REFERENCE[m]["mae_mean"] for m in models]
    oct_vals = metrics_df["mae"].tolist()
    ax.bar(x - w / 2, cv_vals, width=w, color=TERTIARY, label="Phase 5 CV Mean MAE (Jun–Sep)")
    ax.bar(x + w / 2, oct_vals, width=w, color=SECONDARY, label="October 2025 Holdout MAE")
    for i, (cv, oc) in enumerate(zip(cv_vals, oct_vals)):
        ax.text(i - w / 2, cv + 2.5, f"${cv:.1f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, oc + 2.5, f"${oc:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=10)
    ax.set_ylabel("MAE ($)")
    ax.set_title("Phase 5 Chronological CV vs Untouched October 2025 Holdout")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_model_cv_vs_october_mae.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Actual vs Predicted (best model, October holdout)
    fig, ax = plt.subplots(figsize=(7.6, 6.8))
    ax.scatter(best_eval_df["y_true"], best_eval_df["y_pred"], s=10, alpha=0.28, color=PRIMARY, edgecolors="none")
    lim = max(float(best_eval_df["y_true"].max()), float(best_eval_df["y_pred"].max()))
    ax.plot([0, lim], [0, lim], linestyle="--", color=SECONDARY, linewidth=1.8, label="Perfect prediction")
    ax.set_title(f"October 2025 Holdout: Actual vs Predicted ({best_model})")
    ax.set_xlabel("Actual posted_rate ($)")
    ax.set_ylabel("Predicted posted_rate ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_actual_vs_predicted_october.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Residual distribution (best model, October holdout)
    resid = best_eval_df["y_pred"] - best_eval_df["y_true"]
    clipped = np.clip(resid, -1500, 1500)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].hist(clipped, bins=60, color=TERTIARY, alpha=0.85, edgecolor="white")
    axes[0].axvline(0, color=SECONDARY, linestyle="--", linewidth=1.6)
    axes[0].set_title("Residual Distribution (clipped ±$1,500)")
    axes[0].set_xlabel("Predicted − Actual ($)")
    axes[0].set_ylabel("Count")

    axes[1].scatter(best_eval_df["y_pred"], resid, s=9, alpha=0.24, color=PRIMARY)
    axes[1].axhline(0, color=SECONDARY, linestyle="--", linewidth=1.6)
    axes[1].set_ylim(-4000, 2000)
    axes[1].set_title("Residuals vs Predicted Rate")
    axes[1].set_xlabel("Predicted posted_rate ($)")
    axes[1].set_ylabel("Predicted − Actual ($)")
    fig.suptitle(f"October 2025 Residual Diagnostics — {best_model}", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_residuals_october.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. MAE by actual rate range (log scale / clean side-by-side excluding >$6.5k for readability)
    rate_stats = err_info["by_rate_band"]
    labels = [r["group"] for r in rate_stats]
    maes = [r["mae"] for r in rate_stats]
    counts = [r["count"] for r in rate_stats]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    axes[0].bar(labels[:-1], maes[:-1], color=PRIMARY, alpha=0.88)
    for i, (m, c) in enumerate(zip(maes[:-1], counts[:-1])):
        axes[0].text(i, m + 4, f"${m:.0f}\n(n={c:,})", ha="center", fontsize=8.5)
    axes[0].set_title("MAE by Rate Range (Core Market ≤$6,500)")
    axes[0].set_ylabel("MAE ($)")
    axes[0].tick_params(axis="x", rotation=18)

    axes[1].bar(labels, maes, color=[PRIMARY] * (len(labels) - 1) + [SECONDARY], alpha=0.88)
    axes[1].set_yscale("log")
    for i, m in enumerate(maes):
        axes[1].text(i, m * 1.15, f"${m:,.0f}", ha="center", fontsize=8.5)
    axes[1].set_title("MAE by Rate Range (All Loads, Log Scale)")
    axes[1].set_ylabel("MAE ($) — log scale")
    axes[1].tick_params(axis="x", rotation=18)
    fig.suptitle(f"October 2025 Error by Actual Freight Rate — {best_model}", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_error_by_rate_range.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    train_full = load_train_data(ROOT / "data")
    pre_idx, hold_idx = get_holdout_split(train_full, holdout_start="2025-10-01", holdout_end="2025-10-31")

    fit_df = train_full.iloc[pre_idx].copy()
    hold_df = train_full.iloc[hold_idx].copy()

    fit_dt = pd.to_datetime(fit_df["date"])
    hold_dt = pd.to_datetime(hold_df["date"])
    assert fit_dt.max() < hold_dt.min(), "Chronological separation violated!"

    print(f"Train (Jan–Sep 2025): {len(fit_df):,} rows ({fit_dt.min().date()} .. {fit_dt.max().date()})")
    print(f"Holdout (Oct 2025):   {len(hold_df):,} rows ({hold_dt.min().date()} .. {hold_dt.max().date()})")

    # Fit FRESH PreprocessingPipeline strictly on Jan–Sep 2025
    pipe = PreprocessingPipeline(
        PreprocessingConfig(handle_negative_weights="abs", include_quote_signal=False)
    )
    X_fit, y_fit_s, _ = pipe.fit_transform_train(fit_df)
    X_hold, hold_ids = pipe.transform(hold_df)
    y_fit = y_fit_s.to_numpy(dtype=float)
    y_hold = hold_df["posted_rate"].astype(float).to_numpy()
    d_fit = fit_df["distance"].astype(float).to_numpy()
    d_hold = hold_df["distance"].astype(float).to_numpy()

    specs = {s.name: s for s in get_phase5_model_specs(DEFAULT_RANDOM_STATE)}
    preds_map: dict[str, np.ndarray] = {}
    runtimes: dict[str, float] = {}
    metric_rows: list[dict[str, Any]] = []

    for m_name in ("gbr_huber_rpm", "hgb_l1_rpm"):
        t0 = time.time()
        spec = specs[m_name]
        est = build_estimator(spec)
        est.fit(X_fit, transform_target(y_fit, d_fit, spec.target_mode))
        raw_pred = inverse_transform_target(est.predict(X_hold), d_hold, spec.target_mode)
        pred = ensure_positive_finite(raw_pred, min_rate=MIN_POSITIVE_RATE)
        elapsed = time.time() - t0
        preds_map[m_name] = pred
        runtimes[m_name] = round(elapsed, 2)
        m = compute_overall_metrics(y_hold, pred)
        metric_rows.append({"model": m_name, "fit_predict_sec": runtimes[m_name], **m})
        print(f"{m_name:<20s} | MAE={m['mae']:7.2f} | RMSE={m['rmse']:7.2f} | R2={m['r2']:+.4f} | bias={m['mean_error']:+6.2f} | {elapsed:.1f}s")

    # Equal-weight reference blend (from Phase 5 gap closure)
    t0 = time.time()
    p_blend = ensure_positive_finite(0.5 * preds_map["gbr_huber_rpm"] + 0.5 * preds_map["hgb_l1_rpm"], MIN_POSITIVE_RATE)
    preds_map["blend_50_gbr_hgb"] = p_blend
    runtimes["blend_50_gbr_hgb"] = round(runtimes["gbr_huber_rpm"] + runtimes["hgb_l1_rpm"], 2)
    mb = compute_overall_metrics(y_hold, p_blend)
    metric_rows.append({"model": "blend_50_gbr_hgb", "fit_predict_sec": runtimes["blend_50_gbr_hgb"], **mb})
    print(f"{'blend_50_gbr_hgb':<20s} | MAE={mb['mae']:7.2f} | RMSE={mb['rmse']:7.2f} | R2={mb['r2']:+.4f} | bias={mb['mean_error']:+6.2f}")

    # Phase 4 benchmark: ExtraTrees default
    t0 = time.time()
    et = build_baseline_models(random_state=DEFAULT_RANDOM_STATE)["extra_trees"]
    et.fit(X_fit, y_fit)
    et_pred = ensure_positive_finite(et.predict(X_hold), min_rate=MIN_POSITIVE_RATE)
    elapsed_et = time.time() - t0
    preds_map["extra_trees_default"] = et_pred
    runtimes["extra_trees_default"] = round(elapsed_et, 2)
    met = compute_overall_metrics(y_hold, et_pred)
    metric_rows.append({"model": "extra_trees_default", "fit_predict_sec": runtimes["extra_trees_default"], **met})
    print(f"{'extra_trees_default':<20s} | MAE={met['mae']:7.2f} | RMSE={met['rmse']:7.2f} | R2={met['r2']:+.4f} | bias={met['mean_error']:+6.2f} | {elapsed_et:.1f}s")

    metrics_df = pd.DataFrame(metric_rows).sort_values("mae", ascending=True).reset_index(drop=True)
    metrics_df.to_csv(REPORT_DIR / "holdout_metrics.csv", index=False)

    best_model = str(metrics_df.iloc[0]["model"])
    best_eval_df = hold_df[["load_id", "date", "pickup", "delivery", "equipment", "distance"]].copy()
    best_eval_df["raw_weight"] = hold_df["weight"]
    best_eval_df["pickup_is_unseen"] = X_hold["pickup_is_unseen"].to_numpy()
    best_eval_df["delivery_is_unseen"] = X_hold["delivery_is_unseen"].to_numpy()
    best_eval_df["y_true"] = y_hold
    best_eval_df["y_pred"] = preds_map[best_model]

    err_info = run_detailed_error_analysis(best_eval_df)
    (REPORT_DIR / "error_analysis.json").write_text(
        json.dumps({"best_model": best_model, **err_info}, indent=2), encoding="utf-8"
    )

    generate_charts(metrics_df, best_model, best_eval_df, err_info)

    out_json = {
        "python_version": sys.version,
        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "random_state": DEFAULT_RANDOM_STATE,
        "split": {
            "train_start": str(fit_dt.min().date()),
            "train_end": str(fit_dt.max().date()),
            "train_rows": int(len(fit_df)),
            "holdout_start": str(hold_dt.min().date()),
            "holdout_end": str(hold_dt.max().date()),
            "holdout_rows": int(len(hold_df)),
        },
        "preprocessing": pipe.summary(),
        "phase5_cv_reference": PHASE5_CV_REFERENCE,
        "holdout_metrics": metrics_df.to_dict(orient="records"),
        "best_october_model": best_model,
    }
    (REPORT_DIR / "holdout_metrics.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nPhase 6 October holdout evaluation complete. Best October model: {best_model}")


if __name__ == "__main__":
    main()
