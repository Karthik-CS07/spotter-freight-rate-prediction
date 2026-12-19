"""Comprehensive Exploratory Data Analysis (EDA) for the Spotter Freight Rate Assessment.

Reads the four CSV datasets from data/ without modifying them and writes summary CSVs,
publication-quality matplotlib charts, and structured statistics under reports/eda/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports" / "eda"
CHARTS_DIR = REPORT_DIR / "charts"

PRIMARY = "#064A56"
SECONDARY = "#E07A5F"
TERTIARY = "#3D7A8A"
MUTED = "#7F8C8D"
GRID_COLOR = "#D9E2E4"
BG_COLOR = "#FFFFFF"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_COLOR,
            "axes.facecolor": BG_COLOR,
            "axes.edgecolor": "#9DAFB3",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#D9E2E4",
        }
    )


def save_fig(fig: plt.Figure, filename: str) -> Path:
    path = CHARTS_DIR / filename
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    return path


def load_datasets() -> dict[str, pd.DataFrame]:
    return {
        "train_test": pd.read_csv(DATA_DIR / "train_test.csv"),
        "validation": pd.read_csv(DATA_DIR / "validation.csv"),
        "validation_predictions_template": pd.read_csv(
            DATA_DIR / "validation_predictions_template.csv"
        ),
        "december_chart_inputs": pd.read_csv(DATA_DIR / "december_chart_inputs.csv"),
    }


def classify_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    date_cols = [c for c in df.columns if "date" in c.lower()]
    num_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c not in date_cols
    ]
    cat_cols = [c for c in df.columns if c not in num_cols and c not in date_cols]
    return num_cols, cat_cols, date_cols


def build_dataset_summary(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in datasets.items():
        num_cols, cat_cols, date_cols = classify_columns(df)
        rows.append(
            {
                "dataset": name,
                "rows": len(df),
                "columns": df.shape[1],
                "column_names": ", ".join(df.columns),
                "numerical_columns": ", ".join(num_cols),
                "categorical_columns": ", ".join(cat_cols),
                "date_columns": ", ".join(date_cols),
                "duplicate_rows_exact": int(df.duplicated().sum()),
                "duplicate_load_ids": int(df["load_id"].duplicated().sum())
                if "load_id" in df.columns
                else np.nan,
                "total_missing_cells": int(df.isna().sum().sum()),
                "total_missing_pct": round(
                    100.0 * df.isna().sum().sum() / (df.shape[0] * df.shape[1]), 4
                ),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(REPORT_DIR / "dataset_summary.csv", index=False)
    return summary


def build_missing_values(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in datasets.items():
        for col in df.columns:
            missing = int(df[col].isna().sum())
            rows.append(
                {
                    "dataset": name,
                    "column": col,
                    "dtype": str(df[col].dtype),
                    "non_null_count": int(df[col].notna().sum()),
                    "missing_count": missing,
                    "missing_pct": round(100.0 * missing / len(df), 4),
                    "unique_values": int(df[col].nunique(dropna=True)),
                }
            )
    missing_df = pd.DataFrame(rows)
    missing_df.to_csv(REPORT_DIR / "missing_values.csv", index=False)
    return missing_df


def build_numerical_summary(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name in ["train_test", "validation", "december_chart_inputs"]:
        df = datasets[name]
        num_cols, _, _ = classify_columns(df)
        for col in num_cols:
            s = df[col].dropna()
            if s.empty:
                rows.append(
                    {
                        "dataset": name,
                        "column": col,
                        "count": 0,
                        "missing": int(df[col].isna().sum()),
                        "mean": np.nan,
                        "std": np.nan,
                        "min": np.nan,
                        "q25": np.nan,
                        "median": np.nan,
                        "q75": np.nan,
                        "p95": np.nan,
                        "p99": np.nan,
                        "max": np.nan,
                        "skewness": np.nan,
                        "iqr_outlier_count": 0,
                        "iqr_outlier_pct": 0.0,
                        "negative_count": 0,
                        "zero_count": 0,
                    }
                )
                continue
            q25, q50, q75 = s.quantile([0.25, 0.50, 0.75])
            iqr = q75 - q25
            lo, hi = q25 - 1.5 * iqr, q75 + 1.5 * iqr
            outliers = int(((s < lo) | (s > hi)).sum()) if iqr > 0 else 0
            rows.append(
                {
                    "dataset": name,
                    "column": col,
                    "count": int(s.count()),
                    "missing": int(df[col].isna().sum()),
                    "mean": round(float(s.mean()), 5),
                    "std": round(float(s.std()), 5),
                    "min": round(float(s.min()), 5),
                    "q25": round(float(q25), 5),
                    "median": round(float(q50), 5),
                    "q75": round(float(q75), 5),
                    "p95": round(float(s.quantile(0.95)), 5),
                    "p99": round(float(s.quantile(0.99)), 5),
                    "max": round(float(s.max()), 5),
                    "skewness": round(float(s.skew()), 4),
                    "iqr_outlier_count": outliers,
                    "iqr_outlier_pct": round(100.0 * outliers / len(s), 4),
                    "negative_count": int((s < 0).sum()),
                    "zero_count": int((s == 0).sum()),
                }
            )
    num_df = pd.DataFrame(rows)
    num_df.to_csv(REPORT_DIR / "numerical_summary.csv", index=False)
    return num_df


def build_categorical_summary(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    train = datasets["train_test"]
    for name in ["train_test", "validation", "december_chart_inputs"]:
        df = datasets[name]
        for col in ["pickup", "delivery", "equipment"]:
            if col not in df.columns:
                continue
            vc = df[col].value_counts(dropna=False)
            for val, cnt in vc.items():
                entry: dict[str, Any] = {
                    "dataset": name,
                    "column": col,
                    "category": "<MISSING>" if pd.isna(val) else str(val),
                    "count": int(cnt),
                    "pct": round(100.0 * cnt / len(df), 4),
                }
                if name == "train_test":
                    mask = df[col].isna() if pd.isna(val) else (df[col] == val)
                    sub = train.loc[mask, "posted_rate"]
                    entry["mean_posted_rate"] = round(float(sub.mean()), 2)
                    entry["median_posted_rate"] = round(float(sub.median()), 2)
                    entry["std_posted_rate"] = round(float(sub.std()), 2)
                else:
                    entry["mean_posted_rate"] = np.nan
                    entry["median_posted_rate"] = np.nan
                    entry["std_posted_rate"] = np.nan
                rows.append(entry)
    cat_df = pd.DataFrame(rows)
    cat_df.to_csv(REPORT_DIR / "categorical_summary.csv", index=False)
    return cat_df


def build_correlation_matrix(train: pd.DataFrame) -> pd.DataFrame:
    num_cols = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "weight",
        "market_index",
        "quote_signal",
        "posted_rate",
    ]
    corr = train[num_cols].corr(method="pearson")
    corr.to_csv(REPORT_DIR / "correlation_matrix.csv")
    return corr


def plot_target_distribution(train: pd.DataFrame) -> None:
    y = train["posted_rate"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # Histogram + simple KDE-like smooth via numpy gaussian kernel on grid
    axes[0].hist(y, bins=60, density=True, color=PRIMARY, alpha=0.72, edgecolor="white")
    sample = y.sample(min(len(y), 5000), random_state=42).to_numpy()
    bw = 1.06 * sample.std() * (len(sample) ** -0.2)
    grid = np.linspace(y.min(), y.max(), 200)
    kde = np.mean(
        np.exp(-0.5 * ((grid[:, None] - sample[None, :]) / bw) ** 2), axis=1
    ) / (bw * np.sqrt(2 * np.pi))
    axes[0].plot(grid, kde, color=SECONDARY, linewidth=2.2, label="KDE Density")
    axes[0].axvline(y.mean(), color="#C0392B", linestyle="--", linewidth=1.6, label=f"Mean: ${y.mean():,.0f}")
    axes[0].axvline(y.median(), color="#2C3E50", linestyle=":", linewidth=1.8, label=f"Median: ${y.median():,.0f}")
    axes[0].set_title("posted_rate Distribution")
    axes[0].set_xlabel("Posted Rate ($)")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8.5)

    # Boxplot
    axes[1].boxplot(
        y,
        orientation="vertical",
        patch_artist=True,
        boxprops={"facecolor": PRIMARY, "alpha": 0.65},
        medianprops={"color": "#FFFFFF", "linewidth": 2},
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.25, "markerfacecolor": SECONDARY},
    )
    axes[1].set_title("posted_rate Box Plot (IQR Outliers)")
    axes[1].set_ylabel("Posted Rate ($)")
    axes[1].set_xticks([1])
    axes[1].set_xticklabels(["train_test"])

    # Log1p histogram
    log_y = np.log1p(y)
    axes[2].hist(log_y, bins=55, color=TERTIARY, alpha=0.8, edgecolor="white")
    axes[2].set_title("log(1 + posted_rate) Distribution")
    axes[2].set_xlabel("log(1 + Posted Rate)")
    axes[2].set_ylabel("Load Count")

    fig.suptitle("Target Variable Analysis: posted_rate (n = 48,000)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "01_target_distribution.png")


def plot_numerical_distributions(train: pd.DataFrame) -> None:
    cols = [
        ("distance", "Distance (miles)"),
        ("weight", "Weight (lb)"),
        ("market_index", "Market Index"),
        ("quote_signal", "Quote Signal ($/mile scale?)"),
        ("pickup_lat", "Pickup Latitude (°)"),
        ("pickup_lon", "Pickup Longitude (°)"),
        ("delivery_lat", "Delivery Latitude (°)"),
        ("delivery_lon", "Delivery Longitude (°)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2))
    for ax, (col, label) in zip(axes.ravel(), cols):
        vals = train[col].dropna()
        ax.hist(vals, bins=45, color=PRIMARY, alpha=0.78, edgecolor="white")
        ax.axvline(vals.median(), color=SECONDARY, linestyle="--", linewidth=1.4, label=f"Med: {vals.median():.2f}")
        ax.set_title(col)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
    fig.suptitle("Numerical Feature Distributions (train_test.csv)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "02_numerical_distributions.png")


def plot_numerical_vs_target(train: pd.DataFrame) -> None:
    sample = train.sample(min(len(train), 8000), random_state=42)
    features = [
        ("distance", "Distance (miles)"),
        ("weight", "Weight (lb)"),
        ("market_index", "Market Index"),
        ("quote_signal", "Quote Signal"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    for ax, (col, label) in zip(axes.ravel(), features):
        ax.scatter(
            sample[col],
            sample["posted_rate"],
            s=8,
            alpha=0.18,
            color=PRIMARY,
            edgecolors="none",
        )
        # Overlay binned median trend line
        bins = pd.qcut(train[col], q=15, duplicates="drop")
        binned = train.groupby(bins, observed=False).agg(
            x=(col, "median"), y=("posted_rate", "median")
        )
        ax.plot(binned["x"], binned["y"], color=SECONDARY, linewidth=2.3, marker="o", markersize=4, label="Binned Median")
        r = train[col].corr(train["posted_rate"])
        ax.set_title(f"{col} vs posted_rate (Pearson r = {r:.3f})")
        ax.set_xlabel(label)
        ax.set_ylabel("Posted Rate ($)")
        ax.legend(fontsize=8.5)
    fig.suptitle("Numerical Features vs posted_rate (8,000-row scatter + full-data binned median)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "03_numerical_vs_target.png")


def plot_correlation_heatmap(corr: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 7.8))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    labels = list(corr.columns)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr.values[i, j]
            text_color = "white" if abs(val) > 0.55 else "#1F2933"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation")
    ax.set_title("Correlation Matrix of Numerical Features (train_test.csv)", pad=14)
    fig.tight_layout()
    save_fig(fig, "04_correlation_heatmap.png")


def plot_equipment_analysis(train: pd.DataFrame) -> None:
    order = (
        train.groupby("equipment")["posted_rate"].median().sort_values(ascending=False).index.tolist()
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    counts = train["equipment"].value_counts().reindex(order)
    axes[0].bar(counts.index, counts.values, color=PRIMARY, alpha=0.85)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + len(train) * 0.01, f"{v:,}", ha="center", fontsize=9)
    axes[0].set_title("Load Count by Equipment")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=15)

    data_rate = [train.loc[train["equipment"] == eq, "posted_rate"].values for eq in order]
    bp = axes[1].boxplot(
        data_rate,
        tick_labels=order,
        patch_artist=True,
        medianprops={"color": "#FFFFFF", "linewidth": 1.8},
        flierprops={"marker": "o", "markersize": 2, "alpha": 0.2},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(TERTIARY)
        patch.set_alpha(0.75)
    axes[1].set_title("posted_rate by Equipment")
    axes[1].set_ylabel("Posted Rate ($)")
    axes[1].tick_params(axis="x", rotation=15)

    rpm = train["posted_rate"] / train["distance"]
    data_rpm = [rpm.loc[train["equipment"] == eq].values for eq in order]
    bp2 = axes[2].boxplot(
        data_rpm,
        tick_labels=order,
        patch_artist=True,
        medianprops={"color": "#FFFFFF", "linewidth": 1.8},
        flierprops={"marker": "o", "markersize": 2, "alpha": 0.2},
    )
    for patch in bp2["boxes"]:
        patch.set_facecolor(SECONDARY)
        patch.set_alpha(0.75)
    axes[2].set_title("Rate per Mile by Equipment")
    axes[2].set_ylabel("Posted Rate / Distance ($/mile)")
    axes[2].tick_params(axis="x", rotation=15)

    fig.suptitle("Equipment Type Analysis (train_test.csv)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "05_categorical_equipment_analysis.png")


def plot_locations_analysis(train: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    for row, col in enumerate(["pickup", "delivery"]):
        grp = (
            train.groupby(col)["posted_rate"]
            .agg(count="count", mean="mean", median="median")
            .sort_values("count", ascending=False)
        )
        top_count = grp.head(15).iloc[::-1]
        axes[row, 0].barh(top_count.index, top_count["count"], color=PRIMARY, alpha=0.85)
        axes[row, 0].set_title(f"Top 15 {col.title()} Cities by Volume")
        axes[row, 0].set_xlabel("Load Count")

        top_rate = grp.sort_values("mean", ascending=False).head(15).iloc[::-1]
        axes[row, 1].barh(top_rate.index, top_rate["mean"], color=SECONDARY, alpha=0.85)
        axes[row, 1].set_title(f"Top 15 {col.title()} Cities by Mean posted_rate")
        axes[row, 1].set_xlabel("Mean Posted Rate ($)")

    fig.suptitle("Pickup & Delivery Location Analysis (train_test.csv)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "06_categorical_locations_analysis.png")


def plot_temporal_volume(
    train: pd.DataFrame, val: pd.DataFrame, dec: pd.DataFrame
) -> None:
    train_daily = train.groupby("date_dt").size()
    val_daily = val.groupby("date_dt").size()
    dec_daily = dec.groupby("date_dt").size()

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.8))

    axes[0].plot(train_daily.index, train_daily.values, color=PRIMARY, linewidth=1.3, label="train_test.csv (Jan–Oct 2025)")
    axes[0].plot(val_daily.index, val_daily.values, color=SECONDARY, linewidth=1.6, label="validation.csv (Nov 2025)")
    axes[0].plot(dec_daily.index, dec_daily.values, color="#2C3E50", linewidth=2.0, label="december_chart_inputs.csv (1/day fixed)")
    axes[0].axvline(val_daily.index.min(), color="#C0392B", linestyle="--", linewidth=1.2, alpha=0.8)
    axes[0].set_title("Daily Record Count: Chronological Train vs Validation vs December")
    axes[0].set_ylabel("Daily Rows")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[0].legend()

    train_m = train.groupby(train["date_dt"].dt.to_period("M")).size()
    val_m = val.groupby(val["date_dt"].dt.to_period("M")).size()
    dec_m = dec.groupby(dec["date_dt"].dt.to_period("M")).size()
    all_periods = sorted(set(train_m.index) | set(val_m.index) | set(dec_m.index))
    labels = [str(p) for p in all_periods]
    x = np.arange(len(labels))
    axes[1].bar(x, [train_m.get(p, 0) for p in all_periods], color=PRIMARY, label="train_test.csv")
    axes[1].bar(x, [val_m.get(p, 0) for p in all_periods], color=SECONDARY, label="validation.csv")
    axes[1].bar(x, [dec_m.get(p, 0) for p in all_periods], color="#2C3E50", label="december_chart_inputs.csv")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=25)
    axes[1].set_title("Monthly Record Count Across Datasets")
    axes[1].set_ylabel("Monthly Rows")
    axes[1].legend()

    fig.tight_layout()
    save_fig(fig, "07_temporal_volume_train_vs_val.png")


def plot_temporal_rate_trends(train: pd.DataFrame) -> None:
    tmp = train.copy()
    tmp["rate_per_mile"] = tmp["posted_rate"] / tmp["distance"]
    daily = tmp.groupby("date_dt").agg(
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        mean_rpm=("rate_per_mile", "mean"),
        mean_mkt=("market_index", "mean"),
    )
    monthly = tmp.groupby(tmp["date_dt"].dt.to_period("M")).agg(
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        mean_rpm=("rate_per_mile", "mean"),
    )
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = tmp.groupby(tmp["date_dt"].dt.day_name()).agg(
        mean_rate=("posted_rate", "mean"),
        mean_rpm=("rate_per_mile", "mean"),
    ).reindex(dow_order)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))

    axes[0, 0].plot(daily.index, daily["mean_rate"], color=PRIMARY, alpha=0.45, linewidth=0.9, label="Daily Mean")
    axes[0, 0].plot(daily.index, daily["mean_rate"].rolling(7).mean(), color=PRIMARY, linewidth=2.0, label="7-day Rolling Mean")
    axes[0, 0].plot(daily.index, daily["median_rate"].rolling(7).mean(), color=SECONDARY, linewidth=1.8, linestyle="--", label="7-day Rolling Median")
    axes[0, 0].set_title("posted_rate Over Time (train_test.csv)")
    axes[0, 0].set_ylabel("Posted Rate ($)")
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[0, 0].legend(fontsize=8.5)

    axes[0, 1].plot(daily.index, daily["mean_rpm"], color=TERTIARY, alpha=0.45, linewidth=0.9, label="Daily Mean $/mile")
    axes[0, 1].plot(daily.index, daily["mean_rpm"].rolling(7).mean(), color=TERTIARY, linewidth=2.0, label="7-day Rolling Mean")
    axes[0, 1].set_title("Rate per Mile ($/mile) Over Time")
    axes[0, 1].set_ylabel("Posted Rate / Distance ($/mile)")
    axes[0, 1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[0, 1].legend(fontsize=8.5)

    x_m = np.arange(len(monthly))
    axes[1, 0].plot(x_m, monthly["mean_rate"], marker="o", color=PRIMARY, linewidth=2, label="Mean Rate")
    axes[1, 0].plot(x_m, monthly["median_rate"], marker="s", color=SECONDARY, linewidth=2, label="Median Rate")
    axes[1, 0].set_xticks(x_m)
    axes[1, 0].set_xticklabels([str(p) for p in monthly.index], rotation=25)
    axes[1, 0].set_title("Monthly Mean vs Median posted_rate")
    axes[1, 0].set_ylabel("Posted Rate ($)")
    axes[1, 0].legend(fontsize=8.5)

    axes[1, 1].bar(dow.index, dow["mean_rpm"], color=PRIMARY, alpha=0.85)
    axes[1, 1].set_title("Mean Rate per Mile by Day of Week")
    axes[1, 1].set_ylabel("Mean $/mile")
    axes[1, 1].set_ylim(dow["mean_rpm"].min() * 0.92, dow["mean_rpm"].max() * 1.05)
    axes[1, 1].tick_params(axis="x", rotation=25)

    fig.suptitle("Temporal Freight Rate Patterns (train_test.csv, Jan–Oct 2025)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "08_temporal_rate_trends.png")


def plot_leakage_signal_check(train: pd.DataFrame, val: pd.DataFrame) -> None:
    tmp = train.copy()
    tmp["rate_per_mile"] = tmp["posted_rate"] / tmp["distance"]
    sample = tmp.sample(min(len(tmp), 6000), random_state=42)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    r_rpm = tmp["quote_signal"].corr(tmp["rate_per_mile"])
    axes[0].scatter(sample["quote_signal"], sample["rate_per_mile"], s=8, alpha=0.2, color=PRIMARY)
    axes[0].set_title(f"quote_signal vs rate_per_mile (r = {r_rpm:.3f})")
    axes[0].set_xlabel("quote_signal")
    axes[0].set_ylabel("posted_rate / distance ($/mile)")

    tmp["qs_x_dist"] = tmp["quote_signal"] * tmp["distance"]
    s2 = tmp.sample(min(len(tmp), 6000), random_state=42)
    r_qsd = tmp["qs_x_dist"].corr(tmp["posted_rate"])
    axes[1].scatter(s2["qs_x_dist"], s2["posted_rate"], s=8, alpha=0.2, color=SECONDARY)
    lim = max(tmp["qs_x_dist"].max(), tmp["posted_rate"].max())
    axes[1].plot([0, lim], [0, lim], color="#2C3E50", linestyle="--", linewidth=1.2, label="y = x")
    axes[1].set_title(f"quote_signal × distance vs posted_rate (r = {r_qsd:.3f})")
    axes[1].set_xlabel("quote_signal × distance")
    axes[1].set_ylabel("posted_rate ($)")
    axes[1].legend()

    tr_mkt = train.groupby("date_dt")["market_index"].mean()
    va_mkt = val.groupby("date_dt")["market_index"].mean()
    axes[2].plot(tr_mkt.index, tr_mkt.values, color=PRIMARY, linewidth=1.3, label="train_test")
    axes[2].plot(va_mkt.index, va_mkt.values, color=SECONDARY, linewidth=1.5, label="validation")
    axes[2].set_title("Daily Mean market_index (Train vs Val)")
    axes[2].set_ylabel("market_index")
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[2].legend()

    fig.suptitle("Potential Leakage & Feature Shift Diagnostics", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "09_leakage_signal_check.png")


def plot_december_context(train: pd.DataFrame) -> None:
    lane = train[
        (train["pickup"] == "Lexington")
        & (train["delivery"] == "Fort Wayne")
        & (train["equipment"] == "Dry Van")
    ].copy()
    similar = train[
        (train["equipment"] == "Dry Van")
        & (train["distance"].between(330, 390))
        & (train["weight"].between(28000, 36000))
    ].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    if not lane.empty:
        axes[0].scatter(lane["date_dt"], lane["posted_rate"], color=PRIMARY, s=28, alpha=0.75)
        axes[0].axhline(lane["posted_rate"].mean(), color=SECONDARY, linestyle="--", label=f"Mean: ${lane['posted_rate'].mean():,.2f}")
        axes[0].set_title(f"Historical Exact Lane: Lexington → Fort Wayne (n={len(lane)})")
        axes[0].set_ylabel("Posted Rate ($)")
        axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        axes[0].legend()
    else:
        axes[0].text(0.5, 0.5, "No exact historical rows found", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_title("Historical Exact Lane: Lexington → Fort Wayne (n=0)")

    axes[1].hist(similar["posted_rate"], bins=35, color=TERTIARY, alpha=0.8, edgecolor="white")
    axes[1].axvline(similar["posted_rate"].mean(), color=SECONDARY, linestyle="--", label=f"Mean: ${similar['posted_rate'].mean():,.2f}")
    axes[1].set_title(f"Similar Dry Van Loads (330–390 mi, 28k–36k lb; n={len(similar)})")
    axes[1].set_xlabel("Posted Rate ($)")
    axes[1].set_ylabel("Count")
    axes[1].legend()

    fig.suptitle("Historical Context for Fixed December 2025 Chart Inputs", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "10_december_lane_context.png")


def compute_detailed_metrics(datasets: dict[str, pd.DataFrame]) -> dict[str, Any]:
    train = datasets["train_test"]
    val = datasets["validation"]
    tmpl = datasets["validation_predictions_template"]
    dec = datasets["december_chart_inputs"]

    train_rate = train["posted_rate"]
    q25, q50, q75 = train_rate.quantile([0.25, 0.50, 0.75])
    iqr = q75 - q25
    lo, hi = q25 - 1.5 * iqr, q75 + 1.5 * iqr
    rpm = train_rate / train["distance"]

    # Haversine distance check
    def haversine_miles(lat1, lon1, lat2, lon2):
        r = 3958.7613
        p1, p2 = np.radians(lat1), np.radians(lat2)
        dp = np.radians(lat2 - lat1)
        dl = np.radians(lon2 - lon1)
        a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
        return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    hav = haversine_miles(
        train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"]
    )
    dist_ratio = train["distance"] / hav.replace(0, np.nan)

    # Unseen categories in validation and december
    unseen_val = {
        c: sorted(set(val[c].dropna()) - set(train[c].dropna()))
        for c in ["pickup", "delivery", "equipment"]
    }
    unseen_dec = {
        c: sorted(set(dec[c].dropna()) - set(train[c].dropna()))
        for c in ["pickup", "delivery", "equipment"]
    }

    # Exact lane & similar loads for December
    dec_lane = train[
        (train["pickup"] == "Lexington")
        & (train["delivery"] == "Fort Wayne")
    ]
    dec_lane_dv = dec_lane[dec_lane["equipment"] == "Dry Van"]

    # Duplicate checks without load_id
    feat_cols_no_id = [c for c in val.columns if c != "load_id"]
    tr_dup_no_id = int(train.duplicated(subset=feat_cols_no_id + ["posted_rate"]).sum())
    tr_dup_feats = int(train.duplicated(subset=feat_cols_no_id).sum())
    va_dup_feats = int(val.duplicated(subset=feat_cols_no_id).sum())

    # Template alignment check
    template_ids_match = set(tmpl["load_id"]) == set(val["load_id"])
    template_order_match = (tmpl["load_id"].values == val["load_id"].values).all()

    # City-to-coordinate consistency check
    pickup_coord_variants = int((train.groupby("pickup")[["pickup_lat", "pickup_lon"]].nunique().max(axis=1) > 1).sum())
    delivery_coord_variants = int((train.groupby("delivery")[["delivery_lat", "delivery_lon"]].nunique().max(axis=1) > 1).sum())

    # Same-city pickup/delivery
    same_city_train = int((train["pickup"] == train["delivery"]).sum())
    same_city_val = int((val["pickup"] == val["delivery"]).sum())

    # Equipment & month breakdown
    eq_stats = (
        train.assign(rpm=rpm)
        .groupby("equipment")
        .agg(
            count=("posted_rate", "count"),
            mean_rate=("posted_rate", "mean"),
            median_rate=("posted_rate", "median"),
            mean_dist=("distance", "mean"),
            mean_rpm=("rpm", "mean"),
        )
        .round(3)
        .to_dict(orient="index")
    )
    monthly_stats = (
        train.assign(month=train["date_dt"].dt.to_period("M").astype(str), rpm=rpm)
        .groupby("month")
        .agg(
            count=("posted_rate", "count"),
            mean_rate=("posted_rate", "mean"),
            median_rate=("posted_rate", "median"),
            mean_rpm=("rpm", "mean"),
            mean_market_index=("market_index", "mean"),
            mean_quote_signal=("quote_signal", "mean"),
        )
        .round(4)
        .to_dict(orient="index")
    )
    val_monthly = (
        val.assign(month=val["date_dt"].dt.to_period("M").astype(str))
        .groupby("month")
        .agg(
            count=("load_id", "count"),
            mean_market_index=("market_index", "mean"),
            mean_quote_signal=("quote_signal", "mean"),
        )
        .round(4)
        .to_dict(orient="index")
    )

    # Outlier inspection (upper IQR fence)
    upper_outliers = train[train_rate > hi]
    lower_outliers = train[train_rate < lo]

    return {
        "target_stats": {
            "mean": round(float(train_rate.mean()), 2),
            "median": round(float(q50), 2),
            "std": round(float(train_rate.std()), 2),
            "min": round(float(train_rate.min()), 2),
            "q25": round(float(q25), 2),
            "q75": round(float(q75), 2),
            "p95": round(float(train_rate.quantile(0.95)), 2),
            "p99": round(float(train_rate.quantile(0.99)), 2),
            "max": round(float(train_rate.max()), 2),
            "skewness": round(float(train_rate.skew()), 4),
            "iqr_lower_fence": round(float(lo), 2),
            "iqr_upper_fence": round(float(hi), 2),
            "upper_outlier_count": int(len(upper_outliers)),
            "lower_outlier_count": int(len(lower_outliers)),
            "upper_outlier_mean_distance": round(float(upper_outliers["distance"].mean()), 1)
            if len(upper_outliers)
            else None,
            "upper_outlier_mean_rpm": round(float((upper_outliers["posted_rate"] / upper_outliers["distance"]).mean()), 3)
            if len(upper_outliers)
            else None,
            "overall_mean_rpm": round(float(rpm.mean()), 3),
            "overall_median_rpm": round(float(rpm.median()), 3),
            "overall_min_rpm": round(float(rpm.min()), 3),
            "overall_max_rpm": round(float(rpm.max()), 3),
        },
        "distance_vs_haversine": {
            "ratio_min": round(float(dist_ratio.min()), 3),
            "ratio_median": round(float(dist_ratio.median()), 3),
            "ratio_max": round(float(dist_ratio.max()), 3),
            "haversine_corr_with_distance": round(float(hav.corr(train["distance"])), 4),
        },
        "duplicates": {
            "train_exact_no_id_with_target": tr_dup_no_id,
            "train_feature_only_no_id": tr_dup_feats,
            "val_feature_only_no_id": va_dup_feats,
        },
        "template_alignment": {
            "ids_match": bool(template_ids_match),
            "order_match": bool(template_order_match),
        },
        "consistency": {
            "pickup_cities_with_multiple_coords": pickup_coord_variants,
            "delivery_cities_with_multiple_coords": delivery_coord_variants,
            "same_city_train": same_city_train,
            "same_city_val": same_city_val,
        },
        "date_ranges": {
            "train_min": str(train["date_dt"].min().date()),
            "train_max": str(train["date_dt"].max().date()),
            "train_unique_dates": int(train["date_dt"].nunique()),
            "val_min": str(val["date_dt"].min().date()),
            "val_max": str(val["date_dt"].max().date()),
            "val_unique_dates": int(val["date_dt"].nunique()),
            "dec_min": str(dec["date_dt"].min().date()),
            "dec_max": str(dec["date_dt"].max().date()),
            "dec_unique_dates": int(dec["date_dt"].nunique()),
        },
        "unseen_categories": {
            "validation": unseen_val,
            "december": unseen_dec,
        },
        "december_context": {
            "exact_lane_all_equip_count": int(len(dec_lane)),
            "exact_lane_dry_van_count": int(len(dec_lane_dv)),
            "exact_lane_dry_van_mean_dist": round(float(dec_lane_dv["distance"].mean()), 2)
            if len(dec_lane_dv)
            else None,
            "exact_lane_dry_van_mean_rate": round(float(dec_lane_dv["posted_rate"].mean()), 2)
            if len(dec_lane_dv)
            else None,
            "distance_in_train_range": bool(
                train["distance"].min() <= 360 <= train["distance"].max()
            ),
            "weight_in_train_range": bool(
                train["weight"].min() <= 32000 <= train["weight"].max()
            ),
            "date_outside_train_range": bool(
                dec["date_dt"].min() > train["date_dt"].max()
            ),
        },
        "leakage_checks": {
            "corr_quote_signal_vs_posted_rate": round(float(train["quote_signal"].corr(train["posted_rate"])), 4),
            "corr_quote_signal_vs_rpm": round(float(train["quote_signal"].corr(rpm)), 4),
            "corr_quote_signal_x_dist_vs_posted_rate": round(
                float((train["quote_signal"] * train["distance"]).corr(train["posted_rate"])), 4
            ),
            "corr_market_index_vs_posted_rate": round(float(train["market_index"].corr(train["posted_rate"])), 4),
            "corr_market_index_vs_rpm": round(float(train["market_index"].corr(rpm)), 4),
            "val_market_index_mean": round(float(val["market_index"].mean()), 5),
            "train_market_index_mean": round(float(train["market_index"].mean()), 5),
            "val_quote_signal_mean": round(float(val["quote_signal"].mean()), 5),
            "train_quote_signal_mean": round(float(train["quote_signal"].mean()), 5),
        },
        "equipment_stats": eq_stats,
        "train_monthly_stats": monthly_stats,
        "val_monthly_stats": val_monthly,
    }


def main() -> None:
    configure_style()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    datasets = load_datasets()
    for name in ["train_test", "validation", "december_chart_inputs"]:
        datasets[name]["date_dt"] = pd.to_datetime(datasets[name]["date"], errors="coerce")

    # Save summaries using original columns (without helper date_dt)
    raw_datasets = {
        k: v.drop(columns=["date_dt"], errors="ignore") for k, v in datasets.items()
    }
    build_dataset_summary(raw_datasets)
    build_missing_values(raw_datasets)
    build_numerical_summary(raw_datasets)
    build_categorical_summary(raw_datasets)
    corr = build_correlation_matrix(raw_datasets["train_test"])

    train = datasets["train_test"]
    val = datasets["validation"]
    dec = datasets["december_chart_inputs"]

    plot_target_distribution(train)
    plot_numerical_distributions(train)
    plot_numerical_vs_target(train)
    plot_correlation_heatmap(corr)
    plot_equipment_analysis(train)
    plot_locations_analysis(train)
    plot_temporal_volume(train, val, dec)
    plot_temporal_rate_trends(train)
    plot_leakage_signal_check(train, val)
    plot_december_context(train)

    metrics = compute_detailed_metrics(datasets)
    (REPORT_DIR / "eda_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("EDA completed successfully.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
