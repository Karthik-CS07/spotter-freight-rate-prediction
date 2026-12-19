"""Read-only dataset loaders for the Spotter Freight Rate Assessment."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

TRAIN_REQUIRED_COLS = {
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
    "posted_rate",
}

VAL_REQUIRED_COLS = TRAIN_REQUIRED_COLS - {"posted_rate"}

DECEMBER_REQUIRED_COLS = {
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
}


def _validate_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def load_train_data(data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    path = Path(data_dir) / "train_test.csv"
    df = pd.read_csv(path)
    _validate_columns(df, TRAIN_REQUIRED_COLS, "train_test.csv")
    return df


def load_validation_data(data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    path = Path(data_dir) / "validation.csv"
    df = pd.read_csv(path)
    _validate_columns(df, VAL_REQUIRED_COLS, "validation.csv")
    return df


def load_prediction_template(data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    path = Path(data_dir) / "validation_predictions_template.csv"
    df = pd.read_csv(path)
    _validate_columns(df, {"load_id", "predicted_rate"}, "validation_predictions_template.csv")
    return df


def load_december_inputs(data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    path = Path(data_dir) / "december_chart_inputs.csv"
    df = pd.read_csv(path)
    _validate_columns(df, DECEMBER_REQUIRED_COLS, "december_chart_inputs.csv")
    return df
