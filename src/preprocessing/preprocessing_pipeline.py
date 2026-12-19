"""End-to-end preprocessing pipeline orchestration and verification CLI.

Compatible with sklearn-style fit/transform conventions (no extra dependencies).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .cleaning import DataCleaner, ID_COL, TARGET_COL
from .data_loader import (
    load_december_inputs,
    load_train_data,
    load_validation_data,
)
from .feature_engineering import FeatureEngineer


@dataclass
class PreprocessingConfig:
    handle_negative_weights: str = "abs"
    include_quote_signal: bool = False


@dataclass
class PreprocessingPipeline:
    """Fits strictly on training data and transforms train/validation/December identically."""

    config: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    cleaner: DataCleaner = field(init=False)
    engineer: FeatureEngineer = field(init=False)
    is_fitted_: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.cleaner = DataCleaner(
            handle_negative_weights=self.config.handle_negative_weights,
            include_quote_signal=self.config.include_quote_signal,
        )
        self.engineer = FeatureEngineer(
            include_quote_signal=self.config.include_quote_signal,
        )

    def fit(self, train_df: pd.DataFrame) -> "PreprocessingPipeline":
        cleaned = self.cleaner.fit_transform(train_df)
        self.engineer.fit(cleaned, equipment_categories=self.cleaner.equipment_categories_)
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
        """Return (X_features, load_ids_or_None). Never includes posted_rate in X."""
        if not self.is_fitted_:
            raise RuntimeError("Pipeline must be fitted on training data before transform().")

        cleaned = self.cleaner.transform(df)
        X = self.engineer.transform(cleaned)

        # Safety assertions
        if TARGET_COL in X.columns:
            raise AssertionError(f"Target leakage detected: '{TARGET_COL}' found in feature matrix.")
        if ID_COL in X.columns:
            raise AssertionError(f"Identifier leakage detected: '{ID_COL}' found in feature matrix.")
        if X.isna().any().any():
            bad = X.columns[X.isna().any()].tolist()
            raise ValueError(f"Unexpected NaN values in transformed features: {bad}")
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("Unexpected infinite values in transformed features.")

        ids = df[ID_COL].copy() if ID_COL in df.columns else None
        return X, ids

    def fit_transform_train(
        self, train_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Fit on train_df and return (X_train, y_train, train_ids)."""
        self.fit(train_df)
        X, ids = self.transform(train_df)
        y = train_df[TARGET_COL].astype(float).copy()
        assert ids is not None
        return X, y, ids

    @property
    def feature_names_(self) -> list[str]:
        return list(self.engineer.feature_names_)

    def summary(self) -> dict[str, Any]:
        return {
            "config": {
                "handle_negative_weights": self.config.handle_negative_weights,
                "include_quote_signal": self.config.include_quote_signal,
            },
            "cleaner": self.cleaner.metadata(),
            "feature_count": len(self.feature_names_),
            "feature_names": self.feature_names_,
        }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    report_dir = root / "reports" / "preprocessing"
    report_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_train_data(root / "data")
    val_df = load_validation_data(root / "data")
    dec_df = load_december_inputs(root / "data")

    # Default (leakage-safe) configuration: quote_signal EXCLUDED
    pipe = PreprocessingPipeline(
        PreprocessingConfig(handle_negative_weights="abs", include_quote_signal=False)
    )
    X_train, y_train, train_ids = pipe.fit_transform_train(train_df)
    X_val, val_ids = pipe.transform(val_df)
    X_dec, dec_ids = pipe.transform(dec_df)

    # Optional configuration check: quote_signal INCLUDED
    pipe_qs = PreprocessingPipeline(
        PreprocessingConfig(handle_negative_weights="abs", include_quote_signal=True)
    )
    X_train_qs, _, _ = pipe_qs.fit_transform_train(train_df)
    X_val_qs, _ = pipe_qs.transform(val_df)
    X_dec_qs, _ = pipe_qs.transform(dec_df)

    summary = pipe.summary()
    summary["shapes"] = {
        "X_train": list(X_train.shape),
        "y_train": list(y_train.shape),
        "X_val": list(X_val.shape),
        "X_dec": list(X_dec.shape),
        "X_train_with_quote_signal": list(X_train_qs.shape),
        "X_val_with_quote_signal": list(X_val_qs.shape),
        "X_dec_with_quote_signal": list(X_dec_qs.shape),
    }
    summary["checks"] = {
        "columns_match_train_val_dec": (
            list(X_train.columns) == list(X_val.columns) == list(X_dec.columns)
        ),
        "target_in_features": TARGET_COL in X_train.columns,
        "load_id_in_features": ID_COL in X_train.columns,
        "any_nan": bool(
            X_train.isna().any().any() or X_val.isna().any().any() or X_dec.isna().any().any()
        ),
        "any_inf": bool(
            not np.isfinite(X_train.to_numpy()).all()
            or not np.isfinite(X_val.to_numpy()).all()
            or not np.isfinite(X_dec.to_numpy()).all()
        ),
        "val_ids_exact_match": bool((val_ids.values == val_df[ID_COL].values).all()),
        "dec_ids_present": dec_ids is not None,
        "val_unseen_pickup_rows": int(X_val["pickup_is_unseen"].sum()),
        "val_unseen_delivery_rows": int(X_val["delivery_is_unseen"].sum()),
        "val_coords_from_lookup_rows": int(X_val["coords_from_lookup"].sum()),
        "dec_coords_from_lookup_rows": int(X_dec["coords_from_lookup"].sum()),
        "train_negative_weight_flagged": int(X_train["weight_was_negative"].sum()),
        "val_negative_weight_flagged": int(X_val["weight_was_negative"].sum()),
        "dec_negative_weight_flagged": int(X_dec["weight_was_negative"].sum()),
        "train_missing_market_index_flagged": int(X_train["market_index_was_missing"].sum()),
        "val_missing_market_index_flagged": int(X_val["market_index_was_missing"].sum()),
        "dec_missing_market_index_flagged": int(X_dec["market_index_was_missing"].sum()),
    }
    summary["optional_quote_signal_feature_count"] = int(X_train_qs.shape[1])

    out_path = report_dir / "preprocessing_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved preprocessing summary to {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
