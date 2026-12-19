"""Leakage-free geographic, temporal, freight, and equipment feature engineering."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


EARTH_RADIUS_MILES = 3958.7613


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    p1 = np.radians(lat1.to_numpy(dtype=float))
    p2 = np.radians(lat2.to_numpy(dtype=float))
    dp = np.radians((lat2 - lat1).to_numpy(dtype=float))
    dl = np.radians((lon2 - lon1).to_numpy(dtype=float))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    miles = 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return pd.Series(miles, index=lat1.index, dtype=float)


def bearing_radians(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    p1 = np.radians(lat1.to_numpy(dtype=float))
    p2 = np.radians(lat2.to_numpy(dtype=float))
    dl = np.radians((lon2 - lon1).to_numpy(dtype=float))
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return pd.Series(np.arctan2(y, x), index=lat1.index, dtype=float)


def _safe_equip_col(category: str) -> str:
    return "equip_" + category.replace(" ", "_").replace("-", "_")


@dataclass
class FeatureEngineer:
    """Builds identical numeric feature matrices from cleaned DataFrames."""

    include_quote_signal: bool = False
    equipment_categories_: list[str] = field(init=False, default_factory=list)
    feature_names_: list[str] = field(init=False, default_factory=list)
    is_fitted_: bool = field(init=False, default=False)

    def fit(self, cleaned_df: pd.DataFrame, equipment_categories: list[str]) -> "FeatureEngineer":
        self.equipment_categories_ = list(equipment_categories)
        self.is_fitted_ = True
        sample_out = self.transform(cleaned_df.head(1))
        self.feature_names_ = list(sample_out.columns)
        return self

    def transform(self, cleaned_df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("FeatureEngineer must be fitted before transform().")

        df = cleaned_df
        feat = pd.DataFrame(index=df.index)

        # 1. Core numerical & cleaning indicator features
        feat["distance"] = df["distance"].astype(float)
        feat["log_distance"] = np.log1p(np.maximum(feat["distance"], 0.0))
        feat["sqrt_distance"] = np.sqrt(np.maximum(feat["distance"], 0.0))

        feat["weight"] = df["weight"].astype(float)
        feat["log_weight"] = np.log1p(np.maximum(feat["weight"], 0.0))
        feat["weight_was_missing"] = df["weight_was_missing"].astype(float)
        feat["weight_was_negative"] = df["weight_was_negative"].astype(float)
        feat["weight_per_mile"] = feat["weight"] / np.maximum(feat["distance"], 1.0)

        feat["market_index"] = df["market_index"].astype(float)
        feat["market_index_was_missing"] = df["market_index_was_missing"].astype(float)
        feat["market_index_x_log_distance"] = feat["market_index"] * feat["log_distance"]

        if self.include_quote_signal:
            feat["quote_signal"] = df["quote_signal"].astype(float)
            feat["quote_signal_was_missing"] = df["quote_signal_was_missing"].astype(float)

        # 2. Geographic features
        feat["pickup_lat"] = df["pickup_lat"].astype(float)
        feat["pickup_lon"] = df["pickup_lon"].astype(float)
        feat["delivery_lat"] = df["delivery_lat"].astype(float)
        feat["delivery_lon"] = df["delivery_lon"].astype(float)

        feat["delta_lat"] = feat["delivery_lat"] - feat["pickup_lat"]
        feat["delta_lon"] = feat["delivery_lon"] - feat["pickup_lon"]
        feat["abs_delta_lat"] = feat["delta_lat"].abs()
        feat["abs_delta_lon"] = feat["delta_lon"].abs()
        feat["midpoint_lat"] = 0.5 * (feat["pickup_lat"] + feat["delivery_lat"])
        feat["midpoint_lon"] = 0.5 * (feat["pickup_lon"] + feat["delivery_lon"])

        hav = haversine_miles(
            feat["pickup_lat"], feat["pickup_lon"], feat["delivery_lat"], feat["delivery_lon"]
        )
        feat["haversine_miles"] = hav
        feat["distance_minus_haversine"] = feat["distance"] - hav
        # Guard against near-zero haversine distances (e.g., clipped/perturbed city coords)
        feat["distance_to_haversine_ratio"] = np.clip(
            feat["distance"] / np.maximum(hav, 1.0), 0.0, 20.0
        )

        brng = bearing_radians(
            feat["pickup_lat"], feat["pickup_lon"], feat["delivery_lat"], feat["delivery_lon"]
        )
        feat["bearing_sin"] = np.sin(brng)
        feat["bearing_cos"] = np.cos(brng)

        feat["coords_from_lookup"] = df["coords_from_lookup"].astype(float)
        feat["pickup_is_unseen"] = df["pickup_is_unseen"].astype(float)
        feat["delivery_is_unseen"] = df["delivery_is_unseen"].astype(float)
        feat["pickup_train_freq"] = df["pickup_train_freq"].astype(float)
        feat["delivery_train_freq"] = df["delivery_train_freq"].astype(float)

        # 3. Date / temporal features (purely row-wise; no future information)
        dt = pd.to_datetime(df["date"])
        feat["year"] = dt.dt.year.astype(float)
        feat["month"] = dt.dt.month.astype(float)
        feat["day"] = dt.dt.day.astype(float)
        feat["day_of_week"] = dt.dt.dayofweek.astype(float)
        feat["day_of_year"] = dt.dt.dayofyear.astype(float)
        feat["week_of_year"] = dt.dt.isocalendar().week.astype(float)
        feat["is_weekend"] = (dt.dt.dayofweek >= 5).astype(float)

        feat["month_sin"] = np.sin(2.0 * np.pi * feat["month"] / 12.0)
        feat["month_cos"] = np.cos(2.0 * np.pi * feat["month"] / 12.0)
        feat["dow_sin"] = np.sin(2.0 * np.pi * feat["day_of_week"] / 7.0)
        feat["dow_cos"] = np.cos(2.0 * np.pi * feat["day_of_week"] / 7.0)
        feat["doy_sin"] = np.sin(2.0 * np.pi * feat["day_of_year"] / 365.25)
        feat["doy_cos"] = np.cos(2.0 * np.pi * feat["day_of_year"] / 365.25)

        # 4. Equipment one-hot encoding (fixed categories from training only)
        eq = df["equipment"].astype(str)
        for cat in self.equipment_categories_:
            col_name = _safe_equip_col(cat)
            feat[col_name] = (eq == cat).astype(float)

        # 5. Domain interactions (equipment x distance, equipment x weight)
        for cat in self.equipment_categories_:
            if cat == "Dry Van":
                # Dry Van serves as the baseline category to avoid collinearity
                continue
            col_name = _safe_equip_col(cat)
            feat[f"{col_name}_x_distance"] = feat[col_name] * feat["distance"]
            feat[f"{col_name}_x_log_weight"] = feat[col_name] * feat["log_weight"]

        if self.feature_names_:
            feat = feat[self.feature_names_]

        return feat
