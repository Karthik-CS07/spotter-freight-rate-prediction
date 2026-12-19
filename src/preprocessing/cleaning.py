"""Training-only fitted data cleaning and schema normalization.

All statistics (imputation medians, city coordinate lookups, category vocabularies,
and relative city frequencies) are learned exclusively from the training DataFrame
passed to ``fit()``. Validation and December data never influence any fitted parameter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


TARGET_COL = "posted_rate"
ID_COL = "load_id"
COORD_COLS = ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon")


@dataclass
class DataCleaner:
    """Cleans raw freight load records without modifying inputs or leaking targets."""

    handle_negative_weights: str = "abs"  # "abs" or "keep"
    include_quote_signal: bool = False

    # Fitted attributes (training data only)
    weight_median_: float = field(init=False, default=0.0)
    market_index_median_: float = field(init=False, default=1.0)
    quote_signal_median_: float = field(init=False, default=2.0)
    city_coords_: dict[str, tuple[float, float]] = field(init=False, default_factory=dict)
    fallback_lat_: float = field(init=False, default=0.0)
    fallback_lon_: float = field(init=False, default=0.0)
    known_pickup_cities_: set[str] = field(init=False, default_factory=set)
    known_delivery_cities_: set[str] = field(init=False, default_factory=set)
    pickup_freq_: dict[str, float] = field(init=False, default_factory=dict)
    delivery_freq_: dict[str, float] = field(init=False, default_factory=dict)
    equipment_categories_: list[str] = field(init=False, default_factory=list)
    is_fitted_: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        if self.handle_negative_weights not in {"abs", "keep"}:
            raise ValueError("handle_negative_weights must be 'abs' or 'keep'")

    def fit(self, df: pd.DataFrame) -> "DataCleaner":
        """Learn all cleaning parameters from training rows only."""
        # Weight median computed on non-negative weights when using abs handling
        w = pd.to_numeric(df["weight"], errors="coerce")
        if self.handle_negative_weights == "abs":
            w = w.abs()
        self.weight_median_ = float(w.median())

        # Market index median
        if "market_index" in df.columns:
            mi = pd.to_numeric(df["market_index"], errors="coerce")
            self.market_index_median_ = float(mi.median())
        else:
            self.market_index_median_ = 1.0

        # Quote signal median (only used when include_quote_signal=True)
        if "quote_signal" in df.columns:
            qs = pd.to_numeric(df["quote_signal"], errors="coerce")
            self.quote_signal_median_ = float(qs.median())
        else:
            self.quote_signal_median_ = 2.0

        # City-to-coordinate lookup built exclusively from training data
        coords: dict[str, tuple[float, float]] = {}
        for city_col, lat_col, lon_col in [
            ("pickup", "pickup_lat", "pickup_lon"),
            ("delivery", "delivery_lat", "delivery_lon"),
        ]:
            if {city_col, lat_col, lon_col}.issubset(df.columns):
                grouped = (
                    df[[city_col, lat_col, lon_col]]
                    .dropna()
                    .groupby(city_col)[[lat_col, lon_col]]
                    .median()
                )
                for city, row in grouped.iterrows():
                    city_str = str(city)
                    if city_str not in coords:
                        coords[city_str] = (float(row[lat_col]), float(row[lon_col]))
        self.city_coords_ = coords

        # Fallback coordinates from training medians (for unexpected missing coords + unseen city)
        all_lats = [v[0] for v in coords.values()]
        all_lons = [v[1] for v in coords.values()]
        self.fallback_lat_ = float(np.median(all_lats)) if all_lats else 0.0
        self.fallback_lon_ = float(np.median(all_lons)) if all_lons else 0.0

        # Known cities & training-only relative frequencies
        self.known_pickup_cities_ = set(df["pickup"].dropna().astype(str))
        self.known_delivery_cities_ = set(df["delivery"].dropna().astype(str))
        self.pickup_freq_ = (
            df["pickup"].astype(str).value_counts(normalize=True).to_dict()
        )
        self.delivery_freq_ = (
            df["delivery"].astype(str).value_counts(normalize=True).to_dict()
        )

        # Equipment categories sorted deterministically
        self.equipment_categories_ = sorted(
            df["equipment"].dropna().astype(str).unique().tolist()
        )
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted cleaning rules to a DataFrame (returns a fresh copy)."""
        if not self.is_fitted_:
            raise RuntimeError("DataCleaner must be fitted on training data before transform().")

        out = pd.DataFrame(index=df.index)

        # Preserve identifiers/metadata only as separate attributes (never as features in X)
        out["pickup"] = df["pickup"].fillna("<UNKNOWN>").astype(str)
        out["delivery"] = df["delivery"].fillna("<UNKNOWN>").astype(str)
        out["equipment"] = df["equipment"].fillna("<UNKNOWN>").astype(str)
        out["date"] = pd.to_datetime(df["date"], errors="raise")
        out["distance"] = pd.to_numeric(df["distance"], errors="coerce").astype(float)
        if out["distance"].isna().any():
            raise ValueError("Unexpected missing or invalid distance values encountered.")

        # Weight handling + explicit flags
        raw_weight = pd.to_numeric(df["weight"], errors="coerce").astype(float)
        out["weight_was_missing"] = raw_weight.isna().astype(np.int8)
        out["weight_was_negative"] = (raw_weight < 0).fillna(False).astype(np.int8)
        cleaned_weight = raw_weight.abs() if self.handle_negative_weights == "abs" else raw_weight.copy()
        out["weight"] = cleaned_weight.fillna(self.weight_median_).astype(float)

        # Market index handling + missing indicator
        if "market_index" in df.columns:
            raw_mi = pd.to_numeric(df["market_index"], errors="coerce").astype(float)
            out["market_index_was_missing"] = raw_mi.isna().astype(np.int8)
            out["market_index"] = raw_mi.fillna(self.market_index_median_).astype(float)
        else:
            out["market_index_was_missing"] = np.int8(1)
            out["market_index"] = float(self.market_index_median_)

        # Optional quote_signal (excluded from model matrix by default due to leakage risk)
        if self.include_quote_signal:
            if "quote_signal" in df.columns:
                raw_qs = pd.to_numeric(df["quote_signal"], errors="coerce").astype(float)
                out["quote_signal_was_missing"] = raw_qs.isna().astype(np.int8)
                out["quote_signal"] = raw_qs.fillna(self.quote_signal_median_).astype(float)
            else:
                out["quote_signal_was_missing"] = np.int8(1)
                out["quote_signal"] = float(self.quote_signal_median_)

        # Coordinate handling (uses supplied coordinates when available, else training lookup)
        coords_from_lookup = pd.Series(0, index=df.index, dtype=np.int8)
        for prefix in ("pickup", "delivery"):
            lat_col, lon_col = f"{prefix}_lat", f"{prefix}_lon"
            if lat_col in df.columns and lon_col in df.columns:
                lat = pd.to_numeric(df[lat_col], errors="coerce").astype(float)
                lon = pd.to_numeric(df[lon_col], errors="coerce").astype(float)
                need_lookup = lat.isna() | lon.isna()
            else:
                lat = pd.Series(np.nan, index=df.index, dtype=float)
                lon = pd.Series(np.nan, index=df.index, dtype=float)
                need_lookup = pd.Series(True, index=df.index)

            if need_lookup.any():
                coords_from_lookup = coords_from_lookup | need_lookup.astype(np.int8)
                lookup_lat = out.loc[need_lookup, prefix].map(
                    lambda c: self.city_coords_.get(c, (self.fallback_lat_, self.fallback_lon_))[0]
                )
                lookup_lon = out.loc[need_lookup, prefix].map(
                    lambda c: self.city_coords_.get(c, (self.fallback_lat_, self.fallback_lon_))[1]
                )
                lat.loc[need_lookup] = lookup_lat.astype(float)
                lon.loc[need_lookup] = lookup_lon.astype(float)

            out[lat_col] = lat.astype(float)
            out[lon_col] = lon.astype(float)

        out["coords_from_lookup"] = coords_from_lookup.astype(np.int8)

        # Unseen city indicators & training-only relative frequencies
        out["pickup_is_unseen"] = (~out["pickup"].isin(self.known_pickup_cities_)).astype(np.int8)
        out["delivery_is_unseen"] = (~out["delivery"].isin(self.known_delivery_cities_)).astype(np.int8)
        out["pickup_train_freq"] = out["pickup"].map(self.pickup_freq_).fillna(0.0).astype(float)
        out["delivery_train_freq"] = out["delivery"].map(self.delivery_freq_).fillna(0.0).astype(float)

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def metadata(self) -> dict[str, Any]:
        if not self.is_fitted_:
            return {}
        return {
            "handle_negative_weights": self.handle_negative_weights,
            "include_quote_signal": self.include_quote_signal,
            "weight_median": round(self.weight_median_, 4),
            "market_index_median": round(self.market_index_median_, 5),
            "quote_signal_median": round(self.quote_signal_median_, 5),
            "known_city_coords_count": len(self.city_coords_),
            "known_pickup_cities_count": len(self.known_pickup_cities_),
            "known_delivery_cities_count": len(self.known_delivery_cities_),
            "equipment_categories": self.equipment_categories_,
        }
