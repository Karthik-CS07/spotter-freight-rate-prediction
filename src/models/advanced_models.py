"""Advanced regression models and target-transformation wrappers for Phase 5.

All models rely exclusively on already-installed scikit-learn (1.9.1) for fast,
deterministic, dependency-light experimentation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_RANDOM_STATE = 42


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    target_mode: str  # "raw", "log1p", or "rate_per_mile"
    description: str
    params: dict[str, Any]


MIN_POSITIVE_RATE = 0.01  # $0.01 lower bound strictly for final prediction safety
MAX_LOG1P_EXP_INPUT = 20.0  # float overflow guard only (expm1(20) ~ $485M)


def _validate_positive_distance(distance: pd.Series | np.ndarray) -> np.ndarray:
    d_arr = np.asarray(distance, dtype=float)
    if not np.isfinite(d_arr).all() or (d_arr <= 0).any():
        raise ValueError("Shipment distance must be finite and strictly positive (> 0).")
    return d_arr


def transform_target(
    y: pd.Series | np.ndarray,
    distance: pd.Series | np.ndarray,
    mode: str,
) -> np.ndarray:
    y_arr = np.asarray(y, dtype=float)
    if not np.isfinite(y_arr).all():
        raise ValueError("Target values must be finite.")
    if mode == "raw":
        return y_arr
    if mode == "log1p":
        if (y_arr < 0).any():
            raise ValueError("log1p target transform requires non-negative target values.")
        return np.log1p(y_arr)
    if mode == "rate_per_mile":
        d_arr = _validate_positive_distance(distance)
        return y_arr / d_arr
    raise ValueError(f"Unsupported target_mode: {mode}")


def inverse_transform_target(
    pred: np.ndarray,
    distance: pd.Series | np.ndarray,
    mode: str,
) -> np.ndarray:
    """Invert target transformation mathematically without silently altering valid values."""
    p_arr = np.asarray(pred, dtype=float)
    if not np.isfinite(p_arr).all():
        raise ValueError("Raw model predictions contain non-finite values.")
    if mode == "raw":
        return p_arr
    if mode == "log1p":
        if (p_arr > MAX_LOG1P_EXP_INPUT).any():
            raise ValueError(
                f"Predicted log1p value exceeds overflow guard ({MAX_LOG1P_EXP_INPUT})."
            )
        return np.expm1(p_arr)
    if mode == "rate_per_mile":
        d_arr = _validate_positive_distance(distance)
        return p_arr * d_arr
    raise ValueError(f"Unsupported target_mode: {mode}")


def ensure_positive_finite(
    predictions: np.ndarray,
    min_rate: float = MIN_POSITIVE_RATE,
) -> np.ndarray:
    """Explicit final prediction-safety step enforcing finite, strictly positive dollar rates.

    Required because score.py rejects non-positive or non-finite predicted_rate values.
    Applied only to model predictions, never to training targets.
    """
    p_arr = np.asarray(predictions, dtype=float)
    if not np.isfinite(p_arr).all():
        raise ValueError("Predictions contain NaN or Inf values.")
    return np.maximum(p_arr, float(min_rate))


def get_phase5_model_specs(random_state: int = DEFAULT_RANDOM_STATE) -> list[ModelSpec]:
    """Curated, computationally efficient Phase 5 comparison matrix."""
    return [
        # --- Linear / Robust Linear ---
        ModelSpec(
            name="ridge_raw",
            family="ridge",
            target_mode="raw",
            description="Phase 4 comparison: Ridge on raw posted_rate",
            params={"alpha": 10.0, "random_state": random_state},
        ),
        ModelSpec(
            name="ridge_rpm",
            family="ridge",
            target_mode="rate_per_mile",
            description="Ridge on posted_rate / distance",
            params={"alpha": 10.0, "random_state": random_state},
        ),
        ModelSpec(
            name="huber_raw",
            family="huber",
            target_mode="raw",
            description="Robust HuberRegressor on raw posted_rate",
            params={"epsilon": 1.35, "alpha": 1.0, "max_iter": 500},
        ),
        ModelSpec(
            name="huber_rpm",
            family="huber",
            target_mode="rate_per_mile",
            description="Robust HuberRegressor on posted_rate / distance",
            params={"epsilon": 1.35, "alpha": 1.0, "max_iter": 500},
        ),
        # --- HistGradientBoosting (L2 & L1) across all 3 target modes ---
        ModelSpec(
            name="hgb_l2_raw",
            family="hgb",
            target_mode="raw",
            description="HistGradientBoostingRegressor (squared_error) on raw posted_rate",
            params={
                "loss": "squared_error",
                "learning_rate": 0.05,
                "max_iter": 350,
                "max_depth": 8,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "random_state": random_state,
            },
        ),
        ModelSpec(
            name="hgb_l2_log1p",
            family="hgb",
            target_mode="log1p",
            description="HistGradientBoostingRegressor (squared_error) on log1p(posted_rate)",
            params={
                "loss": "squared_error",
                "learning_rate": 0.05,
                "max_iter": 350,
                "max_depth": 8,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "random_state": random_state,
            },
        ),
        ModelSpec(
            name="hgb_l2_rpm",
            family="hgb",
            target_mode="rate_per_mile",
            description="HistGradientBoostingRegressor (squared_error) on posted_rate / distance",
            params={
                "loss": "squared_error",
                "learning_rate": 0.05,
                "max_iter": 350,
                "max_depth": 8,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "random_state": random_state,
            },
        ),
        ModelSpec(
            name="hgb_l1_raw",
            family="hgb",
            target_mode="raw",
            description="HistGradientBoostingRegressor (absolute_error / MAE) on raw posted_rate",
            params={
                "loss": "absolute_error",
                "learning_rate": 0.05,
                "max_iter": 350,
                "max_depth": 8,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "random_state": random_state,
            },
        ),
        ModelSpec(
            name="hgb_l1_log1p",
            family="hgb",
            target_mode="log1p",
            description="HistGradientBoostingRegressor (absolute_error / MAE) on log1p(posted_rate)",
            params={
                "loss": "absolute_error",
                "learning_rate": 0.05,
                "max_iter": 350,
                "max_depth": 8,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "random_state": random_state,
            },
        ),
        ModelSpec(
            name="hgb_l1_rpm",
            family="hgb",
            target_mode="rate_per_mile",
            description="HistGradientBoostingRegressor (absolute_error / MAE) on posted_rate / distance",
            params={
                "loss": "absolute_error",
                "learning_rate": 0.05,
                "max_iter": 350,
                "max_depth": 8,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "random_state": random_state,
            },
        ),
        # --- Classic GradientBoostingRegressor (Huber loss on rate_per_mile) ---
        ModelSpec(
            name="gbr_huber_rpm",
            family="gbr",
            target_mode="rate_per_mile",
            description="GradientBoostingRegressor (huber) on posted_rate / distance",
            params={
                "loss": "huber",
                "alpha": 0.9,
                "n_estimators": 200,
                "learning_rate": 0.05,
                "max_depth": 5,
                "min_samples_leaf": 15,
                "subsample": 0.8,
                "random_state": random_state,
            },
        ),
        # --- ExtraTrees tuned on rate_per_mile ---
        ModelSpec(
            name="extra_trees_tuned_rpm",
            family="extra_trees",
            target_mode="rate_per_mile",
            description="Tuned ExtraTreesRegressor on posted_rate / distance",
            params={
                "n_estimators": 80,
                "max_depth": 22,
                "min_samples_leaf": 3,
                "max_features": 0.5,
                "random_state": random_state,
                "n_jobs": 1,
            },
        ),
    ]


def build_estimator(spec: ModelSpec) -> RegressorMixin:
    if spec.family == "ridge":
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(**spec.params))])
    if spec.family == "huber":
        return Pipeline([("scaler", StandardScaler()), ("model", HuberRegressor(**spec.params))])
    if spec.family == "hgb":
        return HistGradientBoostingRegressor(**spec.params)
    if spec.family == "gbr":
        return GradientBoostingRegressor(**spec.params)
    if spec.family == "extra_trees":
        return ExtraTreesRegressor(**spec.params)
    raise ValueError(f"Unknown model family: {spec.family}")
