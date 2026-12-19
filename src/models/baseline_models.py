"""Baseline regression models with explicit, reproducible parameters."""

from __future__ import annotations

from typing import Any

from sklearn.base import RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_RANDOM_STATE = 42


def get_baseline_params(random_state: int = DEFAULT_RANDOM_STATE) -> dict[str, dict[str, Any]]:
    return {
        "dummy_median": {"strategy": "median"},
        "ridge": {"scaler": "StandardScaler", "alpha": 10.0, "random_state": random_state},
        "random_forest": {
            "n_estimators": 80,
            "max_depth": 16,
            "min_samples_leaf": 5,
            "max_features": 0.5,
            "random_state": random_state,
            "n_jobs": 1,
        },
        "extra_trees": {
            "n_estimators": 80,
            "max_depth": 18,
            "min_samples_leaf": 5,
            "max_features": 0.5,
            "random_state": random_state,
            "n_jobs": 1,
        },
    }


def build_baseline_models(random_state: int = DEFAULT_RANDOM_STATE) -> dict[str, RegressorMixin]:
    """Return fresh, unfitted baseline estimator instances."""
    return {
        "dummy_median": DummyRegressor(strategy="median"),
        "ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=10.0, random_state=random_state)),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=80,
            max_depth=16,
            min_samples_leaf=5,
            max_features=0.5,
            random_state=random_state,
            n_jobs=1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=80,
            max_depth=18,
            min_samples_leaf=5,
            max_features=0.5,
            random_state=random_state,
            n_jobs=1,
        ),
    }
