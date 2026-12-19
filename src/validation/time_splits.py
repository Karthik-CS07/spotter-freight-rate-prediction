"""Expanding-window chronological splits for freight-rate forecasting.

All folds strictly enforce:
    max(train_dates) < min(val_dates)
No random shuffling is ever performed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ChronologicalFold:
    fold: int
    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    train_rows: int
    val_rows: int

    def metadata(self) -> dict[str, object]:
        return {
            "fold": self.fold,
            "name": self.name,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "val_start": self.val_start,
            "val_end": self.val_end,
            "train_rows": self.train_rows,
            "val_rows": self.val_rows,
        }


DEFAULT_EXPANDING_SPECS: list[tuple[str, str, str]] = [
    # (fold_name, val_start, val_end) — all earlier rows form the expanding train set
    ("fold_1_jun", "2025-06-01", "2025-06-30"),
    ("fold_2_jul", "2025-07-01", "2025-07-31"),
    ("fold_3_aug", "2025-08-01", "2025-08-31"),
    ("fold_4_sep", "2025-09-01", "2025-09-30"),
]

DEFAULT_HOLDOUT_START = "2025-10-01"
DEFAULT_HOLDOUT_END = "2025-10-31"


def build_expanding_window_folds(
    df: pd.DataFrame,
    date_col: str = "date",
    specs: list[tuple[str, str, str]] | None = None,
) -> list[ChronologicalFold]:
    """Create non-overlapping expanding-window chronological folds.

    October 2025 (2025-10-01 to 2025-10-31) is excluded from all CV folds so it
    remains available as an untouched final chronological holdout set.
    """
    fold_specs = specs if specs is not None else DEFAULT_EXPANDING_SPECS
    dt = pd.to_datetime(df[date_col], errors="raise")

    folds: list[ChronologicalFold] = []
    for i, (name, val_start_s, val_end_s) in enumerate(fold_specs, start=1):
        val_start = pd.Timestamp(val_start_s)
        val_end = pd.Timestamp(val_end_s)
        train_mask = dt < val_start
        val_mask = (dt >= val_start) & (dt <= val_end)

        train_idx = np.flatnonzero(train_mask.to_numpy())
        val_idx = np.flatnonzero(val_mask.to_numpy())
        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError(f"Empty train or validation split for {name}.")

        # Strict chronological separation guarantee
        tr_max = dt.iloc[train_idx].max()
        va_min = dt.iloc[val_idx].min()
        if not (tr_max < va_min):
            raise AssertionError(
                f"Chronological violation in {name}: train max {tr_max} >= val min {va_min}"
            )

        # Ensure chronological order within indices
        train_order = np.argsort(dt.iloc[train_idx].to_numpy(), kind="mergesort")
        val_order = np.argsort(dt.iloc[val_idx].to_numpy(), kind="mergesort")
        train_idx = train_idx[train_order]
        val_idx = val_idx[val_order]

        folds.append(
            ChronologicalFold(
                fold=i,
                name=name,
                train_idx=train_idx,
                val_idx=val_idx,
                train_start=str(dt.iloc[train_idx].min().date()),
                train_end=str(tr_max.date()),
                val_start=str(va_min.date()),
                val_end=str(dt.iloc[val_idx].max().date()),
                train_rows=int(len(train_idx)),
                val_rows=int(len(val_idx)),
            )
        )
    return folds


def get_holdout_split(
    df: pd.DataFrame,
    date_col: str = "date",
    holdout_start: str = DEFAULT_HOLDOUT_START,
    holdout_end: str = DEFAULT_HOLDOUT_END,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (pre_holdout_idx, holdout_idx) sorted chronologically."""
    dt = pd.to_datetime(df[date_col], errors="raise")
    h_start = pd.Timestamp(holdout_start)
    h_end = pd.Timestamp(holdout_end)
    pre_idx = np.flatnonzero((dt < h_start).to_numpy())
    hold_idx = np.flatnonzero(((dt >= h_start) & (dt <= h_end)).to_numpy())
    if len(pre_idx) == 0 or len(hold_idx) == 0:
        raise ValueError("Empty pre-holdout or holdout split.")
    pre_idx = pre_idx[np.argsort(dt.iloc[pre_idx].to_numpy(), kind="mergesort")]
    hold_idx = hold_idx[np.argsort(dt.iloc[hold_idx].to_numpy(), kind="mergesort")]
    return pre_idx, hold_idx
