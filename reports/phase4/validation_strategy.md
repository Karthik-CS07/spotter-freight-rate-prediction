# Phase 4 Validation Strategy

## 1. Dataset Roles

| Dataset | Rows | Dates | Target (`posted_rate`) | Role |
|---|---:|---|---|---|
| `data/train_test.csv` | 48,000 | 2025-01-01 to 2025-10-31 | Present | Chronological CV (Jan–Sep) + untouched final holdout (Oct) |
| `data/validation.csv` | 12,000 | 2025-11-01 to 2025-12-31 | Absent | Final unlabeled inference set (never used in training or metrics) |
| `data/december_chart_inputs.csv` | 31 | 2025-12-01 to 2025-12-31 | Absent | Fixed December sensitivity curve (never used in training or metrics) |

## 2. Why Expanding-Window Chronological Validation?

The assessment requires predicting **future** freight rates (November–December 2025) from past loads (January–October 2025). A random k-fold split would leak same-day and future market regimes into training, mask temporal extrapolation errors, and hide instability in features such as `quote_signal`.

Expanding-window validation mirrors deployment:
1. Every fold sorts records strictly by `date` with **zero shuffling**.
2. Every fold enforces `max(train_dates) < min(val_dates)`.
3. Validation windows are contiguous, non-overlapping calendar months.
4. **October 2025 (4,853 rows)** is completely excluded from all 4 CV folds so it remains available as an untouched chronological holdout for Phase 5 final model selection.

## 3. Fold Definitions

| Fold | Name | Train Window | Train Rows | Validation Window | Val Rows |
|---:|---|---|---:|---|---:|
| 1 | `fold_1_jun` | 2025-01-01 to 2025-05-31 | 24,023 | 2025-06-01 to 2025-06-30 | 4,783 |
| 2 | `fold_2_jul` | 2025-01-01 to 2025-06-30 | 28,806 | 2025-07-01 to 2025-07-31 | 4,912 |
| 3 | `fold_3_aug` | 2025-01-01 to 2025-07-31 | 33,718 | 2025-08-01 to 2025-08-31 | 4,759 |
| 4 | `fold_4_sep` | 2025-01-01 to 2025-08-31 | 38,477 | 2025-09-01 to 2025-09-30 | 4,670 |
| Holdout | Reserved | 2025-01-01 to 2025-09-30 | 43,147 | 2025-10-01 to 2025-10-31 | 4,853 |

These folds also cover all three `quote_signal` regimes observed during EDA:
- Fold 1 (June): positive correlation (`+0.48`)
- Fold 2 (July): negative correlation (`-0.47`)
- Fold 3 (August): near-zero noise (`-0.01`, similar spread to `validation.csv`)
- Fold 4 (September): positive correlation (`+0.48`)

## 4. Per-Fold Leakage Prevention

Inside `src/experiments/run_baseline_experiments.py::prepare_fold_matrices()`:
1. A **brand-new `PreprocessingPipeline`** is instantiated inside every `(experiment, fold)`.
2. `.fit_transform_train()` is called **only** on `train_df.iloc[fold.train_idx]`.
3. Imputation medians (`weight`, `market_index`, `quote_signal`), the city-to-coordinate lookup, city frequency encodings, and equipment vocabularies are all learned strictly from that fold's training rows.
4. For `Ridge`, `StandardScaler` is wrapped inside an `sklearn.pipeline.Pipeline` so scaling is fitted only on the fold's training matrix.
5. `posted_rate` and `load_id` are explicitly asserted absent from `X_train` and `X_val`.

This behavior is automatically verified in `tests/validation/test_time_splits_and_leakage.py` (checking that learned fold medians genuinely vary across expanding windows).
