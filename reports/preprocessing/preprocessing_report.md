# Phase 3 Preprocessing & Feature Engineering Report

This report documents the modular, leakage-safe preprocessing pipeline built in `src/preprocessing/` and verified on `train_test.csv`, `validation.csv`, and `december_chart_inputs.csv`. No machine learning models were trained and no predictions were generated in this phase.

## 1. Pipeline Architecture

```text
src/preprocessing/
├── __init__.py
├── data_loader.py              # Read-only CSV loaders + schema checks
├── cleaning.py                 # Training-only fitted DataCleaner
├── feature_engineering.py      # Deterministic, row-wise FeatureEngineer
└── preprocessing_pipeline.py   # Orchestration, safety assertions, CLI summary
```

The API follows scikit-learn conventions (`fit`, `transform`, `fit_transform_train`) using only already-installed packages (`numpy`, `pandas`). It can be dropped straight into a future training script or `sklearn` workflow in Phase 4.

## 2. Negative-Weight Investigation & Decision

EDA discovered **292 negative weights in `train_test.csv`** and **145 negative weights in `validation.csv`**. Comparing positive vs negative rows in `train_test.csv`:

| Subset | Count | Mean Magnitude | Std Dev | Min / Max Magnitude | Median \$/mile | Corr(raw weight, \$/mi) | Corr(`abs(weight)`, \$/mi) |
|---|---:|---:|---:|---|---:|---:|---:|
| Positive weight | 47,408 | 31,415.4 lb | 7,994.9 lb | 5,000 / 47,500 lb | \$2.1455 | +0.0932 | +0.0932 |
| Negative weight | 292 | 31,724.2 lb | 8,262.5 lb | 5,000 / 47,500 lb | \$2.1567 | **-0.0510** | **+0.0510** |
| Missing weight | 300 | — | — | — | \$2.1176 | — | — |

Negative-weight rates are consistent across equipment types (`Dry Van`: 0.57%, `Flatbed`: 0.80%, `Reefer`: 0.56%). Taking `abs(weight)` increases overall `corr(weight, rpm)` from **+0.0745 to +0.0928**.

**Decision:** Keep all rows, restore sign-flipped weights via `abs(weight)` (configurable via `handle_negative_weights="abs"` or `"keep"`), and preserve the original condition in a binary indicator column `weight_was_negative`.

## 3. Missing-Value Handling

All imputation statistics are fitted **exclusively on training data** inside `DataCleaner.fit()`:

- **`weight`**: 300 missing in train (0.63%), 165 missing in validation (1.38%), 0 in December.
  - Imputed with training median of `abs(weight)` (**31,496.0 lb**).
  - Flagged via `weight_was_missing` (`0`/`1`).
- **`market_index`**: 374 missing in train (0.78%), 249 missing in validation (2.08%), 31/31 missing in December (column absent).
  - Imputed with training median (**1.0558**).
  - Flagged via `market_index_was_missing` (`0`/`1`).
- **`quote_signal`** (only when `include_quote_signal=True`): imputed with training median (**2.05575**) and flagged via `quote_signal_was_missing`.

> **Important limitation for December:** Because `market_index` is absent from `december_chart_inputs.csv`, imputing with the training median (`1.0558`) is higher than the observed Nov–Dec 2025 validation mean (`0.9269`). In Phase 4 modeling/inference, we will compare models **with and without `market_index`** and evaluate an appropriate December market-level strategy without leaking validation targets.

## 4. Categorical Feature Preparation

- **`equipment`** (`Dry Van`, `Flatbed`, `Reefer`): deterministic one-hot encoding fitted strictly on training categories (`equip_Dry_Van`, `equip_Flatbed`, `equip_Reefer`). Any unseen equipment category safely encodes as all zeros.
- **`pickup` & `delivery`**:
  - Represented primarily through continuous geographic coordinates (`pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`), ensuring full generalization to the **8 unseen validation cities** (`725` unseen pickup rows, `722` unseen delivery rows; `1,447` combined).
  - Augmented with low-dimensional training-only relative frequency encodings (`pickup_train_freq`, `delivery_train_freq`; `0.0` for unseen cities) and binary flags (`pickup_is_unseen`, `delivery_is_unseen`).
  - Avoids high-dimensional one-hot matrices (64+64 columns) that would fail on unseen cities.

## 5. Geographic Feature Engineering

- Retains supplied `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon` and supplied `distance` (never blindly overwritten).
- Adds coordinate deltas (`delta_lat`, `delta_lon`, `abs_delta_lat`, `abs_delta_lon`), midpoint (`midpoint_lat`, `midpoint_lon`), `haversine_miles`, `distance_minus_haversine`, clipped `distance_to_haversine_ratio` (`[0, 20]`, guarding against perturbed short distances like `New Orleans ↔ Shreveport`), and circular bearing (`bearing_sin`, `bearing_cos`).
- Builds a **training-only city → `(lat, lon)` lookup** (64 cities). For `december_chart_inputs.csv`, all 31 rows (`Lexington → Fort Wayne`) are resolved cleanly via this lookup and marked `coords_from_lookup = 1`.

## 6. Date Feature Engineering

Purely row-wise transformations from `date` (zero future information):
- Integer/numeric calendar parts: `year`, `month`, `day`, `day_of_week`, `day_of_year`, `week_of_year`, `is_weekend`
- Cyclical encodings: `month_sin`, `month_cos`, `dow_sin`, `dow_cos`, `doy_sin`, `doy_cos`

## 7. `quote_signal` Treatment

Because Phase 2 EDA showed `quote_signal` flips correlation sign across months (`+0.48` vs `-0.47` vs `~0.00` in August) and resembles noise in `validation.csv` (`std = 0.220`), **it is excluded by default** (`include_quote_signal=False`, yielding **51 features**). Passing `include_quote_signal=True` enables controlled ablation experiments (**53 features**) in Phase 4 without code changes.

## 8. Leakage-Prevention Guarantees

1. `DataCleaner.fit()` only reads training feature columns; unit test `test_11_no_target_leakage_on_fit_independence` proves fitting with `posted_rate` completely dropped produces bit-for-bit identical `X_train`.
2. `posted_rate` and `load_id` are explicitly asserted absent from `X`.
3. Every feature matrix is asserted free of `NaN` and `±Inf`.
4. All original CSV files remain unmodified (SHA-256 verified inside `test_10_original_csvs_unchanged`).
5. Notice for Phase 4 CV: when running time-based cross-validation *inside* `train_test.csv`, `PreprocessingPipeline` must be re-fitted **inside each training fold** rather than once on the full training file.

## 9. Output Shapes & Verification Summary

- Default leakage-safe configuration (`include_quote_signal=False`):
  - `X_train`: `(48000, 51)` | `y_train`: `(48000,)`
  - `X_val`: `(12000, 51)`
  - `X_dec`: `(31, 51)`
- Optional ablation configuration (`include_quote_signal=True`):
  - `X_train`: `(48000, 53)` | `X_val`: `(12000, 53)` | `X_dec`: `(31, 53)`
- Unit tests: **11 / 11 passed** (`tests/preprocessing/test_preprocessing.py`).
- Machine-readable summary: [preprocessing_summary.json](preprocessing_summary.json).
- Feature dictionary: [feature_dictionary.md](feature_dictionary.md).
