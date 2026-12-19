# Exploratory Data Analysis (EDA) Report — Spotter Freight Rate Assessment

Generated from `src/eda/run_eda.py` using the unmodified CSV files inside `data/`. No preprocessing, imputation, outlier removal, feature engineering, model training, or prediction generation has been performed.

## 1. Dataset Overview

| Dataset | Rows | Columns | Date Range | Duplicate Rows | Missing Cells |
|---|---:|---:|---|---:|---:|
| `data/train_test.csv` | 48,000 | 14 | 2025-01-01 to 2025-10-31 (304 days) | 0 | 674 (0.10%) |
| `data/validation.csv` | 12,000 | 13 | 2025-11-01 to 2025-12-31 (61 days) | 0 | 414 (0.27%) |
| `data/validation_predictions_template.csv` | 12,000 | 2 | N/A | 0 | 12,000 (50.00%, `predicted_rate` empty) |
| `data/december_chart_inputs.csv` | 31 | 7 | 2025-12-01 to 2025-12-31 (31 days) | 0 | 31 (14.29%, `predicted_rate` empty) |

- **Schema compatibility:** `validation.csv` contains the exact same 13 feature columns as `train_test.csv`, minus the target column `posted_rate`.
- **Template alignment:** `validation_predictions_template.csv` matches `validation.csv` on both the exact set and exact row order of all 12,000 `load_id` values (`TE-000001` to `TE-012000`).
- **December inputs:** `december_chart_inputs.csv` contains only 7 columns (`pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`, `predicted_rate`). It omits `load_id`, coordinates (`pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`), `market_index`, and `quote_signal`.

Full tabular outputs: [dataset_summary.csv](dataset_summary.csv), [missing_values.csv](missing_values.csv).

## 2. Target Variable Analysis (`posted_rate`)

| Statistic | Value |
|---|---:|
| Mean | \$2,373.98 |
| Median | \$2,030.76 |
| Std Dev | \$1,486.49 |
| Min | \$57.22 |
| Q1 (25th) | \$1,251.55 |
| Q3 (75th) | \$3,330.75 |
| 95th percentile | \$4,953.77 |
| 99th percentile | \$5,972.83 |
| Max | \$25,533.00 |
| Skewness | 1.9024 |
| Upper IQR Fence (`Q3 + 1.5*IQR`) | \$6,449.54 (260 rows above) |
| Lower IQR Fence (`Q1 - 1.5*IQR`) | -\$1,867.24 (0 rows below) |

Rate per mile (`posted_rate / distance`) highlights the tails even more clearly:
- **Median:** \$2.145/mi | **Mean:** \$2.215/mi
- **1st to 99th percentile:** \$1.674/mi to \$3.177/mi (98% of loads)
- **Extreme low tail:** 329 rows below \$1.00/mi (min \$0.334/mi)
- **Extreme high tail:** 340 rows above \$4.00/mi (max \$14.125/mi; p99.5 is \$6.314/mi, p99.9 is \$10.069/mi)
- The 260 rows above the upper IQR fence (\$6,449.54) average 2,080.4 miles and **\$5.905/mi**, which is ~2.7× the overall median rate per mile — strongly pointing to heavy-tail spikes or synthetic outliers rather than just long distances.

Chart: [01_target_distribution.png](charts/01_target_distribution.png)

## 3. Numerical Features & Correlations

Full descriptive statistics: [numerical_summary.csv](numerical_summary.csv). Correlation matrix: [correlation_matrix.csv](correlation_matrix.csv).

Key Pearson correlations with `posted_rate` in `train_test.csv`:
- **`distance`:** `+0.9085` (dominant driver of total freight rate)
- **`delivery_lon` / `pickup_lon`:** `-0.2571` / `-0.2551` (reflects longer cross-country hauls involving western cities)
- **`delivery_lat` / `pickup_lat`:** `-0.0920` / `-0.0909`
- **`quote_signal`:** `-0.0399` (misleading near-zero linear correlation — see Section 6)
- **`weight`:** `+0.0348` (attenuated by negative sign-flipped weights)
- **`market_index`:** `+0.0342` (modest linear correlation with raw total rate; `+0.0835` with `posted_rate / distance`)

Charts:
- [02_numerical_distributions.png](charts/02_numerical_distributions.png)
- [03_numerical_vs_target.png](charts/03_numerical_vs_target.png)
- [04_correlation_heatmap.png](charts/04_correlation_heatmap.png)

## 4. Categorical Features

Full breakdowns: [categorical_summary.csv](categorical_summary.csv).

### Equipment Type (`train_test.csv`)
| Equipment | Count | Mean Rate | Median Rate | Mean Distance | Mean \$/mile |
|---|---:|---:|---:|---:|---:|
| Dry Van | 27,202 | \$2,271.55 | \$1,953.04 | 1,137.3 mi | \$2.115 |
| Reefer | 12,045 | \$2,553.64 | \$2,196.67 | 1,135.1 mi | \$2.383 |
| Flatbed | 8,753 | \$2,445.09 | \$2,076.81 | 1,132.5 mi | \$2.295 |

Average distance is nearly identical across equipment types (~1,135 mi), so the rate differences represent a genuine equipment premium (Reefer > Flatbed > Dry Van).

### Locations (`pickup`, `delivery`)
- **`train_test.csv`:** 64 unique pickup cities and 64 unique delivery cities.
- **`validation.csv`:** 72 unique pickup cities and 72 unique delivery cities.
- **8 unseen cities in `validation.csv`** (absent from `train_test.csv`): `Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`.
- **1,447 of 12,000 validation rows (12.06%)** have either an unseen pickup or unseen delivery city.

Charts:
- [05_categorical_equipment_analysis.png](charts/05_categorical_equipment_analysis.png)
- [06_categorical_locations_analysis.png](charts/06_categorical_locations_analysis.png)

## 5. Date & Temporal Analysis

- **Strict chronological split:** `train_test.csv` covers **Jan–Oct 2025** (304 days, ~4,337–5,036 loads/month), while `validation.csv` covers **Nov–Dec 2025** (61 days: Nov = 5,836, Dec = 6,164 loads).
- A **random train/test split would be unrealistic**, leaking same-day and future market/rate conditions into training and masking generalization across months.
- **Seasonality in `train_test.csv`:** Average rate per mile rises from \$2.100/mi in Jan to a peak of **\$2.333/mi in Jun**, then eases to \$2.189/mi in Aug and \$2.230–\$2.240/mi in Sep–Oct.
- **`market_index` shift:** Train mean is **1.0834** (peaking at 1.3015 in May and 1.2803 in Jun), whereas validation mean is **0.9269** (Nov: 0.9187, Dec: 0.9347).

Charts:
- [07_temporal_volume_train_vs_val.png](charts/07_temporal_volume_train_vs_val.png)
- [08_temporal_rate_trends.png](charts/08_temporal_rate_trends.png)

## 6. Data Quality Issues & Potential Target Leakage

### Critical Leakage Trap: `quote_signal`
Plotting `quote_signal` against `posted_rate / distance` reveals a sharp **X-shape** caused by sign flips by month:

| Month | `corr(quote_signal, rpm)` | Mean `quote_signal` | Mean `rpm` | Std `quote_signal` |
|---|---:|---:|---:|---:|
| 2025-01 | +0.4467 | 2.068 | 2.100 | 0.250 |
| 2025-02 | +0.4790 | 2.097 | 2.123 | 0.252 |
| 2025-03 | +0.4858 | 2.180 | 2.206 | 0.273 |
| 2025-04 | **-0.4717** | 1.963 | 2.210 | 0.260 |
| 2025-05 | **-0.4592** | 1.913 | 2.260 | 0.266 |
| 2025-06 | +0.4766 | 2.296 | 2.332 | 0.289 |
| 2025-07 | **-0.4683** | 1.923 | 2.256 | 0.265 |
| 2025-08 | **-0.0136** | 2.052 | 2.189 | 0.223 |
| 2025-09 | +0.4814 | 2.200 | 2.230 | 0.280 |
| 2025-10 | **-0.4340** | 1.943 | 2.240 | 0.269 |

In `validation.csv`, `quote_signal` has mean `2.051` and std `0.220` — matching the **noise-only month (August 2025, std `0.223`)** rather than the correlated months (`0.250–0.289`). Furthermore, `quote_signal` is absent from `december_chart_inputs.csv`. Treating it as a safe predictive feature would be a major error.

### Other Data Quality Findings
- **Missing values:**
  - `weight`: 300 missing in train (0.63%), 165 missing in validation (1.38%)
  - `market_index`: 374 missing in train (0.78%), 249 missing in validation (2.08%)
- **Negative `weight` values (sign flips):**
  - 292 negative rows in `train_test.csv` (`-47,500` to `-5,000` lb; exact mirror of valid range `5,000` to `47,500` lb)
  - 145 negative rows in `validation.csv` (`-47,500` to `-8,229` lb)
- **Coordinate quirks:**
  - Each city has exactly one `(lat, lon)` coordinate pair (0 inconsistencies).
  - `Boston` and `Providence` share the clipped longitude `-69.5`.
  - `New Orleans` ↔ `Shreveport` show a haversine distance of 7.27 miles vs clipped `distance = 70.0` miles (ratio `9.635×`). Overall `distance / haversine` median is `1.182` (`r = 0.9995`).
- **Duplicate records:** 0 exact duplicates, 0 duplicate `load_id`s, and 0 duplicate feature rows (even excluding `load_id`) in both train and validation.
- **Same-city trips:** 0 rows where `pickup == delivery` in either dataset.

Chart: [09_leakage_signal_check.png](charts/09_leakage_signal_check.png)

## 7. December Chart Inputs (`december_chart_inputs.csv`)

- **Rows:** 31 (one row per day from `2025-12-01` to `2025-12-31`).
- **Fixed characteristics:** `Lexington` → `Fort Wayne`, `distance = 360` miles, `equipment = Dry Van`, `weight = 32,000` lb.
- **Training support:**
  - Both cities, `Dry Van`, `distance = 360`, and `weight = 32,000` are well inside the training distribution.
  - Exact historical lane (`Lexington` → `Fort Wayne`): **32 rows total**, **21 Dry Van rows** (mean distance `363.75` mi, mean `posted_rate` `\$823.31`).
  - Dates (`2025-12-01` to `2025-12-31`) are **outside** the training date range (`2025-01-01` to `2025-10-31`), so the model must extrapolate temporally.
- **Schema difference:** Does **not** contain `market_index`, `quote_signal`, or coordinates (though coordinates can be looked up from the training/validation city dictionary).

Chart: [10_december_lane_context.png](charts/10_december_lane_context.png)
