# Spotter Freight Rate Prediction

Machine Learning Engineer hiring assessment for Spotter. This repository implements an end-to-end, leakage-free pipeline for predicting freight load rates (`posted_rate`) from historical shipment characteristics, evaluated with expanding-window chronological cross-validation and an untouched October 2025 holdout.

## Project Overview

This project predicts posted freight rates using route geography, shipment distance, equipment type, load weight, shipment date, and market index signals. Every preprocessing transformation, imputation statistic, coordinate lookup, and encoder is fitted strictly on training data to prevent leakage and generalize cleanly to unseen cities and future months.

## Problem Statement

Accurate freight-rate estimation requires modeling pricing drivers across heterogeneous lanes (short-haul vs. cross-country), equipment types (`Dry Van`, `Flatbed`, `Reefer`), shipment weights, seasonal/weekly demand patterns, and shifting market conditions—while remaining robust to data quality anomalies and rare extreme-rate spikes.

## Dataset Overview

| Dataset | Rows | Columns | Date Range | Target (`posted_rate`) | Role |
|---|---:|---:|---|---|---|
| `data/train_test.csv` | 48,000 | 14 | 2025-01-01 to 2025-10-31 | Present | Labelled development data (CV + internal Oct holdout) |
| `data/validation.csv` | 12,000 | 13 | 2025-11-01 to 2025-12-31 | **Withheld** | Assessment validation inference set |
| `data/validation_predictions_template.csv` | 12,000 | 2 | N/A | Empty template | Exact `load_id` ordering template |
| `data/december_chart_inputs.csv` | 31 | 7 | 2025-12-01 to 2025-12-31 | Empty template | Fixed `Lexington → Fort Wayne` sensitivity curve |

*Actual assessment validation target values are withheld by Spotter and are not available locally.*

## Exploratory Data Analysis Highlights

Full report: [`reports/eda/eda_report.md`](reports/eda/eda_report.md) | Summary: [`reports/eda/findings.md`](reports/eda/findings.md).

- **Right-skewed target (`posted_rate`):** Mean **\$2,373.98**, median **\$2,030.76**, std **\$1,486.49**, range **\$57.22 – \$25,533.00** (skewness `1.9024`). Rate per mile has median **\$2.145/mi** with 98% of loads in **\$1.67–\$3.18/mi**, plus extreme tails (329 rows `<$1/mi`, 340 rows `>$4/mi`).
- **Strong distance relationship:** `distance` is the dominant linear predictor of total rate (`r = +0.9085`).
- **Equipment premiums:** Mean distance is nearly identical (~1,135 mi) across equipment types, while average rate per mile is `Dry Van` (**\$2.115/mi**) < `Flatbed` (**\$2.295/mi**) < `Reefer` (**\$2.383/mi**).
- **Missing values:** `weight` missing in 300 train rows (0.63%) / 165 validation rows (1.38%); `market_index` missing in 374 train rows (0.78%) / 249 validation rows (2.08%).
- **Negative weights (sign-flip anomaly):** 292 negative rows in train (`-47,500` to `-5,000` lb) and 145 in validation (`-47,500` to `-8,229` lb), mirroring the positive weight distribution (`5,000` to `47,500` lb).
- **Unseen cities in validation:** 8 cities (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) appear in `validation.csv` but not in `train_test.csv`, affecting **1,447 / 12,000 rows (12.06%)**.
- **Unreliable `quote_signal` (leakage trap):** Monthly correlation with rate per mile flips sign between **+0.45 to +0.49** (Jan–Mar, Jun, Sep), **-0.43 to -0.47** (Apr–May, Jul, Oct), and **-0.01** (Aug noise). Its spread in `validation.csv` (`std = 0.220`) matches the noise-only month August (`std = 0.223`).
- **December schema gap:** `december_chart_inputs.csv` contains only 7 columns and omits `load_id`, coordinates, `market_index`, and `quote_signal`.

## Data Preprocessing & Feature Engineering

Implemented as a modular, training-fitted pipeline under `src/preprocessing/` (`reports/preprocessing/preprocessing_report.md`, `feature_dictionary.md`):

- **Missing-value imputation:** Median imputation fitted strictly on training data (`weight` median `31,496.0` lb, `market_index` median `1.0558` on full train) with explicit binary missingness indicators (`weight_was_missing`, `market_index_was_missing`).
- **Negative weights:** Restored via `abs(weight)` (verified mathematically to match positive-weight distribution and improve correlation with rate per mile from `+0.0745` to `+0.0928`), while preserving `weight_was_negative`.
- **Equipment encoding:** Deterministic one-hot encoding (`equip_Dry_Van`, `equip_Flatbed`, `equip_Reefer`) plus distance and log-weight interactions. Unseen equipment types safely encode as all zeros.
- **Route & geographic features:** Coordinates (`pickup_lat/lon`, `delivery_lat/lon`) generalize to unseen cities; supplemented with coordinate deltas, midpoint, haversine distance, circuity difference/ratio, circular bearing (`bearing_sin/cos`), training-only city frequencies, unseen-city flags, and a training-only 64-city coordinate lookup for December.
- **Distance & weight transforms:** Preserves original `distance` unchanged and adds `log_distance`, `sqrt_distance`, `log_weight`, and `weight_per_mile`.
- **Date features:** Row-wise calendar and cyclical encodings (`year`, `month`, `day`, `day_of_week`, `day_of_year`, `week_of_year`, `is_weekend`, `sin/cos` pairs).
- **Market index:** Included in the primary 51-feature configuration (`exp_a_default`) with `market_index_x_log_distance`.
- **`quote_signal` excluded:** Excluded by default (`include_quote_signal=False`) after EDA and Phase 4 ablations confirmed cross-fold instability.
- **Strict leakage prevention:** Fresh `PreprocessingPipeline` fitted inside every CV fold; `posted_rate` and `load_id` are asserted absent from all feature matrices.

## Validation Strategy

Implemented in `src/validation/time_splits.py` (`reports/phase4/validation_strategy.md`):

Because the task predicts future shipments (Nov–Dec 2025) from past shipments (Jan–Oct 2025), random splits would leak future market regimes. We use **4 expanding-window chronological folds** with strict temporal separation (`max(train_dates) < min(val_dates)`):

1. **Fold 1 (`fold_1_jun`):** Train Jan–May 2025 (`24,023` rows) → Validate June 2025 (`4,783` rows)
2. **Fold 2 (`fold_2_jul`):** Train Jan–Jun 2025 (`28,806` rows) → Validate July 2025 (`4,912` rows)
3. **Fold 3 (`fold_3_aug`):** Train Jan–Jul 2025 (`33,718` rows) → Validate August 2025 (`4,759` rows)
4. **Fold 4 (`fold_4_sep`):** Train Jan–Aug 2025 (`38,477` rows) → Validate September 2025 (`4,670` rows)

**October 2025** (`2025-10-01` to `2025-10-31`, `4,853` rows) was held out completely untouched from all CV folds, ablations, and model selection, serving as an independent internal holdout. The final **November–December 2025** assessment validation set (`data/validation.csv`, `12,000` rows) has no target values and was never used for tuning.

## Model Comparison

| Model | Target Strategy | Phase 5 Mean CV MAE (Jun–Sep) | Mean CV RMSE | Mean CV R² | Oct 2025 Holdout MAE |
|---|---|---:|---:|---:|---:|
| **`gbr_huber_rpm`** *(Selected)* | `posted_rate / distance` (Huber loss) | **\$116.13 ± \$23.18** | **\$642.36** | **0.8232** | **\$106.95** |
| `blend_50_gbr_hgb` | Equal-weight 50/50 blend | \$117.23 ± \$25.17 | \$642.46 | 0.8232 | \$106.59 |
| `hgb_l1_rpm` | `posted_rate / distance` (L1 / MAE loss) | \$119.07 ± \$27.05 | \$642.74 | 0.8230 | \$109.37 |
| `extra_trees_default` | Raw `posted_rate` (Phase 4 baseline) | \$160.55 ± \$29.75 | \$657.49 | 0.8146 | \$128.53 |
| `ridge_raw` | Raw `posted_rate` (Phase 4 linear) | \$168.45 ± \$73.06 | \$652.41 | 0.8176 | — |
| `dummy_median` | Constant median baseline | \$1,152.01 ± \$37.12 | \$1,578.16 | -0.0671 | — |

### Why `gbr_huber_rpm` Was Selected
- Achieved the **lowest 4-fold chronological CV MAE** (**\$116.13 ± \$23.18**, a **27.7% improvement** over the Phase 4 `extra_trees` baseline) and the best mean CV RMSE (`\$642.36`) and R² (`0.8232`).
- Robust Huber loss prevents the ~0.6% extreme outlier spikes from distorting predictions on normal loads, while the `rate_per_mile` target (`posted_rate / distance`) consistently improved accuracy across model families.
- Confirmed strong generalization on the untouched **October 2025 holdout**: **\$106.95 MAE**, **\$30.31 median absolute error**, and **98.35% of loads predicted within 10%** (`4,773 / 4,853`).
- Simpler single-model pipeline compared to the `blend_50_gbr_hgb` ensemble, whose `\$0.36` October MAE edge reversed the 4-fold CV ranking.
- Actual **November–December 2025 assessment validation MAE is unknown** because target values are withheld.

## Final Prediction Generation & Scorer Verification

Implemented in `src/prediction/generate_final_predictions.py` (metadata: `reports/phase7/phase7_metadata.json`):

1. **Primary model (`validation_predictions.csv`):** `gbr_huber_rpm` with `exp_a_default` (51 features) trained on all **48,000** rows of `data/train_test.csv`. Generates **12,000** predictions aligned exactly to `data/validation_predictions_template.csv` (range **\$190.99 – \$6,751.78**, median **\$2,038.25**, mean **\$2,359.14**, `0` safety-floor adjustments).
2. **Companion December model (`outputs/december_predictions.csv`):** Separate `gbr_huber_rpm` trained on all **48,000** rows using `exp_b_no_market_index` (48 features, `market_index` dropped) solely because `december_chart_inputs.csv` omits `market_index`. Generates **31** daily forecasts for `Lexington → Fort Wayne` (range **\$815.14 – \$830.96**, mean **\$823.21**, closely matching the historical lane mean of **\$823.31**).
3. **Scorer verification:** `score.py` exited with code `0`, accepted both files, and generated `scorer_results/candidate_december.png` showing a smooth, realistic weekly cycle (mid-week peaks ~\$829–\$831, weekend troughs ~\$815–\$817).

## Limitations

- **High-rate spikes (`>$6,500`):** Extreme rare spikes (~0.6% of loads) lack explanatory features and are systematically underpredicted. On the untouched October 2025 holdout (**27 rows** above \$6,500), MAE was **\$6,826.13** (`88.89%` underpredicted), compared to **\$69.00 MAE** (`\$259.53` RMSE) on the other 4,826 loads (99.44%).
- **Withheld validation targets:** True predictive accuracy on `data/validation.csv` cannot be computed locally; Spotter calculates final validation metrics after submission.
- **December forecasts:** The 31 December predictions are model forecasts, not verified actual rates. The companion 48-feature model (`exp_b_no_market_index`) exists purely for schema compatibility and is not claimed to outperform the primary 51-feature model.

## Project Structure

```text
spotter-freight-rate-assessment/
├── data/                                 # Original assessment CSV inputs (unmodified)
├── docs/
│   └── freight-rate-ml-assessment-1.png  # Original assessment instructions screenshot
├── src/
│   ├── eda/run_eda.py
│   ├── preprocessing/
│   │   ├── data_loader.py
│   │   ├── cleaning.py
│   │   ├── feature_engineering.py
│   │   └── preprocessing_pipeline.py
│   ├── validation/time_splits.py
│   ├── models/
│   │   ├── baseline_models.py
│   │   └── advanced_models.py
│   ├── experiments/
│   │   ├── run_baseline_experiments.py
│   │   ├── run_advanced_experiments.py
│   │   ├── run_phase5_gap_closure.py
│   │   └── run_october_holdout.py
│   └── prediction/generate_final_predictions.py
├── tests/
│   ├── preprocessing/test_preprocessing.py
│   ├── validation/test_time_splits_and_leakage.py
│   ├── models/test_advanced_models.py
│   ├── evaluation/test_october_holdout.py
│   └── prediction/test_final_predictions.py
├── reports/
│   ├── eda/                              # Phase 2 EDA reports, CSVs, and charts
│   ├── preprocessing/                    # Phase 3 report, feature dictionary, JSON
│   ├── phase4/                           # Baseline CV results, reports, and charts
│   ├── phase5/                           # Advanced models, ablations, ensembles, audit
│   ├── phase6/                           # October holdout evaluation & error analysis
│   ├── phase7/                           # Final training metadata
│   └── final/
│       ├── technical_report.md
│       └── submission_checklist.md
├── outputs/december_predictions.csv      # 31-row completed December predictions
├── scorer_results/candidate_december.png # Scorer-generated December rate chart
├── validation_predictions.csv            # 12,000-row final assessment predictions
├── score.py                              # Original Spotter scorer (unmodified)
├── requirements.txt                      # Core scorer dependencies
├── .gitignore
└── README.md
```

## Installation & Reproduction (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install core dependencies (plus scikit-learn for modeling & tests)
python -m pip install -r requirements.txt
python -m pip install scikit-learn

# 3. Run EDA (optional)
python src/eda/run_eda.py

# 4. Run full automated test suite (32 tests across 5 suites)
python -m unittest discover -s tests/preprocessing -v
python -m unittest discover -s tests/validation -v
python -m unittest discover -s tests/models -v
python -m unittest discover -s tests/evaluation -v
python -m unittest discover -s tests/prediction -v

# 5. Re-run final training and generate prediction CSVs
python -u -m src.prediction.generate_final_predictions

# 6. Run the original Spotter scoring script
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv --output-dir scorer_results
```

## Technologies Used

- Python `3.11.9`
- `pandas` `2.3.3`
- `numpy` `2.4.6`
- `matplotlib` `3.11.2`
- `scikit-learn` `1.9.1`

*(Note: `requirements.txt` contains the original Spotter scorer requirements unchanged; `scikit-learn` is additionally installed in `.venv` for modeling.)*

## Deliverables

- `validation_predictions.csv` — 12,000 final validation predictions (`load_id,predicted_rate`)
- `outputs/december_predictions.csv` — 31 completed December 2025 chart predictions
- `scorer_results/candidate_december.png` — December 2025 chart generated by `score.py`
- [`reports/final/technical_report.md`](reports/final/technical_report.md) — full technical report
- [`reports/final/submission_checklist.md`](reports/final/submission_checklist.md) — submission readiness checklist
- Complete reproducible source code (`src/`) and automated tests (`tests/`, 32/32 passing)
