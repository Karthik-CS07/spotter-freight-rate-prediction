# Technical Report — Spotter Freight Rate Prediction

**Author:** Machine Learning Engineer Candidate
**Project:** `spotter-freight-rate-assessment`
**Environment:** Python 3.11.9 | `pandas 2.3.3` | `numpy 2.4.6` | `scikit-learn 1.9.1` | `matplotlib 3.11.2`

---

## 1. Executive Summary

This report presents a complete, leakage-free machine learning solution for predicting freight shipment rates (`posted_rate`). Using a 4-fold expanding-window chronological validation strategy (June–September 2025) and an untouched internal holdout (October 2025), our final model—**Huber Gradient Boosting on rate per mile (`gbr_huber_rpm`)** with a 51-feature training-fitted pipeline—reduced mean cross-validation MAE by **27.7%** relative to the best Phase 4 tree baseline (`extra_trees`):

- **Phase 4 Baseline (`extra_trees`, `exp_a_default`):** Mean CV MAE **\$160.55 ± \$29.75** | Oct Holdout MAE **\$128.53**
- **Selected Model (`gbr_huber_rpm`, `exp_a_default`):** Mean CV MAE **\$116.13 ± \$23.18** | Mean CV RMSE **\$642.36** | Mean CV R² **0.8232** | Oct Holdout MAE **\$106.95** (**\$30.31** median abs error, **98.35%** within 10%)

Both final deliverables—`validation_predictions.csv` (12,000 rows) and `outputs/december_predictions.csv` (31 rows, generated with a schema-compatible 48-feature `exp_b_no_market_index` companion model)—were validated by the unmodified `score.py` script (exit code `0`), producing `scorer_results/candidate_december.png`. All **32 / 32 automated tests** pass.

---

## 2. Problem Formulation

Given historical shipment records with origin/destination locations and coordinates, distance, equipment type, load weight, shipment date, and market index, predict the total posted freight rate (`posted_rate`, USD) for future shipments. Primary evaluation focuses on **Mean Absolute Error (MAE)** in dollars alongside **RMSE** and **R²** to diagnose both typical accuracy and extreme-tail sensitivity.

---

## 3. Dataset Description

| File | Rows | Columns | Date Coverage | Target Available? |
|---|---:|---:|---|---|
| `data/train_test.csv` | 48,000 | 14 | 2025-01-01 to 2025-10-31 (304 days) | Yes (`posted_rate`) |
| `data/validation.csv` | 12,000 | 13 | 2025-11-01 to 2025-12-31 (61 days) | No (withheld by Spotter) |
| `data/validation_predictions_template.csv` | 12,000 | 2 | N/A | Template (`NaN`) |
| `data/december_chart_inputs.csv` | 31 | 7 | 2025-12-01 to 2025-12-31 (31 days) | Template (`NaN`) |

- Zero exact duplicates, zero duplicate `load_id`s, and zero duplicate feature rows in either `train_test.csv` or `validation.csv`.
- `validation_predictions_template.csv` matches `validation.csv` on both exact ID set and row order (`TE-000001`–`TE-012000`).

---

## 4. Exploratory Data Analysis Findings

- **Target (`posted_rate`):** Mean **\$2,373.98**, median **\$2,030.76**, std **\$1,486.49**, min **\$57.22**, max **\$25,533.00**, skewness **1.9024**. Median rate per mile is **\$2.145/mi**; 98% of loads fall between \$1.674/mi and \$3.177/mi.
- **Primary driver:** `distance` correlates at `r = +0.9085` with `posted_rate`.
- **Equipment premiums:** Mean distance is ~1,135 mi across all equipment types; average rate per mile is `Dry Van` **\$2.115/mi** (`27,202` loads) < `Flatbed` **\$2.295/mi** (`8,753`) < `Reefer` **\$2.383/mi** (`12,045`).
- **Seasonality & shift:** Mean rate per mile rises from \$2.100/mi (Jan) to \$2.333/mi (Jun), moderating to \$2.189–\$2.240/mi (Aug–Oct). Mean `market_index` shifts from **1.0834** (train) to **0.9269** (validation).
- **December lane support:** Fixed `Lexington → Fort Wayne` Dry Van (`360 mi`, `32,000 lb`) has **21 exact historical Dry Van rows** (mean distance `363.75 mi`, mean rate **\$823.31**).

---

## 5. Data Quality Issues & Engineering Decisions

| Issue | Evidence | Decision |
|---|---|---|
| Missing `weight` | 300 train (0.63%), 165 val (1.38%) | Train-only median imputation (`31,496.0` lb on full train) + `weight_was_missing` flag |
| Missing `market_index` | 374 train (0.78%), 249 val (2.08%), absent in Dec | Train-only median imputation (`1.0558`) + `market_index_was_missing` flag; companion 48-feature model for December |
| Negative `weight` values | 292 train, 145 val (`-47,500` to `-5,000` lb) | Verified mirror of positive distribution; `abs(weight)` raises `corr(weight, rpm)` from `+0.0745` to `+0.0928`; `weight_was_negative` flag preserved |
| Unseen validation cities | 8 cities (`1,447 / 12,000` rows, 12.06%) | Coordinate-based representation + train-only frequency (`0.0` if unseen) + unseen indicators |
| Unstable `quote_signal` | Monthly `corr(qs, rpm)` flips `+0.48` / `-0.47` / `-0.01` (Aug); val `std = 0.220` matches Aug noise (`0.223`) | **Excluded** by default (`include_quote_signal=False`); verified via Phase 4 ablation |
| Coordinate quirks | `Boston`/`Providence` share lon `-69.5`; `New Orleans↔Shreveport` haversine 7.27 mi vs `distance=70.0` mi | Retained original `distance`; guarded `distance_to_haversine_ratio` against near-zero denominators |

---

## 6. Feature Engineering

The default leakage-safe matrix (`exp_a_default`, **51 numeric features**) contains:
- **Core freight & flags (11):** `distance`, `log_distance`, `sqrt_distance`, `weight`, `log_weight`, `weight_was_missing`, `weight_was_negative`, `weight_per_mile`, `market_index`, `market_index_was_missing`, `market_index_x_log_distance`.
- **Geographic & city generalization (20):** pickup/delivery coordinates, coordinate deltas (`delta_*`, `abs_delta_*`), midpoint, `haversine_miles`, `distance_minus_haversine`, clipped `distance_to_haversine_ratio`, `bearing_sin`, `bearing_cos`, `coords_from_lookup`, `pickup_is_unseen`, `delivery_is_unseen`, `pickup_train_freq`, `delivery_train_freq`.
- **Temporal (13):** `year`, `month`, `day`, `day_of_week`, `day_of_year`, `week_of_year`, `is_weekend`, cyclical `sin`/`cos` for month, day-of-week, and day-of-year.
- **Equipment & interactions (7):** `equip_Dry_Van`, `equip_Flatbed`, `equip_Reefer`, plus `Flatbed`/`Reefer` × `distance` and `log_weight`.

Full dictionary: [`reports/preprocessing/feature_dictionary.md`](../preprocessing/feature_dictionary.md).

---

## 7. Validation Methodology

- **Expanding-window chronological CV** (no random shuffling; `max(train_dates) < min(val_dates)`):
  - Fold 1 (`fold_1_jun`): Jan–May (`24,023`) → Jun (`4,783`)
  - Fold 2 (`fold_2_jul`): Jan–Jun (`28,806`) → Jul (`4,912`)
  - Fold 3 (`fold_3_aug`): Jan–Jul (`33,718`) → Aug (`4,759`)
  - Fold 4 (`fold_4_sep`): Jan–Aug (`38,477`) → Sep (`4,670`)
- **Untouched internal holdout:** Oct 2025 (`4,853` rows) excluded from all CV folds, ablations, and tuning.
- **Strict per-fold preprocessing:** A fresh `PreprocessingPipeline` is instantiated and fitted strictly inside each training fold. `posted_rate` and `load_id` are explicitly asserted absent from feature matrices.

---

## 8. Baseline Model Comparison (Phase 4)

| Experiment | Model | Features | Mean CV MAE ± Std | Mean CV RMSE | Mean CV R² |
|---|---|---:|---:|---:|---:|
| `exp_a_default` | `extra_trees` | 51 | **\$160.55 ± \$29.75** | \$657.49 | 0.8146 |
| `exp_a_default` | `ridge` | 51 | \$168.45 ± \$73.06 | **\$652.41** | **0.8176** |
| `exp_a_default` | `random_forest` | 51 | \$176.81 ± \$27.85 | \$665.27 | 0.8101 |
| `exp_a_default` | `dummy_median` | 51 | \$1,152.01 ± \$37.12 | \$1,578.16 | -0.0671 |
| `exp_b_no_market_index` | `extra_trees` | 48 | \$167.76 ± \$36.13 | \$660.05 | 0.8131 |
| `exp_c_signed_weights` | `extra_trees` | 51 | \$160.87 ± \$27.37 | \$658.62 | 0.8139 |
| `exp_d_with_quote_signal` | `extra_trees` | 53 | \$158.27 ± \$27.39 | \$657.38 | 0.8147 |

**Ablation takeaway:** `quote_signal` degraded `ridge` in Fold 2 (`+\$14.22`), `random_forest` in Fold 3 (`+\$14.91`), and `extra_trees` in Fold 3 (`+\$9.67`), confirming instability. It was kept excluded.

---

## 9. Advanced Model Experiments & Gap Closure (Phase 5)

| Model | Target | Mean CV MAE ± Std | Mean CV RMSE | Mean CV R² | MAE (<\$2k) | MAE (\$2k–\$6.5k) | MAE (>\$6.5k) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`gbr_huber_rpm`** | `rate_per_mile` | **\$116.13 ± \$23.18** | **\$642.36** | **0.8232** | **\$53.13** | **\$104.02** | \$6,063.23 |
| `hgb_l1_rpm` | `rate_per_mile` | \$119.07 ± \$27.05 | \$642.74 | 0.8230 | \$54.82 | \$108.16 | \$6,062.79 |
| `hgb_l1_raw` | `raw` | \$120.39 ± \$23.08 | \$643.12 | 0.8228 | \$56.79 | \$108.37 | \$6,098.91 |
| `hgb_l1_log1p` | `log1p` | \$121.81 ± \$23.11 | \$643.67 | 0.8225 | \$57.53 | \$110.45 | \$6,099.36 |
| `hgb_l2_log1p` | `log1p` | \$137.33 ± \$23.92 | \$648.70 | 0.8197 | \$63.65 | \$134.45 | \$6,133.21 |
| `huber_raw` | `raw` | \$140.46 ± \$30.07 | \$647.98 | 0.8202 | \$82.08 | \$123.35 | \$6,110.74 |
| `hgb_l2_rpm` | `rate_per_mile` | \$151.05 ± \$44.32 | \$650.06 | 0.8189 | \$69.72 | \$157.41 | \$6,028.45 |
| `huber_rpm` | `rate_per_mile` | \$155.09 ± \$72.74 | \$650.98 | 0.8184 | \$73.38 | \$161.49 | \$6,038.30 |
| `ridge_rpm` | `rate_per_mile` | \$160.48 ± \$75.66 | \$653.15 | 0.8171 | \$76.00 | \$169.47 | \$6,035.79 |
| `hgb_l2_raw` | `raw` | \$162.71 ± \$27.72 | \$660.03 | 0.8132 | \$70.69 | \$178.16 | \$6,090.85 |
| `extra_trees_tuned_rpm` | `rate_per_mile` | \$166.57 ± \$46.23 | \$659.38 | 0.8136 | \$75.88 | \$182.06 | \$5,994.41 |

**Key insight:** Replacing MSE (`squared_error`) with robust losses (`huber`, `absolute_error`) cut `HistGradientBoosting` raw MAE by **\$42.32** (`\$162.71 → \$120.39`) and simultaneously reduced RMSE by **\$16.91**.

**Gap-closure ablations & blends (`exp_a_default`):**
- `gbr_huber_rpm`: `exp_a_default` (**\$116.13**) beat `exp_c_signed_weights` (\$116.60) and `exp_b_no_market_index` (\$118.80).
- Equal-weight blends: `blend_50_gbr_hgb` (**\$117.23**) and `blend_50_gbr_et` (**\$131.34**) did **not** beat single `gbr_huber_rpm` on 4-fold CV.

---

## 10. October 2025 Holdout Evaluation (Phase 6)

Trained strictly on Jan–Sep 2025 (**43,147 rows**), evaluated once on untouched Oct 2025 (**4,853 rows**):

| Model | Oct MAE | Oct RMSE | Oct R² | Mean Error | Median Abs Err | P90 | Within 10% | Fit+Pred (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `blend_50_gbr_hgb` | **\$106.59** | \$646.45 | 0.8211 | -\$20.94 | **\$30.09** | \$114.77 | **98.35%** (`4,773`) | 152.9s |
| **`gbr_huber_rpm`** | \$106.95 | \$647.50 | 0.8206 | -\$29.27 | \$30.31 | **\$114.31** | **98.35%** (`4,773`) | 146.1s |
| `hgb_l1_rpm` | \$109.37 | **\$645.91** | **0.8214** | **-\$12.61** | \$31.80 | \$125.12 | 98.31% (`4,771`) | **6.8s** |
| `extra_trees_default` | \$128.53 | \$653.96 | 0.8170 | -\$31.53 | \$43.84 | \$169.30 | 95.51% (`4,635`) | 30.6s |

**Bimodal error distribution audit:** For `gbr_huber_rpm`, `4,773 / 4,853` loads (**98.35%**) fall within 10% relative error, `0` loads fall between 10% and 56% error, and the remaining `80` outlier loads all exceed `56.18%` relative error.

**High-rate segment (`>$6,500`):** 27 rows (`0.556%` of October) account for **\$6,826.13 MAE** (`88.89%` underpredicted), inflating overall MAE from **\$69.00** (core 99.44%) to **\$106.59**.

---

## 11. Final Model Selection Rationale

**Selected primary model:** `gbr_huber_rpm` (`GradientBoostingRegressor(loss="huber", alpha=0.9, n_estimators=200, learning_rate=0.05, max_depth=5, min_samples_leaf=15, subsample=0.8, random_state=42)`) on `posted_rate / distance`, using `exp_a_default` (51 features).

- Best 4-fold chronological CV MAE (**\$116.13 ± \$23.18**), lowest std, best CV RMSE (`\$642.36`), and best CV R² (`0.8232`).
- Strong, consistent untouched October holdout performance (**\$106.95 MAE**, **\$30.31 median abs error**, **98.35% within 10%**).
- Single, simpler model preferred over `blend_50_gbr_hgb`, whose `\$0.36` October MAE advantage reversed the CV ranking.

---

## 12. Final Prediction Generation (Phase 7)

| Output File | Model & Features | Train Rows | Output Rows | Min | Median | Mean | Max | Safety Floor Affected |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `validation_predictions.csv` | `gbr_huber_rpm` + `exp_a_default` (51) | 48,000 | 12,000 | \$190.99 | **\$2,038.25** | **\$2,359.14** | \$6,751.78 | **0** |
| `outputs/december_predictions.csv` | `gbr_huber_rpm` + `exp_b_no_market_index` (48) | 48,000 | 31 | \$815.14 | **\$823.58** | **\$823.21** | \$830.96 | **0** |

The companion December model drops only the 3 `market_index`-derived columns for schema compatibility and is not claimed to outperform the primary model.

---

## 13. Scoring Verification (Phase 8)

Command executed:
```powershell
.\.venv\Scripts\python.exe score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv --output-dir scorer_results
```
- **Exit code:** `0` (`Validated 12,000 final predictions.`, `Validated 31 fixed December predictions.`)
- **Chart generated:** `scorer_results/candidate_december.png` (`105,092` bytes)
- **Visual assessment:** All 31 daily points cleanly plotted with a realistic weekly pattern (mid-week peaks ~\$829–\$831, weekend troughs ~\$815–\$817; mean **\$823.21** vs historical exact-lane mean **\$823.31**).

---

## 14. Limitations & Risks

1. **Extreme high-rate spikes (`>$6,500`):** Unpredictable with supplied features; severely underpredicted (`88.89%` on October's 27 spikes).
2. **Withheld validation targets:** True Nov–Dec 2025 accuracy cannot be computed locally; Spotter evaluates predictions post-submission.
3. **December schema difference:** Companion 48-feature model forecasts December without `market_index`; predictions are forecasts, not verified actual rates.
4. **Unseen cities in validation:** Although 12.06% of `validation.csv` touches 8 unseen cities, October contained 0 unseen cities; coordinate-based features mitigate this risk.

---

## 15. Reproducibility Instructions

See [`README.md`](../../README.md) for full Windows PowerShell commands covering `.venv` setup, dependency installation, EDA, running all **32 unit tests**, regenerating predictions, and running `score.py`.

---

## 16. Conclusion

The pipeline delivers a reproducible, rigorously validated freight-rate model (**27.7% MAE reduction** over the baseline on chronological CV, **\$106.95 MAE** on the untouched October holdout), verified by **32 / 32 passing tests**, SHA-256 integrity checks across all original files, and clean acceptance by the unmodified Spotter scoring script.
