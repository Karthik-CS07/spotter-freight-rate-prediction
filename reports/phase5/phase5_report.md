# Phase 5 Report — Advanced Model Training, Gap Closure & Comparison

## 1. Executive Summary

Using the **exact same 4 expanding-window chronological folds** from Phase 4 (June, July, August, September 2025; October 2025 untouched; `quote_signal` excluded; fresh `PreprocessingPipeline` fitted inside every fold):

- **Phase 4 Benchmark (`extra_trees`, `exp_a_default`):** Mean MAE **\$160.55 ± \$29.75** | RMSE **\$657.49** | R² **0.8146**
- **Winning Phase 5 Model (`gbr_huber_rpm`, `exp_a_default`):** Mean MAE **\$116.13 ± \$23.18** | RMSE **\$642.36** | R² **0.8232** (**-\$44.42 MAE, -27.7%!**)
- **Runner-up (`hgb_l1_rpm`, `exp_a_default`):** Mean MAE **\$119.07 ± \$27.05** | RMSE **\$642.74** | R² **0.8230**

---

## 2. Original Phase 5 Experiments (`phase5_original` in `advanced_model_results.csv`)

Full per-fold results: [phase5_results.csv](phase5_results.csv) and [advanced_model_results.csv](advanced_model_results.csv). Summary: [phase5_summary.csv](phase5_summary.csv).

| Model | Target | Mean MAE ± Std | Mean RMSE | Mean R² | Mean Bias | MAE (<\$2k) | MAE (\$2k–\$6.5k) | MAE (>\$6.5k) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`gbr_huber_rpm`** | `rate_per_mile` | **\$116.13 ± \$23.18** | **\$642.36** | **0.8232** | -\$46.38 | **\$53.13** | **\$104.02** | \$6,063.23 |
| `hgb_l1_rpm` | `rate_per_mile` | \$119.07 ± \$27.05 | \$642.74 | 0.8230 | -\$42.75 | \$54.82 | \$108.16 | \$6,062.79 |
| `hgb_l1_raw` | `raw` | \$120.39 ± \$23.08 | \$643.12 | 0.8228 | -\$49.30 | \$56.79 | \$108.37 | \$6,098.91 |
| `hgb_l1_log1p` | `log1p` | \$121.81 ± \$23.11 | \$643.67 | 0.8225 | -\$49.76 | \$57.53 | \$110.45 | \$6,099.36 |
| `hgb_l2_log1p` | `log1p` | \$137.33 ± \$23.92 | \$648.70 | 0.8197 | -\$49.63 | \$63.65 | \$134.45 | \$6,133.21 |
| `huber_raw` | `raw` | \$140.46 ± \$30.07 | \$647.98 | 0.8202 | -\$50.66 | \$82.08 | \$123.35 | \$6,110.74 |
| `hgb_l2_rpm` | `rate_per_mile` | \$151.05 ± \$44.32 | \$650.06 | 0.8189 | +\$12.01 | \$69.72 | \$157.41 | \$6,028.45 |
| `huber_rpm` | `rate_per_mile` | \$155.09 ± \$72.74 | \$650.98 | 0.8184 | -\$2.82 | \$73.38 | \$161.49 | \$6,038.30 |
| `ridge_rpm` | `rate_per_mile` | \$160.48 ± \$75.66 | \$653.15 | 0.8171 | -\$1.17 | \$76.00 | \$169.47 | \$6,035.79 |
| `hgb_l2_raw` | `raw` | \$162.71 ± \$27.72 | \$660.03 | 0.8132 | -\$7.31 | \$70.69 | \$178.16 | \$6,090.85 |
| `extra_trees_tuned_rpm` | `rate_per_mile` | \$166.57 ± \$46.23 | \$659.38 | 0.8136 | +\$28.11 | \$75.88 | \$182.06 | \$5,994.41 |
| `ridge_raw` | `raw` | \$168.45 ± \$73.06 | \$652.41 | 0.8176 | -\$4.09 | \$118.00 | \$145.07 | \$6,053.20 |

---

## 3. Gap-Closure Feature Ablations (`gap_closure_ablation`)

Executed on `gbr_huber_rpm` and `hgb_l1_rpm` across the exact same 4 chronological folds (`quote_signal` excluded throughout):

| Model | Experiment | Features | Fold 1 (Jun) | Fold 2 (Jul) | Fold 3 (Aug) | Fold 4 (Sep) | Mean MAE ± Std | Mean RMSE | Mean R² |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gbr_huber_rpm`** | **`exp_a_default`** | 51 | \$133.42 | **\$131.78** | **\$83.46** | \$115.88 | **\$116.13 ± \$23.18** | \$642.36 | 0.8232 |
| `gbr_huber_rpm` | `exp_c_signed_weights` | 51 | \$134.32 | \$132.50 | \$83.99 | \$115.59 | \$116.60 ± \$23.32 | \$642.59 | 0.8231 |
| `gbr_huber_rpm` | `exp_b_no_market_index` | 48 | **\$132.39** | \$150.05 | \$88.37 | **\$104.40** | \$118.80 ± \$27.65 | **\$641.99** | **0.8234** |
| `hgb_l1_rpm` | `exp_c_signed_weights` | 51 | \$133.84 | **\$141.17** | **\$82.94** | \$114.63 | \$118.15 ± \$26.00 | \$642.55 | 0.8231 |
| `hgb_l1_rpm` | `exp_a_default` | 51 | \$132.73 | \$145.36 | \$82.99 | \$115.23 | \$119.07 ± \$27.05 | \$642.74 | 0.8230 |
| `hgb_l1_rpm` | `exp_b_no_market_index` | 48 | **\$130.93** | \$159.79 | \$87.03 | **\$104.53** | \$120.57 ± \$31.77 | **\$642.22** | **0.8233** |

**Key takeaway:** `exp_a_default` wins overall for `gbr_huber_rpm` (**\$116.13**). Notably, `exp_b_no_market_index` performed **very strongly in Fold 4 (September: \$104.40)** and achieved slightly lower mean RMSE (**\$641.99**) — making it an ideal **clean, zero-imputation model for `december_chart_inputs.csv`** (which omits `market_index`!) in the final phase.

---

## 4. Gap-Closure Equal-Weight Ensembles (`gap_closure_ensemble`)

Fixed 50/50 averaging (zero outer-fold weight optimization):

| Model / Blend | Fold 1 (Jun) | Fold 2 (Jul) | Fold 3 (Aug) | Fold 4 (Sep) | Mean MAE ± Std | Mean RMSE | Mean R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`gbr_huber_rpm`** | \$133.42 | **\$131.78** | \$83.46 | \$115.88 | **\$116.13 ± \$23.18** | **\$642.36** | **0.8232** |
| `blend_50_gbr_hgb` | **\$132.87** | \$138.30 | **\$82.47** | \$115.27 | \$117.23 ± \$25.17 | \$642.46 | 0.8232 |
| `hgb_l1_rpm` | \$132.73 | \$145.36 | \$82.99 | \$115.23 | \$119.07 ± \$27.05 | \$642.74 | 0.8230 |
| `blend_50_gbr_et` | \$133.96 | \$164.08 | \$113.85 | **\$113.48** | \$131.34 ± \$23.83 | \$645.54 | 0.8214 |
| `extra_trees_baseline` | \$151.38 | \$201.11 | \$159.58 | \$130.13 | \$160.55 ± \$29.75 | \$657.49 | 0.8146 |

**Conclusion:** Equal-weight blends did **not** beat single `gbr_huber_rpm` on mean MAE. `blend_50_gbr_hgb` is very close (+\$1.09 MAE) and edged both individual models in Fold 3 (`\$82.47`), while `blend_50_gbr_et` was dragged down by the weaker L2 Extra Trees model (+\$15.21 MAE).

---

## 5. Prediction Transformation Review (`src/models/advanced_models.py`)

Tightened during gap closure:
- `transform_target()` / `inverse_transform_target()` now **strictly validate** finite targets, non-negative `log1p` targets, finite and strictly positive (`> 0`) distances, and float overflow (`> 20.0`) — raising `ValueError` instead of silently clipping or replacing invalid inputs.
- Removed arbitrary `np.clip(pred, -10, 12)` and hidden flooring inside `inverse_transform_target()`.
- Added explicit `ensure_positive_finite(predictions, min_rate=0.01)` strictly for final prediction safety (matching `score.py`'s positive finite requirement; never applied to training targets).

---

## 6. Automated Test Results

- `tests/preprocessing/`: **11 / 11 passed** (`1.699s`)
- `tests/validation/`: **7 / 7 passed** (`3.804s`)
- `tests/models/`: **6 / 6 passed** (`9.325s`)
- **Total: 24 / 24 passed, 0 failed.**

## 7. Artifacts

- [advanced_model_results.csv](advanced_model_results.csv) (clearly tags `phase5_original`, `gap_closure_ablation`, `gap_closure_ensemble_base`, `gap_closure_ensemble`)
- [gap_closure_ablation_summary.csv](gap_closure_ablation_summary.csv)
- [gap_closure_ensemble_results.csv](gap_closure_ensemble_results.csv)
- [experiment_config.json](experiment_config.json)
- [phase5_completion_audit.md](phase5_completion_audit.md)
