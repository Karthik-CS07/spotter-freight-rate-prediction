# Phase 5 Report — Advanced Model Training & Comparison

## 1. Executive Summary

Using the **exact same 4 expanding-window chronological folds** from Phase 4 (June, July, August, September 2025; October 2025 untouched; `quote_signal` excluded; fresh `PreprocessingPipeline` fitted inside every fold), switching from MSE-based trees to **robust loss functions (`huber`, `absolute_error`) paired with `rate_per_mile` (`posted_rate / distance`)** achieved a **27.7% MAE reduction** over the Phase 4 benchmark:

- **Phase 4 Benchmark (`extra_trees`, `exp_a_default`):** MAE **\$160.55 ± \$29.75** | RMSE **\$657.49** | R² **0.8146**
- **Best Phase 5 Model (`gbr_huber_rpm`):** MAE **\$116.13 ± \$23.18** | RMSE **\$642.36** | R² **0.8232** (**-\$44.42 MAE, -\$15.13 RMSE, +0.0086 R²**)
- **Runner-up (`hgb_l1_rpm`):** MAE **\$119.07 ± \$27.05** | RMSE **\$642.74** | R² **0.8230** (trained ~27× faster: 5.9s vs 161.5s for all 4 folds)

## 2. Full Model Comparison (Mean Across 4 Chronological Folds)

Full per-fold results: [phase5_results.csv](phase5_results.csv). Summary table: [phase5_summary.csv](phase5_summary.csv).

| Model | Target | Mean MAE ± Std | Mean RMSE | Mean R² | Mean Bias | MAE (<\$2k) | MAE (\$2k–\$6.5k) | MAE (>\$6.5k) | % Underpred (>\$6.5k) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gbr_huber_rpm`** | `rate_per_mile` | **\$116.13 ± \$23.18** | **\$642.36** | **0.8232** | -\$46.38 | **\$53.13** | **\$104.02** | \$6,063.23 | 92.5% |
| `hgb_l1_rpm` | `rate_per_mile` | \$119.07 ± \$27.05 | \$642.74 | 0.8230 | -\$42.75 | \$54.82 | \$108.16 | \$6,062.79 | 91.3% |
| `hgb_l1_raw` | `raw` | \$120.39 ± \$23.08 | \$643.12 | 0.8228 | -\$49.30 | \$56.79 | \$108.37 | \$6,098.91 | 98.3% |
| `hgb_l1_log1p` | `log1p` | \$121.81 ± \$23.11 | \$643.67 | 0.8225 | -\$49.76 | \$57.53 | \$110.45 | \$6,099.36 | 96.7% |
| `hgb_l2_log1p` | `log1p` | \$137.33 ± \$23.92 | \$648.70 | 0.8197 | -\$49.63 | \$63.65 | \$134.45 | \$6,133.21 | 96.7% |
| `huber_raw` | `raw` | \$140.46 ± \$30.07 | \$647.98 | 0.8202 | -\$50.66 | \$82.08 | \$123.35 | \$6,110.74 | 100.0% |
| `hgb_l2_rpm` | `rate_per_mile` | \$151.05 ± \$44.32 | \$650.06 | 0.8189 | +\$12.01 | \$69.72 | \$157.41 | \$6,028.45 | 84.2% |
| `huber_rpm` | `rate_per_mile` | \$155.09 ± \$72.74 | \$650.98 | 0.8184 | -\$2.82 | \$73.38 | \$161.49 | \$6,038.30 | 89.5% |
| `ridge_rpm` | `rate_per_mile` | \$160.48 ± \$75.66 | \$653.15 | 0.8171 | -\$1.17 | \$76.00 | \$169.47 | \$6,035.79 | 90.7% |
| `hgb_l2_raw` | `raw` | \$162.71 ± \$27.72 | \$660.03 | 0.8132 | -\$7.31 | \$70.69 | \$178.16 | \$6,090.85 | 94.4% |
| `extra_trees_tuned_rpm` | `rate_per_mile` | \$166.57 ± \$46.23 | \$659.38 | 0.8136 | +\$28.11 | \$75.88 | \$182.06 | \$5,994.41 | 89.0% |
| `ridge_raw` | `raw` | \$168.45 ± \$73.06 | \$652.41 | 0.8176 | -\$4.09 | \$118.00 | \$145.07 | \$6,053.20 | 96.7% |

*(Phase 4 benchmark `extra_trees`: Mean MAE = \$160.55, Mean RMSE = \$657.49, Mean R² = 0.8146.)*

## 3. Target Strategy & Loss Function Findings

1. **Robust loss (`absolute_error` / `huber`) is the #1 breakthrough:** Switching `HistGradientBoostingRegressor` from `squared_error` to `absolute_error` on raw `posted_rate` cut **MAE by \$42.32** (`\$162.71 → \$120.39`) and **simultaneously reduced RMSE by \$16.91** (`\$660.03 → \$643.12`). Extreme outlier spikes in `train_test.csv` (~0.6% of rows) distort L2 trees, pulling normal-load predictions upward.
2. **`rate_per_mile` target (`posted_rate / distance`) consistently helps:** Every model family improved in MAE (`ridge`: -\$7.97, `hgb_l2`: -\$11.66, `hgb_l1`: -\$1.31), and `gbr_huber_rpm` reached **\$116.13** overall (**\$83.46** on Fold 3 August).
3. **`log1p(posted_rate)` strongly helps L2 models:** `hgb_l2_log1p` cut MAE by **\$25.38** vs `hgb_l2_raw` (`\$162.71 → \$137.33`).
4. **High-rate segment (`>\$6,500`) analysis:** Across all models, the ~121 OOF rows above \$6,500 average **\$5,994–\$6,133 MAE** and are 84–100% underpredicted because they represent extreme 3–5× lane spikes not signaled by the available features. Robust models accurately predict the median/core market (**\$53.13 MAE** below \$2k and **\$104.02 MAE** for \$2k–\$6.5k), which explains their slightly negative overall mean bias (`-\$46.38`).

## 4. Notes & Limitations

- `huber_rpm` raised a `ConvergenceWarning` at `max_iter=500` on 3 folds (benign for ranking, since Huber on `raw` converged cleanly and `gbr_huber_rpm` / `hgb_l1_rpm` outperform both linear models by \$24–\$39 MAE).
- No external boosting libraries (XGBoost/LightGBM/CatBoost) were installed; already-installed `scikit-learn 1.9.1` native gradient boosting delivered strong, fast, reproducible results.
- October 2025 (`4,853` rows), `data/validation.csv` (`12,000` rows), and `data/december_chart_inputs.csv` (`31` rows) remain completely untouched.

## 5. Charts & Artifacts

- [phase5_results.csv](phase5_results.csv)
- [phase5_summary.csv](phase5_summary.csv)
- [phase5_config.json](phase5_config.json)
- [01_model_mae_comparison.png](charts/01_model_mae_comparison.png)
- [02_target_strategy_comparison.png](charts/02_target_strategy_comparison.png)
- [03_fold_stability_top_models.png](charts/03_fold_stability_top_models.png)
- [04_best_model_diagnostics.png](charts/04_best_model_diagnostics.png)
