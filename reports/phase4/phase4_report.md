# Phase 4 Report — Validation Strategy & Baseline Models

## 1. Executive Summary

- Established a **4-fold expanding-window chronological validation strategy** (June, July, August, September 2025) inside `data/train_test.csv`, reserving **October 2025 (4,853 rows)** as an untouched final chronological holdout.
- Enforced strict **per-fold preprocessing** (`PreprocessingPipeline` freshly fitted inside each fold) with zero target leakage, zero `load_id` usage, and zero contact with `data/validation.csv` or `data/december_chart_inputs.csv`.
- Evaluated **4 baseline models × 4 controlled feature experiments × 4 folds** (64 fits total).
- **Best leakage-safe baseline:** **`extra_trees` (`exp_a_default`)** — **Mean MAE = \$160.55 ± \$29.75**, **Mean RMSE = \$657.49 ± \$42.61**, **Mean R² = 0.8146 ± 0.0151** (an 86.1% MAE reduction vs `dummy_median`'s \$1,152.01).

## 2. Aggregate Model & Experiment Results

Full per-fold table: [baseline_results.csv](baseline_results.csv). Summary table: [baseline_summary.csv](baseline_summary.csv).

| Experiment | Model | Features | MAE Mean ± Std | RMSE Mean ± Std | R² Mean ± Std |
|---|---|---:|---:|---:|---:|
| `exp_a_default` | **`extra_trees`** | 51 | **\$160.55 ± \$29.75** | \$657.49 ± \$42.61 | 0.8146 ± 0.0151 |
| `exp_a_default` | `ridge` | 51 | \$168.45 ± \$73.06 | **\$652.41 ± \$41.55** | **0.8176 ± 0.0121** |
| `exp_a_default` | `random_forest` | 51 | \$176.81 ± \$27.85 | \$665.27 ± \$37.96 | 0.8101 ± 0.0139 |
| `exp_a_default` | `dummy_median` | 51 | \$1,152.01 ± \$37.12 | \$1,578.16 ± \$73.07 | -0.0671 ± 0.0203 |
| `exp_b_no_market_index` | `extra_trees` | 48 | \$167.76 ± \$36.13 | \$660.05 ± \$41.93 | 0.8131 ± 0.0156 |
| `exp_b_no_market_index` | `ridge` | 48 | \$180.58 ± \$68.38 | \$654.72 ± \$41.17 | 0.8163 ± 0.0114 |
| `exp_b_no_market_index` | `random_forest` | 48 | \$188.08 ± \$33.08 | \$666.42 ± \$39.50 | 0.8095 ± 0.0148 |
| `exp_c_signed_weights` | `extra_trees` | 51 | \$160.87 ± \$27.37 | \$658.62 ± \$42.55 | 0.8139 ± 0.0153 |
| `exp_c_signed_weights` | `ridge` | 51 | \$169.00 ± \$72.67 | \$652.51 ± \$41.49 | 0.8175 ± 0.0121 |
| `exp_c_signed_weights` | `random_forest` | 51 | \$173.80 ± \$27.17 | \$665.44 ± \$39.09 | 0.8101 ± 0.0141 |
| `exp_d_with_quote_signal` | `extra_trees` | 53 | \$158.27 ± \$27.39 | \$657.38 ± \$42.13 | 0.8147 ± 0.0149 |
| `exp_d_with_quote_signal` | `ridge` | 53 | \$170.64 ± \$80.68 | \$653.12 ± \$41.81 | 0.8172 ± 0.0129 |
| `exp_d_with_quote_signal` | `random_forest` | 53 | \$171.38 ± \$27.08 | \$665.12 ± \$40.30 | 0.8102 ± 0.0160 |

## 3. Controlled Experiment Conclusions

1. **Experiment A vs B (`market_index` included vs excluded):** Keeping `market_index` **consistently improves every model** (MAE better by `\$7.21` for Extra Trees, `\$12.12` for Ridge, `\$11.27` for Random Forest). *Note:* `december_chart_inputs.csv` lacks `market_index`, so Phase 5 must handle December's market-level input carefully (e.g., dual-model or smooth Nov–Dec market assumption).
2. **Experiment A vs C (`abs(weight)` vs signed weights):** Restoring sign-flipped weights via `abs(weight)` slightly improves `extra_trees` (`\$160.55` vs `\$160.87`) and `ridge` (`\$168.45` vs `\$169.00`) while remaining physically meaningful.
3. **Experiment A vs D (`quote_signal` ablation):** Confirmed **cross-fold instability**! Although `quote_signal` nudged down average tree MAE slightly in positive-correlation months (Jun/Sep), it **worsened** `ridge` by **+\$14.22** in Fold 2 (July, sign-flipped), `random_forest` by **+\$14.91** in Fold 3 (August, noise), and `extra_trees` by **+\$9.67** in Fold 3 (August, noise). **Decision: Keep `quote_signal` EXCLUDED.**

## 4. Reproducibility & Commands

```powershell
# Re-run automated test suite (Phase 3 + Phase 4)
.\.venv\Scripts\python.exe -m unittest discover -s tests/preprocessing -v
.\.venv\Scripts\python.exe -m unittest discover -s tests/validation -v

# Re-run all Phase 4 baseline experiments
.\.venv\Scripts\python.exe -u -m src.experiments.run_baseline_experiments
```

Environment metadata, hyperparameters, random seeds, fold definitions, and per-fold preprocessing audit logs are saved in [experiment_config.json](experiment_config.json).

## 5. Limitations & Recommendations for Phase 5

- Baseline models use raw `posted_rate` with MSE/L2 objectives, which causes the ~0.6% extreme outlier spikes (`>\$6.5k`) to pull normal-load predictions slightly upward (`+\$22.79` median bias) and inflate RMSE (`\$657`). Phase 5 should test **robust objectives (MAE / Huber / `log1p(posted_rate)` / `rate_per_mile`)**, **gradient boosting**, and **careful linear + nonlinear blending**.
- `validation.csv` and `december_chart_inputs.csv` remain completely untouched; no submission predictions have been generated yet.

See also: [validation_strategy.md](validation_strategy.md), [error_analysis.md](error_analysis.md).
