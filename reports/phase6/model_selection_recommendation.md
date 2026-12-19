# Final Model Selection Recommendation (Phase 6)

## 1. Evidence Summary

| Candidate | Phase 5 CV MAE (Jun–Sep) | Oct 2025 Holdout MAE | Oct RMSE | Oct R² | Runtime (Fit+Pred) | Complexity |
|---|---:|---:|---:|---:|---:|---|
| **`gbr_huber_rpm`** *(Recommended)* | **\$116.13 ± \$23.18** | \$106.95 | \$647.50 | 0.8206 | 146.1s | Single model |
| `blend_50_gbr_hgb` *(Close alternative)* | \$117.23 ± \$25.17 | **\$106.59** | \$646.45 | 0.8211 | 152.9s | 2-model blend |
| `hgb_l1_rpm` *(Fast alternative)* | \$119.07 ± \$27.05 | \$109.37 | **\$645.91** | **0.8214** | **6.8s** | Single model |
| `extra_trees_default` *(Baseline)* | \$160.55 ± \$29.75 | \$128.53 | \$653.96 | 0.8170 | 30.6s | Single model |

## 2. Recommendation: **`gbr_huber_rpm` (`exp_a_default`, 51 features)**

### Reasoning
1. **Strongest across 4-fold chronological CV:** Lowest mean MAE (**\$116.13**), lowest cross-fold variance (**±\$23.18**), and best mean CV RMSE (**\$642.36**) and R² (**0.8232**).
2. **Confirmed on untouched October 2025 holdout:** **\$106.95 MAE**, **\$30.31 median abs error**, **98.35% within 10%**, beating `extra_trees_default` by **\$21.58 MAE**.
3. **Why not select `blend_50_gbr_hgb` strictly from October?** The `\$0.36` October MAE advantage (`\$106.59` vs `\$106.95`) is within noise and reverses the 4-fold CV ranking (`\$117.23` vs `\$116.13`). Choosing a single, simpler model avoids selecting solely on one holdout month.
4. **Simpler & cleaner pipeline:** Single `GradientBoostingRegressor(loss="huber", alpha=0.9)` on `posted_rate / distance` with exact inverse multiplication and explicit `ensure_positive_finite()` safety step.

### December Chart Inputs Consideration (`market_index` Absent)
As verified in Phase 5 gap closure, `december_chart_inputs.csv` does **not** include `market_index`. In Phase 7 final inference, we recommend:
- **For `validation_predictions.csv` (Nov–Dec 2025, `market_index` present):** Fit `gbr_huber_rpm` on all 48,000 rows of `train_test.csv` using `exp_a_default` (51 features, `quote_signal` excluded).
- **For `december_chart_inputs.csv` (31 rows, `market_index` absent):** Either use the companion `gbr_huber_rpm` trained on **`exp_b_no_market_index`** (48 features; scored **\$104.40 MAE** in September!) or clearly document the fixed market-index assumption, so the December sensitivity curve reflects pure date variation without artificial imputation jump.

## 3. Future Improvement Ideas (Not Tuned Against October)
- Investigate equipment-specific residual bias (Flatbed `+\$47.51` vs Dry Van `-\$48.56` in October) using inner chronological CV only.
- Explore quantile/prediction intervals to quantify uncertainty for rare extreme-rate spikes (`>\$6,500`).
