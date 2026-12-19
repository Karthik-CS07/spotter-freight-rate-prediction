# Phase 4 Error Analysis — Best Leakage-Safe Baseline

Analyzed out-of-fold predictions from **`extra_trees` (`exp_a_default`)** across all 4 expanding-window folds (**19,124 validation rows**, June–September 2025).

## 1. Overall Residual Summary

- **Mean bias (`pred − true`):** `+$16.87`
- **Median bias (`pred − true`):** `+$22.79`
- **Underpredicted rows:** `37.76%` | **Overpredicted rows:** `62.24%`
- **Absolute error percentiles:**
  - `p90`: **\$278.35**
  - `p95`: **\$422.05**
  - `p99`: **\$1,536.41**
  - `max`: **\$19,397.07**

## 2. Error by Actual Freight-Rate Range

| Actual Rate Range | Count | MAE | RMSE | Mean Bias (`pred − true`) | % Underpredicted |
|---|---:|---:|---:|---:|---:|
| \$0–\$1k | 3,028 | \$71.31 | \$290.13 | +\$56.89 | 35.27% |
| \$1k–\$2k | 6,151 | \$73.19 | \$212.75 | +\$38.09 | 38.17% |
| \$2k–\$3k | 4,142 | \$110.41 | \$173.07 | +\$59.00 | 35.06% |
| \$3k–\$4.5k | 4,014 | \$197.43 | \$316.96 | +\$95.01 | 35.00% |
| \$4.5k–\$6.5k | 1,668 | \$274.50 | \$550.15 | -\$3.54 | 50.00% |
| **>\$6.5k** | **121** | **\$5,828.91** | **\$7,460.74** | **-\$5,816.04** | **95.04%** |

### Key Takeaways
1. **Core distribution (`$0–$4.5k`, 90.6% of rows):** Errors are modest and slightly overpredicted (`+$38` to `+$95` bias) because MSE-trained trees pull normal predictions upward toward rare high-rate outlier spikes!
2. **Upper tail (`>$6.5k`, only 121 rows / 0.63% of OOF):** Accounts for a massive share of overall RMSE (`\$657.49` vs MAE `\$160.55`). Because these extreme spikes are 3–5× normal lane rates, the model consistently underpredicts them (`95.04%` underpredicted, mean bias `-\$5,816.04`).
3. **Largest errors:** All 10 largest errors are extreme long-haul spikes (e.g., `TR-037765`: Phoenix → Syracuse, 2,810.9 mi, actual `\$24,294.98`, predicted `\$4,897.91`, error `-\$19,397.07`).

## 3. Cross-Fold Stability

In `exp_a_default`, MAE varied meaningfully across months:
- `fold_1_jun`: \$151.38 (`extra_trees`) vs \$143.50 (`ridge`)
- `fold_2_jul`: \$201.11 (`extra_trees`) vs \$275.92 (`ridge`) — peak-summer shift after June
- `fold_3_aug`: \$159.58 (`extra_trees`) vs **\$112.42** (`ridge`) — post-peak drop
- `fold_4_sep`: \$130.13 (`extra_trees`) vs \$141.98 (`ridge`)

**Implications for Phase 5:**
- MSE loss is heavily distorted by the ~0.6% extreme high-rate spikes, causing slight upward bias on normal loads (`+$22.79` median bias). Testing **MAE / Huber / `log(posted_rate)` / `rate_per_mile`** targets is a high-leverage improvement!
- Combining strong **linear extrapolation** (`Ridge`/`Huber`) with **nonlinear tree/boosting models** (and pruning noisy temporal features) should directly improve stability across months and unseen cities.

Charts:
- [03_best_baseline_actual_vs_pred.png](charts/03_best_baseline_actual_vs_pred.png)
- [04_best_baseline_residuals.png](charts/04_best_baseline_residuals.png)
