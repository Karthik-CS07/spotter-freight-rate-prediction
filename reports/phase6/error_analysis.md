# Phase 6 — Detailed Error Analysis (October 2025 Holdout)

Analyzed on the top-performing October candidate: **`blend_50_gbr_hgb`** (overall MAE **\$106.59**, RMSE **\$646.45**, median abs error **\$30.09**, 98.35% within 10%). Note that `gbr_huber_rpm` (`\$106.95`) and `hgb_l1_rpm` (`\$109.37`) exhibit virtually identical error profiles.

Full machine-readable breakdown: [error_analysis.json](error_analysis.json).

## A. Error by Target-Rate Range

| Rate Band | Count | MAE | RMSE | Mean Error (`pred−true`) | MAPE | % Underpredicted |
|---|---:|---:|---:|---:|---:|---:|
| `<$1,000` | 805 | \$76.76 | \$361.24 | +\$65.68 | 15.59% | 45.71% |
| `$1,000–$2,000` | 1,571 | **\$38.92** | \$164.26 | +\$14.19 | 2.62% | 46.28% |
| `$2,000–$4,000` | 1,727 | **\$61.03** | \$129.01 | +\$9.99 | **2.15%** | 44.41% |
| `$4,000–$6,500` | 723 | \$144.72 | \$453.79 | -\$14.25 | 2.96% | 40.39% |
| **`>$6,500`** | **27** | **\$6,826.13** | **\$7,941.94** | **-\$6,804.44** | **58.11%** | **88.89%** |

## B. Error by Equipment Type

| Equipment | Count | MAE | RMSE | Mean Error | MAPE | % Underpredicted |
|---|---:|---:|---:|---:|---:|---:|
| Dry Van | 2,745 | **\$92.17** | \$619.93 | -\$48.56 | 4.27% | 62.15% |
| Reefer | 1,190 | \$121.37 | \$711.67 | -\$10.03 | 5.72% | 32.44% |
| Flatbed | 918 | \$130.56 | \$635.23 | +\$47.51 | 6.07% | 9.37% |

*Observation:* Flatbed shows a slight positive mean error (`+\$47.51`, only 9.37% underpredicted), while Dry Van shows a negative mean error (`-\$48.56`, 62.15% underpredicted). Documented as a potential Phase 7/future refinement (no post-hoc tuning applied against October).

## C. Error by Distance Band

| Distance Band | Count | MAE | RMSE | Mean Error | MAPE | % Underpredicted |
|---|---:|---:|---:|---:|---:|---:|
| `0–300 mi` | 403 | \$26.31 | \$129.52 | +\$0.68 | 7.10% | 49.63% |
| `300–700 mi` | 1,299 | \$61.17 | \$337.21 | -\$18.06 | 5.20% | 47.88% |
| `700–1,200 mi` | 1,341 | \$89.26 | \$534.47 | -\$19.86 | 4.37% | 43.85% |
| `1,200–2,000 mi` | 1,041 | \$139.62 | \$788.84 | -\$27.65 | 4.57% | 43.80% |
| `>2,000 mi` | 769 | \$210.90 | \$1,046.86 | -\$29.93 | 5.03% | 40.57% |

Dollar MAE scales proportionally with distance, while relative error (MAPE) remains tightly controlled around **4.4%–5.2%** across all medium and long-haul lanes!

## D. Error by Weight Band (Including Missing & Negative Weights)

| Weight Band | Count | MAE | RMSE | Mean Error | MAPE | % Underpredicted |
|---|---:|---:|---:|---:|---:|---:|
| `<20k lb` | 386 | \$133.06 | \$677.44 | -\$20.44 | 6.49% | 39.90% |
| `20k–30k lb` | 1,648 | \$97.19 | \$568.86 | -\$6.90 | 5.14% | 41.93% |
| `30k–40k lb` | 2,021 | \$110.41 | \$714.82 | -\$32.69 | 4.54% | 47.60% |
| `>=40k lb` | 733 | \$105.81 | \$621.30 | -\$25.44 | 4.61% | 47.48% |
| **Originally Negative** | **33** | **\$78.34** | \$224.02 | +\$49.97 | 13.98% | 36.36% |
| **Missing** | **32** | **\$77.19** | \$104.60 | +\$22.51 | 3.26% | 34.38% |

Both cleaning strategies (`abs(weight)` for sign flips and training-median imputation for missing weights) performed smoothly on untouched October data with lower MAE than the overall dataset average.

## E. City Generalization

- **Known cities (both pickup & delivery in Jan–Sep):** `4,853 / 4,853` rows (**100%**), MAE = **\$106.59**, RMSE = **\$646.45**.
- **Unseen cities in October:** **0 rows.** (As identified in Phase 2 EDA, the 8 unseen cities appear only in `data/validation.csv`, which was intentionally kept untouched during Phase 6; geographic coordinate features are designed specifically to generalize to those unseen cities in the final phase.)

## F. High-Rate Shipment Analysis (`posted_rate > $6,500`)

- **Count:** **27 rows** (**0.556%** of October holdout)
- **MAE (`>$6,500`):** **\$6,826.13** | **RMSE:** **\$7,941.94**
- **Mean error:** **-\$6,804.44** | **% underpredicted:** **88.89%**
- **Core market (`≤$6,500`, 4,826 rows = 99.44%):** **MAE = \$69.00**, **RMSE = \$259.53**

**Interpretation:** Overall metrics **do hide** a sharp split between two regimes:
1. For **99.44% of shipments**, the model is extraordinarily accurate (**\$30.09 median abs error**, **\$69.00 MAE**, **\$259.53 RMSE**, **2–3% MAPE** in `$1k–$6.5k`).
2. For the **0.56% extreme spikes (`>$6,500`)**, the rates are 3–5× normal lane prices with no available explanatory feature signal; these 27 rows alone inflate overall MAE by **+\$37.59** and more than double overall RMSE (**\$259.53 → \$646.45**).

## G. Top 20 Largest Absolute Errors

| # | `load_id` | Date | Route | Equipment | Dist (mi) | Actual (\$) | Pred (\$) | Error (\$) |
|---:|---|---|---|---|---:|---:|---:|---:|
| 1 | `TR-043540` | 2025-10-03 | Milwaukee → Bakersfield | Dry Van | 1,893.0 | 17,514.11 | 3,626.10 | -13,888.01 |
| 2 | `TR-046214` | 2025-10-20 | Columbia → Tucson | Flatbed | 2,023.4 | 17,893.17 | 4,340.82 | -13,552.35 |
| 3 | `TR-047299` | 2025-10-27 | Boston → Bakersfield | Reefer | 2,979.1 | 19,110.30 | 6,131.25 | -12,979.05 |
| 4 | `TR-046517` | 2025-10-22 | Toledo → Albuquerque | Reefer | 1,684.3 | 14,784.38 | 3,676.66 | -11,107.72 |
| 5 | `TR-047537` | 2025-10-29 | Los Angeles → Richmond | Dry Van | 2,782.4 | 15,003.55 | 4,914.20 | -10,089.35 |
| 6 | `TR-046367` | 2025-10-21 | Bakersfield → Columbia | Dry Van | 2,251.9 | 14,403.14 | 4,356.60 | -10,046.54 |
| 7 | `TR-044268` | 2025-10-08 | Albany → Albuquerque | Dry Van | 2,492.6 | 14,425.42 | 4,411.30 | -10,014.12 |
| 8 | `TR-043385` | 2025-10-02 | Lexington → Lubbock | Dry Van | 1,187.0 | 11,696.44 | 2,378.88 | -9,317.56 |
| 9 | `TR-043303` | 2025-10-01 | Atlanta → Phoenix | Reefer | 2,083.1 | 13,894.55 | 4,670.23 | -9,224.32 |
| 10 | `TR-047587` | 2025-10-29 | Corpus Christi → Las Vegas | Flatbed | 1,383.3 | 11,596.28 | 2,974.20 | -8,622.08 |
| 11 | `TR-044345` | 2025-10-08 | Lexington → Albany | Dry Van | 1,040.0 | 10,566.25 | 2,092.45 | -8,473.80 |
| 12 | `TR-043887` | 2025-10-05 | Shreveport → Baltimore | Reefer | 1,348.4 | 11,052.72 | 3,002.74 | -8,049.98 |
| 13 | `TR-045820` | 2025-10-18 | Atlanta → Baltimore | Dry Van | 940.4 | 9,522.01 | 1,901.97 | -7,620.04 |
| 14 | `TR-043643` | 2025-10-04 | Milwaukee → Baltimore | Dry Van | 985.2 | 8,236.26 | 1,897.62 | -6,338.64 |
| 15 | `TR-046668` | 2025-10-23 | Albuquerque → Lexington | Dry Van | 1,643.6 | 9,305.14 | 3,100.45 | -6,204.69 |
| 16 | `TR-045286` | 2025-10-14 | Providence → Baton Rouge | Dry Van | 1,590.7 | 9,208.20 | 3,146.15 | -6,062.05 |
| 17 | `TR-047821` | 2025-10-30 | Los Angeles → Little Rock | Reefer | 1,722.4 | 9,939.89 | 3,956.69 | -5,983.20 |
| 18 | `TR-044162` | 2025-10-07 | Baton Rouge → Detroit | Flatbed | 1,189.2 | 8,425.34 | 2,664.43 | -5,760.91 |
| 19 | `TR-047662` | 2025-10-30 | Phoenix → Oklahoma City | Dry Van | 1,261.3 | 8,276.00 | 2,636.53 | -5,639.47 |
| 20 | `TR-045174` | 2025-10-13 | Corpus Christi → Atlanta | Dry Van | 832.1 | 7,004.30 | 1,853.51 | -5,150.79 |

All 20 largest errors are extreme high-rate spikes (`\$7,004`–`\$19,110`) where predictions align with normal lane market rates (`\$1,854`–`\$6,131`).

Charts:
- [02_actual_vs_predicted_october.png](charts/02_actual_vs_predicted_october.png)
- [03_residuals_october.png](charts/03_residuals_october.png)
- [04_error_by_rate_range.png](charts/04_error_by_rate_range.png)
