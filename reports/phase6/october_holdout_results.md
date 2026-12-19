# Phase 6 — Untouched October 2025 Holdout Results

## 1. Split & Protocol

- **Training period:** `2025-01-01` to `2025-09-30` (**43,147 rows**)
- **Untouched holdout period:** `2025-10-01` to `2025-10-31` (**4,853 rows**)
- **Preprocessing:** Fresh `PreprocessingPipeline` (`exp_a_default`: 51 features, `abs(weight)`, `market_index` included, `quote_signal` excluded) fitted strictly on Jan–Sep 2025 only.
- **Zero tuning against October:** All models used exact approved Phase 4/5 hyperparameters (`random_state=42`). Neither `data/validation.csv` nor `data/december_chart_inputs.csv` was accessed.

## 2. Overall October 2025 Holdout Metrics

Machine-readable outputs: [holdout_metrics.csv](holdout_metrics.csv), [holdout_metrics.json](holdout_metrics.json).

| Model | MAE | RMSE | R² | Mean Error (`pred−true`) | Median Abs Err | P90 Abs Err | P95 Abs Err | Within 10% | Within 20% | Within 30% | Fit+Pred (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`blend_50_gbr_hgb`** | **\$106.59** | \$646.45 | 0.8211 | -\$20.94 | **\$30.09** | \$114.77 | \$172.48 | **98.35%** | **98.35%** | **98.35%** | 152.9s |
| **`gbr_huber_rpm`** | \$106.95 | \$647.50 | 0.8206 | -\$29.27 | \$30.31 | **\$114.31** | **\$171.37** | **98.35%** | **98.35%** | **98.35%** | 146.1s |
| **`hgb_l1_rpm`** | \$109.37 | **\$645.91** | **0.8214** | **-\$12.61** | \$31.80 | \$125.12 | \$186.72 | 98.31% | **98.35%** | **98.35%** | **6.8s** |
| `extra_trees_default` | \$128.53 | \$653.96 | 0.8170 | -\$31.53 | \$43.84 | \$169.30 | \$244.23 | 95.51% | 97.96% | 98.25% | 30.6s |

### Bias Interpretation
All four models have a slight **negative mean error** (`-\$12.61` to `-\$31.53`), meaning they slightly underpredict on average. As shown in [error_analysis.md](error_analysis.md), this is driven by the **27 extreme high-rate spikes (`>\$6,500`)** — on normal loads (`\$1,000–\$4,000`), mean error is near zero (`+\$9.99` to `+\$14.19`).

## 3. Comparison vs Phase 5 Chronological CV (Jun–Sep 2025)

| Model | Phase 5 CV MAE (Mean ± Std) | Oct 2025 MAE | Delta (Oct − CV) | Phase 5 CV RMSE | Oct 2025 RMSE | Phase 5 CV R² | Oct 2025 R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`gbr_huber_rpm`** | **\$116.13 ± \$23.18** | \$106.95 | -\$9.18 | **\$642.36** | \$647.50 | **0.8232** | 0.8206 |
| `blend_50_gbr_hgb` | \$117.23 ± \$25.17 | **\$106.59** | -\$10.64 | \$642.46 | \$646.45 | 0.8232 | 0.8211 |
| `hgb_l1_rpm` | \$119.07 ± \$27.05 | \$109.37 | -\$9.70 | \$642.74 | **\$645.91** | 0.8230 | **0.8214** |
| `extra_trees_default` | \$160.55 ± \$29.75 | \$128.53 | -\$32.02 | \$657.49 | \$653.96 | 0.8146 | 0.8170 |

Every model outperformed its 4-fold CV mean MAE on October (with more training history — 9 months vs 5–8 months — and no sharp summer regime jump like June→July). All three robust gradient-boosting candidates beat `extra_trees_default` by **\$19.16–\$21.94 MAE**.

Chart: [01_model_cv_vs_october_mae.png](charts/01_model_cv_vs_october_mae.png)
