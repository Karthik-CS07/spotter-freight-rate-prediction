# Phase 5 Completion Audit (Updated After Gap Closure)

All Phase 5 gaps identified in the initial audit are now **closed and verified**.

| Audit Item | Status | Evidence |
|---|---|---|
| 1. Feature ablation on advanced models | **Complete** | `gbr_huber_rpm` & `hgb_l1_rpm` tested on `exp_a_default` (51), `exp_b_no_market_index` (48), `exp_c_signed_weights` (51) across all 4 folds (`gap_closure_ablation_summary.csv`). Best overall: `gbr_huber_rpm` + `exp_a_default` (**\$116.13 ± \$23.18 MAE**). |
| 2. Ensemble experiments | **Complete** | Fixed equal-weight blends executed (`gap_closure_ensemble_results.csv`): `blend_50_gbr_hgb` (**\$117.23**), `blend_50_gbr_et` (**\$131.34**). Neither beat single `gbr_huber_rpm` (**\$116.13**). Zero outer-fold weight optimization. |
| 3. Automated tests (`tests/models/` + existing) | **Complete** | **24 / 24 passed**: `preprocessing` (11/11), `validation` (7/7), `models` (6/6). |
| 4. Prediction conversion & safety | **Complete** | `src/models/advanced_models.py` tightened: exact `log1p`/`expm1`, strict `distance > 0` check, overflow guard (`20.0`), and explicit `ensure_positive_finite(min_rate=0.01)` strictly for predictions (never targets). |
| 5. October holdout protection | **Complete** | Zero overlap with `2025-10-01..2025-10-31` (`4,853` rows) across all CV folds, ablations, and ensembles (`test_03_october_reserved_as_untouched_holdout`). |
| 6. Best model reproducibility | **Complete** | `gbr_huber_rpm` (`random_state=42`) reproduced bit-for-bit across runs: Fold 1 `\$133.42`, Fold 2 `\$131.78`, Fold 3 `\$83.46`, Fold 4 `\$115.88` (Mean **\$116.13 ± \$23.18**). |
| 7. Integrity & no final predictions | **Complete** | Original CSVs and `score.py` unchanged; `validation.csv` and `december_chart_inputs.csv` untouched; `validation_predictions.csv` does not exist; `outputs/` and `scorer_results/` empty. |

All results and configurations are consolidated in [advanced_model_results.csv](advanced_model_results.csv) and [experiment_config.json](experiment_config.json).
