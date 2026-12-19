# Key EDA Findings & Modeling Implications

This note summarizes the most important discoveries from Phase 2 EDA in plain language and outlines what they mean for Phase 3 (preprocessing, validation design, and modeling).

## Top 7 Findings

1. **`quote_signal` is a critical trap (unstable/inverted leakage).**
   Its correlation with rate-per-mile flips between **+0.48** (Jan–Mar, Jun, Sep), **-0.47** (Apr–May, Jul, Oct), and **~0.00** (Aug). Its spread in `validation.csv` (`std = 0.220`) resembles the pure-noise month August (`std = 0.223`), and it is missing from `december_chart_inputs.csv`. We should **drop `quote_signal`** from baseline/primary models (or rigorously verify it on a time-based holdout before ever touching it).

2. **Strict chronological validation is mandatory.**
   `train_test.csv` is **Jan–Oct 2025** (48,000 rows) and `validation.csv` is **Nov–Dec 2025** (12,000 rows). A random split would leak same-day/future information and hide how the model behaves during future months when `market_index` drops from `1.083` (train mean) to `0.927` (val mean). We should use a **time-based validation split** (e.g., expanding/rolling time windows or holding out the latest 1–2 months).

3. **12.06% of validation rows involve unseen cities.**
   Eight cities (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) appear in `validation.csv` (1,447 rows) but never in `train_test.csv`. Models must use **geographic coordinates (`pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`) and spatial/distance features** rather than relying solely on raw city IDs or target-encoding city names.

4. **Negative weights and missing values exist in both train and validation.**
   - `weight` has **292 negative values** in train and **145 negative values** in validation (exact sign-flipped range `-47,500` to `-5,000` lb), plus 300 missing in train and 165 missing in validation. In Phase 3, `abs(weight)` (plus an optional flag if helpful) and robust imputation are natural candidates to test.
   - `market_index` has 374 missing in train and 249 missing in validation, and is absent from `december_chart_inputs.csv` (so a December prediction pipeline must either impute/derive a smooth Nov–Dec market level or provide a clean fallback).

5. **`distance` dominates total rate (`r = 0.909`), with clear equipment premiums.**
   Average distance is ~1,135 miles across all equipment types, while average rate per mile is **\$2.115 (Dry Van) < \$2.295 (Flatbed) < \$2.383 (Reefer)**. Modeling **`rate_per_mile` (`posted_rate / distance`)** or **`log(posted_rate)`** alongside raw `posted_rate` is strongly worth comparing in Phase 3.

6. **Severe rate-per-mile outliers exist (~1.4% of train rows).**
   While 98% of loads fall between **\$1.67/mi and \$3.18/mi** (median \$2.15/mi), there are **329 loads below \$1.00/mi** (down to \$0.33/mi) and **340 loads above \$4.00/mi** (up to \$14.13/mi, max rate \$25,533). We should **never blindly drop outliers from validation**, and on the training set we should compare robust losses (e.g., MAE / Huber) and carefully tested outlier handling.

7. **December chart inputs are well-supported spatially, but require temporal extrapolation.**
   The fixed `Lexington → Fort Wayne` Dry Van lane (`360 mi`, `32,000 lb`) has 21 exact historical Dry Van rows in `train_test.csv` (mean \$823.31). Because `december_chart_inputs.csv` omits `market_index`, `quote_signal`, and coordinates, our final pipeline must handle missing optional columns cleanly when scoring December.
