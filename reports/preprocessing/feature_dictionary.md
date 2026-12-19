# Feature Dictionary — Phase 3 Preprocessing Pipeline

Default leakage-safe feature matrix contains **51 numeric features** (`include_quote_signal=False`). Enabling `include_quote_signal=True` adds 2 optional columns (**53 total**).

## 1. Core Freight & Cleaning Indicators (11 features; 13 with optional `quote_signal`)

| Feature | Type | Description | Leakage-Safe? |
|---|---|---|---|
| `distance` | float | Supplied lane distance (miles) | Yes |
| `log_distance` | float | `log1p(max(distance, 0))` | Yes |
| `sqrt_distance` | float | `sqrt(max(distance, 0))` | Yes |
| `weight` | float | Cleaned weight (lb); `abs(weight)` for sign flips, train-median imputed if missing | Yes |
| `log_weight` | float | `log1p(max(weight, 0))` | Yes |
| `weight_was_missing` | binary | `1` if original `weight` was NaN | Yes |
| `weight_was_negative` | binary | `1` if original `weight` was `< 0` | Yes |
| `weight_per_mile` | float | `weight / max(distance, 1.0)` | Yes |
| `market_index` | float | Supplied `market_index`, train-median imputed if missing/absent | Yes (absent in Dec) |
| `market_index_was_missing` | binary | `1` if original `market_index` was NaN or column absent | Yes |
| `market_index_x_log_distance` | float | Interaction `market_index * log_distance` | Yes |
| `quote_signal` *(optional)* | float | Excluded by default; train-median imputed if enabled | **High risk** (unstable sign) |
| `quote_signal_was_missing` *(optional)* | binary | Excluded by default; `1` if absent/NaN | Optional |

## 2. Geographic & City Generalization Features (20 features)

| Feature | Type | Description |
|---|---|---|
| `pickup_lat`, `pickup_lon` | float | Origin coordinates (supplied, or train lookup if missing) |
| `delivery_lat`, `delivery_lon` | float | Destination coordinates (supplied, or train lookup if missing) |
| `delta_lat`, `delta_lon` | float | `delivery - pickup` lat/lon difference |
| `abs_delta_lat`, `abs_delta_lon` | float | Absolute lat/lon span |
| `midpoint_lat`, `midpoint_lon` | float | Geographic midpoint of the lane |
| `haversine_miles` | float | Great-circle distance between pickup and delivery (miles) |
| `distance_minus_haversine` | float | Supplied road distance minus haversine distance |
| `distance_to_haversine_ratio` | float | `clip(distance / max(haversine_miles, 1.0), 0, 20)` |
| `bearing_sin`, `bearing_cos` | float | Circular encoding of lane compass bearing |
| `coords_from_lookup` | binary | `1` if coordinates came from training city lookup (all 31 Dec rows) |
| `pickup_is_unseen` | binary | `1` if pickup city was absent from training set |
| `delivery_is_unseen` | binary | `1` if delivery city was absent from training set |
| `pickup_train_freq` | float | Training-only relative pickup frequency (`0.0` if unseen) |
| `delivery_train_freq` | float | Training-only relative delivery frequency (`0.0` if unseen) |

## 3. Temporal / Date Features (13 features)

| Feature | Type | Description |
|---|---|---|
| `year` | float | Calendar year |
| `month` | float | Calendar month (1–12) |
| `day` | float | Day of month (1–31) |
| `day_of_week` | float | Day of week (`0`=Monday … `6`=Sunday) |
| `day_of_year` | float | Day of year (1–366) |
| `week_of_year` | float | ISO week number |
| `is_weekend` | binary | `1` for Saturday/Sunday, else `0` |
| `month_sin`, `month_cos` | float | Cyclical month encoding (period 12) |
| `dow_sin`, `dow_cos` | float | Cyclical day-of-week encoding (period 7) |
| `doy_sin`, `doy_cos` | float | Cyclical day-of-year encoding (period 365.25) |

## 4. Equipment & Interaction Features (7 features)

| Feature | Type | Description |
|---|---|---|
| `equip_Dry_Van` | binary | `1` if `equipment == "Dry Van"` (baseline category) |
| `equip_Flatbed` | binary | `1` if `equipment == "Flatbed"` |
| `equip_Reefer` | binary | `1` if `equipment == "Reefer"` |
| `equip_Flatbed_x_distance` | float | Flatbed × `distance` |
| `equip_Flatbed_x_log_weight` | float | Flatbed × `log_weight` |
| `equip_Reefer_x_distance` | float | Reefer × `distance` |
| `equip_Reefer_x_log_weight` | float | Reefer × `log_weight` |

## Excluded Columns

- `load_id` — identifier only (returned separately to preserve exact prediction alignment).
- `posted_rate` — target variable (`y_train`), never present in `X`.
- `quote_signal` — excluded by default due to unstable monthly sign-flip behavior.
