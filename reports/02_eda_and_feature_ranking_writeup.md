# Exploratory Data Analysis (EDA) & Ranked Price-Deviation Features — Write-Up

**Authoritative Task 2 Companion Write-Up | Executed Notebook:** `notebooks/01_data_exploration.ipynb`  
**Supporting Module:** `src/eda.py` | **Plot Theme:** `src/plotstyle.py`  
**Split Discipline:** All target distributions, correlations, pricing anomaly slices, and feature rankings are computed strictly on the training split (`train`, `n = 1,921`, `SEED = 42`), keeping `valid` (`n = 479`) untouched for honest benchmarking and `freight_load_pricing_holdout.csv` sealed until Week 4.

---

## 1. What We Built & Pushed

1. **Pure NumPy/Pandas EDA & Ranking Module (`src/eda.py`):**
   - Implemented SciPy/scikit-learn-free statistical primitives: tie-aware `spearman_rank_corr()`, `pearson_corr()`, Bergsma bias-corrected `cramers_v()` (with explicit `"<missing>"` levels), `numeric_categorical_eta_matrix()`, `missingness_correlation_summary()`, `price_deviation_summary()`, `anomaly_summary()`, `two_way_interaction_scan()`, and `rank_price_deviation_features()`.
2. **Executed Annotated Notebook (`notebooks/01_data_exploration.ipynb`):**
   - Executed end-to-end (`64` cells, `30` code cells, `10` CVD-safe matplotlib figures, `0` errors) covering Load (`load_weight_lbs`, `equipment_type`), Lane (`origin_market`, `destination_market`, `lane_distance_miles`), and Carrier/Posting (`hours_to_pickup`, `day_of_week_posted`, `shipper_tier`) distributions, inter-feature correlations, pricing anomalies, two-way interactions, and ranked predictors of price deviation.

---

## 2. Key EDA Findings Across Load, Lane, and Carrier Features (`train`, `n = 1,921`)

1. **Right-Skewed Target & Implied Payout Dispersion:**
   - `agreed_rate_per_mile` spans `1.00–10.14 USD/mile` on `train` (`median = 3.67`, `mean = 4.27`, `IQR = 2.14–6.19`, `MAD around median = 2.0791 USD/mile`), with `20` training rows (`24` across all `2,400` rows) outside the documented `[1.05, 9.80]` range (`5` below, `15` above; retained unclipped).
   - Implied load payout (`agreed_rate_per_mile * lane_distance_miles`) spans `$62.16` to `$28,746.90` (`median = $4,501.61`), driven linearly by distance while per-mile rates remain nearly flat across mileage bands.
2. **Near-Orthogonal Covariate Design & MCAR Missingness:**
   - Numeric feature pairs are mutually uncorrelated (`max |Spearman rho| = 0.0213`).
   - Categorical feature pairs exhibit near-zero association (`max bias-corrected Cramér's V = 0.0552`), even though `Southeast` (`78.1%`), `Southeast` destination (`77.6%`), `Monday` (`77.9%`), and `Enterprise` (`77.5%`) dominate marginal counts.
   - Numeric–categorical variance ratios never exceed `eta_squared = 0.0058`, and missingness indicators (`6.19%–8.07%` per quote-time feature on `train`) correlate weakly with one another (`|r| <= 0.0745`) and with the target or `|y - median|` (`|r| <= 0.0392`), supporting explicit `"<missing>"` levels and fold-safe median imputation without zero-filling.
3. **Structural Pricing & Data Anomalies Uncovered:**
   - **Urgent Pickup Floor (`hours_to_pickup < 2.0h`):** Only `12` training loads (`15` total) fall under `2.0` hours, but none price below **`$2.43/mile`** (`median = $4.38`, `mean = $4.61/mile`), and near-urgent `[2, 6)h` loads (`n = 46`) remain elevated (`median = $4.32`, `mean = $4.83/mile`) compared with `>= 72h` planned loads (`median = $3.49/mile`).
   - **Geographic–Mileage Mismatch & Sparse Lane Matrix:** `same_market` lanes reach `2,849` miles (`train median = 1,406` vs. `cross_market` `1,514` miles), reflecting asynchronous geocoding to stale rate zones plus `15–20` mile routing-engine discrepancies. Across the `6 × 6` market matrix, `25/36` pairs have `< 10` training loads and `2` pairs (`Texas Gulf -> Mountain West`, `Northeast -> Midwest`) have `0` training loads.
   - **Timing-Suspect Bid Paradox (`carrier_bids_received`):** Excluded from `QUOTE_TIME_FEATURES`; `25` settled training loads (`33` total) record `0` bids (`mean = $4.80/mile`), while `10/12` urgent `< 2.0h` loads log `21–32` bids despite minimal lead time.
   - **Post-Outcome Settlement Leak (`finance_settlement_code`):** Hard-excluded; explains `57.95%` of raw target variance (`eta_squared = 0.5795`, `p = 0.0005`) and `47.70%` of `|y - 3.67|` variance (`39.57%` conditional MAD reduction).
   - **Two-Way Interaction Scan:** Across 6 domain pairs (`origin × destination`, `equipment × distance`, `equipment × hours`, `equipment × weight`, `origin × equipment`, `shipper_tier × hours`), none clear permutation noise (`perm_p_abs_dev >= 0.24`, `perm_p_raw >= 0.33`).

---

## 3. Ranked Features Most Likely to Predict Price Deviation (`|y - 3.67|`, Train Split `n = 1,921`)

Features in `QUOTE_TIME_FEATURES` ranked descending by **`eta_squared_abs_dev`** (share of variance in absolute price deviation $|y - \text{median}(y_{\text{train}})|$ explained across 5 quantile bins / categorical levels + `"<missing>"`, `2,000` permutations, `SEED = 42`):

| Rank | Feature (`QUOTE_TIME_FEATURES`) | Domain Group | Type | `eta_squared_abs_dev` | `mad_reduction_pct` | `spearman_abs_dev` | `eta_squared_raw` | `spearman_raw` | `perm_p_value` (`abs_dev`) | `perm_p_raw` (`y`) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | `day_of_week_posted` | Carrier / Posting | categorical | **0.0061** | +0.48% | — | 0.0026 | — | 0.1114 | 0.6752 |
| **2** | `lane_distance_miles` | Lane | numeric | **0.0038** | +0.23% | +0.0235 | 0.0025 | +0.0343 | 0.2034 | 0.4278 |
| **3** | `destination_market` | Lane | categorical | **0.0038** | +0.08% | — | 0.0005 | — | 0.2944 | 0.9850 |
| **4** | `hours_to_pickup` | Carrier / Posting | numeric | **0.0025** | **+0.58%** | -0.0273 | **0.0044** | **-0.0576** | 0.4483 | **0.0170** *(checks)* |
| **5** | `origin_market` | Lane | categorical | **0.0020** | +0.15% | — | 0.0022 | — | 0.7051 | 0.6302 |
| **6** | `load_weight_lbs` | Load | numeric | **0.0018** | +0.00% | +0.0452 | 0.0015 | -0.0235 | 0.6042 | 0.6867 |
| **7** | `equipment_type` | Load | categorical | **0.0017** | +0.09% | — | 0.0007 | — | 0.4823 | 0.8706 |
| **8** | `shipper_tier` | Carrier / Posting | categorical | **0.0006** | +0.05% | — | 0.0002 | — | 0.8771 | 0.9885 |

*Excluded columns (shown separately for leakage contrast only, never used as predictors):*
- `finance_settlement_code` (`post_outcome` leakage): `eta_squared_abs_dev = 0.4770`, `mad_reduction_pct = +39.57%`, `eta_squared_raw = 0.5795` (`p = 0.0005`).
- `carrier_bids_received` (`timing_suspect`): `eta_squared_abs_dev = 0.0026`, `mad_reduction_pct = +0.05%`, `spearman_raw = +0.0095` (`p = 0.3998`).

### How This Guides the Baseline & Downstream Modeling
- **Dispersion vs. Directional Level:** `day_of_week_posted`, `lane_distance_miles`, and `destination_market` lead slightly on categorical/binned *dispersion* (`eta_squared_abs_dev = 0.0038–0.0061`), while **`hours_to_pickup`** delivers the strongest **conditional MAD reduction (`+0.58%`)** and the only statistically significant monotonic **directional rate shift** (`spearman_raw = -0.0576`, `p = 0.0170`).
- **Regularization Mandate:** Because every legitimate pre-posting feature explains `< 0.7%` of variance individually, unregularized multi-way lookup tables overfit small cells (`25/36` lane pairs `< 10` rows). Our Task 3 baseline (`src/baseline.py`) therefore combines an `hours_to_pickup` urgent uplift + ridge-shrunk log-lead decay with heavily shrunk additive main-effect offsets across `equipment_type`, `origin_market`, `destination_market`, and coarse `lane_distance_miles` bands.
