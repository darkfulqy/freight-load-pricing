# Problem Framing & Data Quality Audit — Historical Freight Load Pricing

**Authoritative Task 1 Deliverable | Dataset:** `freight_load_pricing_train.csv` (`2,400` loads × `12` columns)  
**Split Governance:** Stratified 80/20 (`SEED = 42`) → `train` (`n = 1,921`) and `valid` (`n = 479`) via `src/data.py`  
**Holdout Status:** `freight_load_pricing_holdout.csv` remains strictly sealed (`HoldoutSealedError`); never opened or inspected.

---

## 1. Executive Summary

This report formulates the platform's freight load pricing task as a **pre-posting supervised regression problem**: predicting the final contracted rate per mile (`agreed_rate_per_mile`, continuous `float64`, **USD per mile net of platform fee**) from load, lane, and shipper attributes available *before* a load is posted to carriers. Using **Mean Absolute Error (MAE, USD/mile)** as the primary evaluation metric—supported by **Root Mean Squared Error (RMSE, USD/mile)**—a constant train-split median baseline (`3.67 USD/mile`) establishes the reference benchmark on the `479`-load validation split at **`MAE = 2.11 USD/mile`** (`2.1096`) and **`RMSE = 2.57 USD/mile`** (`2.5704`).

Auditing all `2,400` labelled training records (`src/checks.py` and split-safe verification on `train` = `1,921`) reveals nine structural data and operational constraints that govern modeling:
1. **Severe post-outcome leakage:** `finance_settlement_code` is entered by finance *after* carrier invoice reconciliation and explains `57.95%` of train target variance (`eta_squared = 0.5795`, permutation `p = 0.0005`; `above_forecast` train mean `$7.17/mi` vs. `at_or_below_forecast` `$2.89/mi`). It is strictly excluded.
2. **Timing-suspect feature:** `carrier_bids_received` is labeled `"At collection"` in `DATA_DICTIONARY.md` yet defined as bids received *after posting and before rate acceptance*, exhibits `33` zero-bid settled loads (`25` train / `8` valid), and has zero univariate signal (`spearman_rho = 0.0095`, `p = 0.6942`). It is excluded from `QUOTE_TIME_FEATURES`.
3. **Pervasive MCAR-like missingness:** Individual input features are missing in `6.08%`–`8.04%` of rows (`11.04%` for `finance_settlement_code`), affecting **`41.2%` (`988/2,400`)** of rows across the `8` `QUOTE_TIME_FEATURES` (`44.4%` / `1,065` across all `9` collected `FEATURES`; `50.2%` / `1,204` including settlement). Missingness is uninformative for the target (`eta_squared <= 0.0009` on train).
4. **Right-skewed target with `1.0%` out-of-range labels:** Observed rates span `1.00–10.14 USD/mile` (`24` rows outside documented `[1.05, 9.8]`: `7` below, `17` above), retained unclipped.
5. **Extreme categorical skew & sparse lane matrix:** `Southeast`, `Monday`, and `Enterprise` each account for `~78%` of non-null rows; `25/36` market pairs have `< 10` rows (`Texas Gulf -> Mountain West` has `0` everywhere; `Northeast -> Midwest` has `0` in train and `3` in validation).
6. **Stale geocoding & dual routing engines:** `same_market` (`median = 1,420.5` mi, `max = 2,849` mi) and `cross_market` (`median = 1,523.5` mi, `max = 2,847` mi) distance distributions nearly overlap, and two routing engines disagree by `15–20` miles on identical city pairs.
7. **Underpowered critical urgent regime (`hours_to_pickup < 2.0`):** Only `15` urgent loads exist (`12` train / `3` valid), exhibiting an elevated floor (`min = $2.43/mi`; train mean `$4.61/mi`, 95% CI `[3.58, 5.77]`).
8. **Missing temporal and granular keys:** No posting timestamp, shipper ID, or city-level lane key exists; `load_id` sequence shows no drift (`|r| <= 0.033`).
9. **Weak marginal quote-time signal:** Only `hours_to_pickup` (`spearman_rho = -0.0576`, `p = 0.0170`) separates marginally from noise on `train`.

Key repository references: `src/data.py` (immutable schema contract, leakage boundary, split, holdout seal), `src/checks.py` (`python -m src.checks` audit CLI), `notebooks/01_data_exploration.ipynb`, `freight_load_pricing/DATA_DICTIONARY.md`, and `freight_load_pricing/notes/from_the_ml_engineer.md`.

---

## 2. Business Context & Supervised Regression Problem Formulation

### 2.1 Platform Architecture & Data Provenance
Per `freight_load_pricing/README.md`, the dataset is exported nightly from the platform's transactional database by joining three internal operational systems:
1. **Shipper-facing quoting API logs** — captures load dimensions (`load_weight_lbs`, `equipment_type`), timing (`hours_to_pickup`, `day_of_week_posted`), shipper tier (`shipper_tier`), and routing-engine distance (`lane_distance_miles`). Two different routing engines serve quote requests depending on which microservice handles the call, introducing `15–20 miles` of disagreement on identical city pairs (`notes/from_the_ml_engineer.md`).
2. **Carrier bid management service** — tracks carrier bid responses (`carrier_bids_received`) after a load is posted and records the final booking confirmation (`agreed_rate_per_mile`).
3. **Finance settlement ledger** — populated asynchronously after delivery and invoice reconciliation (`finance_settlement_code`).

Additionally, market-zone columns (`origin_market`, `destination_market`) are populated by an **asynchronous third-party geocoding enrichment job** that maps ZIP codes to FMCSA market regions and occasionally resolves to stale rate zones. Note that the training dataset is synthetic data engineered to replicate the real platform's messiness and operational failure modes (`freight_load_pricing/README.md`).

### 2.2 Formal Problem Statement & Target Specification
- **Operational Question:** *"What price should the platform quote a shipper for a given load on a given lane so that the quote is competitive enough to win the booking while still protecting carrier margin? Can we predict the final agreed rate per mile before the load is posted?"*
- **Task Type:** Supervised tabular **regression**.
- **Mathematical Formulation:** Given pre-posting quote-time covariates $\mathbf{x}_i \in \mathcal{X}_{\text{quote}}$ (the `8` columns in `QUOTE_TIME_FEATURES`, preserving explicit missingness), learn a deterministic pricing function $f: \mathcal{X}_{\text{quote}} \to \mathbb{R}_{>0}$ from historical settled loads $\{(\mathbf{x}_i, y_i)\}_{i=1}^{n_{\text{train}}}$ to predict:
  $$\hat{y}_i = f(\mathbf{x}_i) \approx \text{agreed\_rate\_per\_mile}_i$$
- **Target Variable (`agreed_rate_per_mile`):**
  - **Type & Nulls:** Continuous `float64`; `0` missing values across all `2,400` rows (`775` distinct values).
  - **Exact Definition (`DATA_DICTIONARY.md`):** *"The final contracted rate in USD per mile agreed between shipper and carrier at the time of booking confirmation, net of platform fee."*
  - **Unit:** **USD per mile (`USD/mile`), net of platform fee**.
  - **Availability:** **After the outcome is known** (realized only at carrier-shipper booking confirmation).

### 2.3 Pre-Posting Prediction Timing Boundary
At quote generation time—*before* the load is posted to the carrier marketplace—only attributes known at or before quoting API submission are causally admissible. Any attribute populated during marketplace bidding (`carrier_bids_received`, until proven otherwise) or after invoice reconciliation (`finance_settlement_code`) violates causal timing and introduces target leakage. `src/data.py` enforces this boundary programmatically via `QUOTE_TIME_FEATURES`, `TIMING_SUSPECT_COLUMNS`, and `POST_OUTCOME_COLUMNS`.

### 2.4 Evaluation Metrics & Constant Reference Baseline
- **Primary Metric — Mean Absolute Error (`MAE`, in `USD/mile`):**
  $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} \lvert y_i - \hat{y}_i \rvert$$
  MAE shares the exact operational unit (`USD/mile`) of the quote, reflects average dollar-per-mile mispricing linearly, and resists distortion from the right-skewed upper tail (`median = 3.68` vs. `mean = 4.27`, `max = 10.14 USD/mile`).
- **Secondary Metric — Root Mean Squared Error (`RMSE`, in `USD/mile`):**
  $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$
  RMSE penalizes large tail errors (such as under-quoting `$8–$10/mi` loads) and serves as a tail-risk diagnostic alongside operational mispricing rate (covered in Week 1 Task 3).
- **Constant Train-Median Reference (`n = 479` validation loads):** Quoting every validation load at the `train`-split median (`3.67 USD/mile`) yields:
  - **Validation `MAE = 2.11 USD/mile`** (`2.1096 USD/mile`)
  - **Validation `RMSE = 2.57 USD/mile`** (`2.5704 USD/mile`)
  - Validation slice MAEs: `standard` (`n = 438`) = `2.0939 USD/mile`, `unknown` (`n = 38`) = `2.1937 USD/mile`, `urgent` (`n = 3`) = `3.3400 USD/mile` (`RMSE = 3.6727 USD/mile`).

---

## 3. Complete 12-Column Schema, Timing & Leakage Classification

All `12` columns of `freight_load_pricing_train.csv` (`n = 2,400`) are classified below into four operational roles aligned with `src/data.py`:
- **`QUOTE_TIME_FEATURES` (8 columns, admissible):** `load_weight_lbs`, `lane_distance_miles`, `hours_to_pickup`, `origin_market`, `destination_market`, `equipment_type`, `day_of_week_posted`, `shipper_tier`.
- **`TIMING_SUSPECT_COLUMNS` (1 column, excluded pending mentor confirmation):** `carrier_bids_received`.
- **`POST_OUTCOME_COLUMNS` (1 column, hard-excluded leakage):** `finance_settlement_code`.
- **Identifier & Target (2 columns):** `load_id` (`ID_COL`) and `agreed_rate_per_mile` (`TARGET`).

| Column | Pandas Dtype | Missing (`n`, `%` of `2,400`) | Unique Non-Null | Dictionary *Available* | True Operational Timing | `src/data.py` Role | Modeling Decision |
|---|---|---:|---:|---|---|---|---|
| `load_id` | `str` | 0 (0.00%) | 2,400 | At collection | Quote/booking record creation | `ID_COL` | Never a feature; sort/split key only |
| `origin_market` | `str` | 170 (7.08%) | 6 | At collection | Pre-posting (async geocoded FMCSA zone) | `QUOTE_TIME_FEATURES` | Admissible (handle `<missing>` / stale zones) |
| `destination_market` | `str` | 166 (6.92%) | 6 | At collection | Pre-posting (async geocoded FMCSA zone) | `QUOTE_TIME_FEATURES` | Admissible (handle `<missing>` / stale zones) |
| `equipment_type` | `str` | 0 (0.00%) | 5 | At collection | Pre-posting (shipper declaration) | `QUOTE_TIME_FEATURES` | Admissible |
| `load_weight_lbs` | `float64` | 165 (6.88%) | 2,169 | At collection | Pre-posting (shipper declaration) | `QUOTE_TIME_FEATURES` | Admissible (impute in fold + indicator) |
| `lane_distance_miles` | `float64` | 157 (6.54%) | 1,527 | At collection | Pre-posting (2 routing engines, `±15–20` mi) | `QUOTE_TIME_FEATURES` | Admissible (impute in fold + indicator) |
| `hours_to_pickup` | `float64` | 193 (8.04%) | 2,080 | At collection | Pre-posting (posted-to-pickup lead time) | `QUOTE_TIME_FEATURES` | Admissible (regime key `< 2.0h` + indicator) |
| `day_of_week_posted` | `str` | 155 (6.46%) | 7 | At collection | Pre-posting (posting timestamp weekday) | `QUOTE_TIME_FEATURES` | Admissible (handle `<missing>`) |
| `shipper_tier` | `str` | 192 (8.00%) | 4 | At collection | Pre-posting (CRM account tier) | `QUOTE_TIME_FEATURES` | Admissible (handle `<missing>`) |
| `carrier_bids_received` | `float64` | 146 (6.08%) | 35 | At collection *(contradictory)* | **Post-posting / pre-acceptance** | `TIMING_SUSPECT_COLUMNS` | **Excluded** until mentor confirms timing |
| `finance_settlement_code` | `str` | 265 (11.04%) | 2 | After outcome is known | **Post-settlement** (invoice reconciliation) | `POST_OUTCOME_COLUMNS` | **Hard-excluded** (`load_train()` drops by default) |
| `agreed_rate_per_mile` | `float64` | 0 (0.00%) | 775 | After outcome is known | At booking confirmation | `TARGET` | Supervised regression target (`y`) |

### 3.1 Post-Outcome Leakage: `finance_settlement_code`
`DATA_DICTIONARY.md` describes `finance_settlement_code` as a *"short alphanumeric code entered by the finance operations team in the settlement ledger once the carrier invoice has been processed and reconciled."* Inspection reveals it actually contains two forecast-relative outcome labels rather than batch codes, and it directly leaks the target magnitude:

| `finance_settlement_code` Level | Full (`n = 2,400`) Count (%) | Full Mean (`USD/mi`) | Train (`n = 1,921`) Count (%) | Train Mean (`USD/mi`) | Train Median (`USD/mi`) | Train Range (`USD/mi`) |
|---|---:|---:|---:|---:|---:|---:|
| `at_or_below_forecast` | 1,439 (59.96%) | 2.89 | 1,158 (60.28%) | 2.89 | 2.71 | [1.00, 9.38] |
| `above_forecast` | 696 (29.00%) | 7.18 | 559 (29.10%) | 7.17 | 7.29 | [1.12, 10.14] |
| `<missing>` (`NaN`) | 265 (11.04%) | 4.10 | 204 (10.62%) | 4.13 | 3.55 | [1.05, 9.94] |

On the `train` split (`n = 1,921`), `finance_settlement_code` achieves **`eta_squared = 0.5795`** (`perm_p_value = 0.0005`; `0.5812` on full `n = 2,400`, `0.5884` on `valid` `n = 479`), separating `above_forecast` (`$7.17` train / `$7.18` full) from `at_or_below_forecast` (`$2.89`) by `$4.28/mile`. Including it would yield artificially inflated offline accuracy that completely collapses in pre-posting production.

### 3.2 Timing-Suspect Feature: `carrier_bids_received`
Although `DATA_DICTIONARY.md` marks `carrier_bids_received` as `"At collection"`, its text defines it as *"number of distinct carrier bid responses received for this load before the shipper accepted a rate."* Bids arrive *after* posting, whereas quoting occurs *before* posting. Furthermore:
- **`33` settled loads have `0` bids** on the full dataset (`1.38%` of `2,400`; `25` in `train` [`1.30%`], `8` in `valid` [`1.67%`]) while still recording a contracted `agreed_rate_per_mile` (`0`-bid full mean `$4.67/mi`, train mean `$4.80/mi` vs. `>0`-bid mean `$4.27/mi`), suggesting direct-awarded freight or asynchronous bid logging.
- On `train`, its univariate rank correlation with `agreed_rate_per_mile` is **`spearman_rho = 0.0095`** (`perm_p_value = 0.6942`). Excluding it from `QUOTE_TIME_FEATURES` prevents potential post-posting leakage at zero univariate signal cost.

---

## 4. Dataset Coverage, Integrity & Validation Split Governance

### 4.1 Volume, Uniqueness & Absence of Temporal / Entity Keys
- **Dimensions:** `2,400` rows × `12` columns (`freight_load_pricing_train.csv`).
- **Zero Duplicates across All Projections (`n = 2,400`):**
  - Duplicate `load_id`: `0` (`TR-00001` through `TR-02400`, strictly monotonic with constant step `+1`).
  - Duplicate full 12-column rows: `0`; duplicate rows ignoring `load_id` (11 columns): `0`; duplicate rows on `FEATURES + POST_OUTCOME_COLUMNS` (10 columns): `0`; duplicate rows on `FEATURES` (9 columns): `0`; duplicate rows on `QUOTE_TIME_FEATURES` (8 columns): `0`.
- **Missing Grouping & Ordering Keys:** The export contains **no posting timestamp/date**, **no shipper account ID** (only 4-level `shipper_tier`), and **no city/ZIP-level lane key** (only 6 broad FMCSA regions).

### 4.2 `load_id` Ordering Stationarity
Because `load_id` (`TR-00001`..`TR-02400`) is the only ordinal index, we tested sequence drift across `0..2,399` (`n = 2,400`):
- **Linear/Rank Correlations with `load_id` sequence:** `agreed_rate_per_mile` (`r = +0.0245`, `rho = +0.0288`; train `rho = +0.0190`, `p = 0.3988`), `lane_distance_miles` (`r = +0.0330`, `rho = +0.0332`), `load_weight_lbs` (`r = +0.0089`), `hours_to_pickup` (`r = -0.0119`), `carrier_bids_received` (`r = +0.0144`). All `|r| <= 0.033`.
- **Quartile Block Stability (600-row blocks):** Mean target rates across `Q1`–`Q4` stay tightly bounded at `4.22`, `4.18`, `4.37`, and `4.31 USD/mile` (std `2.47–2.51`). Rolling 200-load target means stay within `[3.92, 4.66] USD/mile`.

### 4.3 Stratified 80/20 Validation Split (`SEED = 42`) & Sealed Holdout
Absent timestamps, entity IDs, or sequence drift, `split_train_validation()` (`src/data.py`) sorts by `load_id` and performs a deterministic 80/20 split stratified on `pickup_regime x target_quintile` (keeping `urgent` as a single stratum).

| Split | Rows (`%`) | `standard` (`>=2.0h`) | `urgent` (`<2.0h`) | `unknown` (`NaN`) | Target Mean (Std) | Target Median [Q25, Q75] | Target Range |
|---|---:|---:|---:|---:|---:|---:|---|
| **Full** | 2,400 (100.0%) | 2,192 (91.33%) | 15 (0.62%) | 193 (8.04%) | 4.269 (2.490) | 3.68 [2.11, 6.18] | [1.00, 10.14] |
| **Train** | 1,921 (80.04%) | 1,754 (91.31%) | 12 (0.62%) | 155 (8.07%) | 4.268 (2.488) | 3.67 [2.14, 6.19] | [1.00, 10.14] |
| **Valid** | 479 (19.96%) | 438 (91.44%) | 3 (0.63%) | 38 (7.93%) | 4.274 (2.501) | 3.76 [2.09, 6.16] | [1.03, 9.92] |

- **Zero Leakage Across Splits:** `len(set(train.load_id) & set(valid.load_id)) == 0`; all target-association checks (`src/checks.py` and EDA) run strictly on `train` (`n = 1,921`).
- **Sealed Holdout:** `freight_load_pricing/data/freight_load_pricing_holdout.csv` is protected by `HoldoutSealedError` unless `FREIGHT_UNSEAL_HOLDOUT=week4` and has never been accessed.

---

## 5. Missingness Audit

Per `DATA_DICTIONARY.md`, *"Empty cells are genuinely missing, not zero."*

### 5.1 Per-Column Missingness
| Column | Role | Full Missing (`n = 2,400`) | Train Missing (`n = 1,921`) | Valid Missing (`n = 479`) |
|---|---|---:|---:|---:|
| `finance_settlement_code` | Post-outcome | 265 (11.04%) | 204 (10.62%) | 61 (12.73%) |
| `hours_to_pickup` | Quote-time | 193 (8.04%) | 155 (8.07%) | 38 (7.93%) |
| `shipper_tier` | Quote-time | 192 (8.00%) | 145 (7.55%) | 47 (9.81%) |
| `origin_market` | Quote-time | 170 (7.08%) | 132 (6.87%) | 38 (7.93%) |
| `destination_market` | Quote-time | 166 (6.92%) | 130 (6.77%) | 36 (7.52%) |
| `load_weight_lbs` | Quote-time | 165 (6.88%) | 125 (6.51%) | 40 (8.35%) |
| `lane_distance_miles` | Quote-time | 157 (6.54%) | 129 (6.72%) | 28 (5.85%) |
| `day_of_week_posted` | Quote-time | 155 (6.46%) | 119 (6.19%) | 36 (7.52%) |
| `carrier_bids_received` | Timing-suspect | 146 (6.08%) | 112 (5.83%) | 34 (7.10%) |
| `load_id` | Identifier | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `equipment_type` | Quote-time | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `agreed_rate_per_mile` | Target | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

### 5.2 Row-Level Missingness Across Three Feature Sets
Because the repository references three distinct column sets, row-level completeness must be labeled by exact feature scope:

| Column Set | Columns | Full (`n = 2,400`) Rows `>= 1` Missing | Full Breakdown (`0 / 1 / 2 / 3 / 4 / 5` missing) | Train (`n = 1,921`) Rows `>= 1` Missing |
|---|---:|---:|---|---:|
| **`QUOTE_TIME_FEATURES`** | 8 | **988 (41.2% / 41.17%)** | `1,412 / 801 / 168 / 15 / 4 / 0` | **774 (40.3% / 40.29%)** |
| **`FEATURES` (`src/checks.py`)** | 9 | **1,065 (44.4% / 44.38%)** | `1,335 / 821 / 213 / 27 / 4 / 0` | **835 (43.5% / 43.47%)** |
| **`FEATURES + POST_OUTCOME_COLUMNS`** | 10 | **1,204 (50.2% / 50.17%)** | `1,196 / 865 / 281 / 51 / 6 / 1` | **942 (49.0% / 49.04%)** |

Dropping incomplete rows would discard **`41.2%`** of quote-time training volume (and fail on live incomplete requests).

### 5.3 Missingness Mechanism & Target Independence
- **Cross-column indicator correlation:** Pairwise correlations among missingness indicators do not exceed `|r| = 0.055` on full (`|r| <= 0.047` across the 7 nullable `QUOTE_TIME_FEATURES`), matching independent ~`6.5%`–`8.0%` dropout.
- **Missingness vs. Target (`agreed_rate_per_mile`):**
  - On `full` (`n = 2,400`): across all `9` nullable columns, indicator correlation with `agreed_rate_per_mile` has **`max |pearson_r| = 0.0234`** (`finance_settlement_code`; `max |r| = 0.0218` among `9` `FEATURES` for `origin_market`).
  - On `train` (`n = 1,921`): **`max |pearson_r| = 0.0301`** (`origin_market`) and **`eta_squared <= 0.0009`** across all columns (`src/checks.py`: `origin_market` `0.0009` [`p = 0.1769`], `lane_distance_miles` `0.0006`, `day_of_week_posted` `0.0005`, `carrier_bids_received` `0.0004`, `finance_settlement_code` `0.0004`, `load_weight_lbs` `0.0002`, `destination_market` `0.0002`, `shipper_tier` `0.0000`, `hours_to_pickup` `0.0000`, `equipment_type` `0.0000`).
- **Imputation & Representation Policy:** Missingness is MCAR-consistent. Never zero-fill missing numerics (zero-filling `hours_to_pickup` falsely triggers the `< 2.0h` urgent regime). Fit numeric imputers strictly inside training folds, represent missing categoricals as `"<missing>"`, and preserve binary missingness indicators.

---

## 6. Target Variable Range & Quality Audit

### 6.1 Distribution & Implied Load Revenue
`agreed_rate_per_mile` is right-skewed (`skew = 0.566` full / `0.573` train; excess `kurt = -0.862` full):
- **Full (`n = 2,400`):** `min = 1.00`, `1% = 1.08`, `5% = 1.21`, `25% = 2.11`, `median = 3.68`, `mean = 4.269`, `std = 2.490`, `75% = 6.1825`, `95% = 8.96`, `99% = 9.6602`, `max = 10.14 USD/mile`.
- **Train (`n = 1,921`):** `min = 1.00`, `25% = 2.14`, `median = 3.67`, `mean = 4.268`, `std = 2.488`, `75% = 6.19`, `max = 10.14 USD/mile`.
- **Implied Total Load Revenue (`agreed_rate_per_mile * lane_distance_miles`):** Across `2,243` non-missing-distance rows on full (`1,792` train), revenue averages **`$6,356.79`** (train `$6,358.16`), median **`$4,473.30`** (train `$4,501.61`), IQR **`$2,167.01–$9,212.63`**, spanning `$62.16` (`TR-00437`: `56 mi × $1.11/mi`) to `$28,746.90` (`TR-01038`: `2,835 mi × $10.14/mi`).

### 6.2 Out-of-Documented-Range Rows (`24` Rows / `1.0%`)
`DATA_DICTIONARY.md` states range `1.05 – 9.8`, whereas observed values span **`1.00 – 10.14 USD/mile`**:
- **Total Violations (`n = 2,400`):** **`24` rows (`1.00%`)** — **`7` below `1.05`** (`0.29%`, `[1.00, 1.04]`: `5` train, `2` valid) and **`17` above `9.8`** (`0.71%`, `[9.81, 10.14]`: `15` train, `2` valid).
- **Consistency Check:** Every below-range row (`7/7`) has `finance_settlement_code == "at_or_below_forecast"`, and every non-missing above-range row (`14/14`; `3` `<missing>`) has `"above_forecast"`. None are urgent (`hours_to_pickup` `25.50–166.35` where present), and values continue smoothly from the `1%` (`1.08`) and `99%` (`9.66`) empirical quantiles.
- **Policy Decision:** **Retain all `24` rows unclipped.** Clamping targets to `[1.05, 9.8]` without mentor confirmation biases tail error metrics against real extreme bookings.

---

## 7. Feature Balance, Lane Sparsity & Geographic/Distance Anomalies

### 7.1 ~78% Categorical Skew & Pairwise Independence
Four of the five categorical columns are heavily concentrated (`~78%` of non-null rows) on a single dominant level (`n = 2,400`):

| Column | Non-Null `n` (`Missing`) | Levels | Dominant Level (`% of Non-Null` / `% Total`) | Smallest Level (`Count`, `% Non-Null`) |
|---|---:|---:|---|---|
| `origin_market` | 2,230 (170) | 6 | `Southeast` (`1,742`, **78.12%** / 72.58%) | `Texas Gulf` (`90`, 4.04%) |
| `destination_market` | 2,234 (166) | 6 | `Southeast` (`1,733`, **77.57%** / 72.21%) | `Mountain West` (`91`, 4.07%) |
| `equipment_type` | 2,400 (0) | 5 | `Reefer` (`598`, 24.92%) | `Intermodal` (`115`, **4.79%**) |
| `day_of_week_posted` | 2,245 (155) | 7 | `Monday` (`1,749`, **77.91%** / 72.88%) | `Thursday` (`70`, 3.12%) |
| `shipper_tier` | 2,208 (192) | 4 | `Enterprise` (`1,711`, **77.49%** / 71.29%) | `SMB` (`157`, 7.11%) |

- **4-Way Dominant Co-occurrence:** `Southeast` origin + `Southeast` destination + `Monday` + `Enterprise` occurs in **`643 / 2,400` rows (`26.79%` total; `36.18%` of `1,777` complete-4 rows)**, matching expected independence (`653.51` / `27.23%`).
- **Pairwise Independence:** Across all `10` categorical pairs (non-null rows, `1,000` permutations), Cramér's $V \in [0.0370, 0.0686]$; `9/10` pairs have `p >= 0.23`, and `equipment_type × day_of_week_posted` (`V = 0.0686`, `p = 0.013`) is non-significant after Bonferroni correction ($\alpha = 0.005$).

### 7.2 Sparse 6×6 Origin–Destination Lane Matrix
Across `2,077` full rows with both markets known (`323` missing origin, destination, or both):
- **`Southeast -> Southeast` dominates:** **`1,256` rows** (`60.47%` of known pairs; `52.33%` of all `2,400`; `1,007` train / `249` valid), while the other `35` pairs average `23.46` rows (`median = 5.0`).
- **Extreme Pair Sparsity:**
  - **Full (`2,077` known):** **`25 / 36` pairs `< 10` rows**; `17 / 36` `< 5` rows; **`1 / 36` = `0` rows** (`Texas Gulf -> Mountain West`).
  - **Train (`1,667` known):** **`25 / 36` pairs `< 10` rows**; `21 / 36` `< 5` rows; **`2 / 36` = `0` rows** (`Texas Gulf -> Mountain West`, **`Northeast -> Midwest`**).
  - **Valid (`410` known):** `Northeast -> Midwest` appears **`3` times in validation (`0` in train)**, and `10` additional pairs in validation have only `1–4` training examples.
- **Consequence:** Models cannot rely on unsmoothed `(origin_market, destination_market)` lookup keys; they must separate origin and destination effects or apply empirical-Bayes shrinkage toward marginal priors.

### 7.3 Same-Market vs. Cross-Market Distance Mismatch & Dual Routing Engines
Comparing `lane_distance_miles` (`2,243` non-null rows: `min = 49`, `median = 1,474`, `mean = 1,470.0`, `std = 803.1`, `max = 2,849`; `load_weight_lbs` spans `2,070–43,987`, `median = 23,079`):

| Lane Group | Total Rows | Dist Non-Null (`Missing`) | Min | 25% | Median | Mean | Std | 75% | Max | `> 2,000 mi` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `same_market` | 1,279 | 1,200 (79) | 49.0 | 798.3 | **1,420.5** | 1,455.3 | 800.9 | 2,162.8 | **2,849.0** | 363 |
| `cross_market` | 798 | 740 (58) | 56.0 | 839.3 | **1,523.5** | 1,497.5 | 800.3 | 2,224.0 | **2,847.0** | 236 |
| `missing_market` | 323 | 303 (20) | 49.0 | 726.5 | 1,498.0 | 1,461.2 | 819.5 | 2,191.0 | 2,844.0 | 97 |

`same_market` lanes (including `363` loads `> 2,000` miles and reaching `2,849` miles) are nearly indistinguishable in mileage from `cross_market` lanes (`median = 1,420.5` vs. `1,523.5` miles). Two loads sit `< 50` miles (`TR-00245` and `TR-02378` at `49.0` mi). Together with `README.md` (stale async FMCSA geocoding) and `notes/from_the_ml_engineer.md` (`15–20` mile disagreement between two routing microservices), **exact-distance joins and `same_market` geography heuristics are invalid.**

---

## 8. Univariate Signal Strength & Urgent Pickup Regime (Train Split Only)

### 8.1 Model-Free Target Associations (`train`, `n = 1,921`, `2,000` Permutations)
Reproduced from `src/checks.py` strictly on `train` (`n = 1,921`):

| Column | Role | Measure | Value | `perm_p_value` |
|---|---|---|---:|---:|
| `finance_settlement_code` | Post-outcome leak | `eta_squared` | **0.5795** | **0.0005** |
| `hours_to_pickup` | Quote-time | `spearman_rho` | **-0.0576** | **0.0170** |
| `lane_distance_miles` | Quote-time | `spearman_rho` | 0.0343 | 0.1544 |
| `load_weight_lbs` | Quote-time | `spearman_rho` | -0.0235 | 0.3143 |
| `carrier_bids_received` | Timing-suspect | `spearman_rho` | 0.0095 | 0.6942 |
| `day_of_week_posted` | Quote-time | `eta_squared` | 0.0026 | 0.6647 |
| `origin_market` | Quote-time | `eta_squared` | 0.0022 | 0.6367 |
| `equipment_type` | Quote-time | `eta_squared` | 0.0007 | 0.8711 |
| `destination_market` | Quote-time | `eta_squared` | 0.0005 | 0.9845 |
| `shipper_tier` | Quote-time | `eta_squared` | 0.0002 | 0.9860 |

Among all `8` quote-time features, only `hours_to_pickup` (`spearman_rho = -0.0576`, `p = 0.0170`) shows statistically distinguishable marginal correlation on `train`. Any large jump in validation accuracy without strong interaction/regime evidence should trigger immediate leakage auditing.

### 8.2 The Urgent Pickup Regime (`hours_to_pickup < 2.0`)
`notes/from_the_ml_engineer.md` warns that `hours_to_pickup < 2.0` behaves like a distinct regime where legacy heuristics broke down. Observed counts and target rates across `pickup_regime`:

| Split | Regime | `n` (`%` Split) | Mean (`USD/mi`) | Std | Median | Min | Max | Train 95% Bootstrap CI (`B = 10,000`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Full (`2,400`)** | `urgent` (`<2.0h`) | 15 (0.62%) | 4.93 | 2.28 | 4.39 | **2.43** | 8.68 | — |
| | `standard` (`>=2.0h`) | 2,192 (91.33%) | 4.27 | 2.48 | 3.67 | 1.02 | 10.14 | — |
| | `unknown` (`NaN`) | 193 (8.04%) | 4.24 | 2.60 | 3.75 | 1.00 | 9.83 | — |
| **Train (`1,921`)** | `urgent` (`<2.0h`) | **12** (0.62%) | **4.61** | 2.03 | **4.38** | **2.43** | 8.68 | Mean `[3.58, 5.77]` / Med `[2.87, 5.96]` |
| | `standard` (`>=2.0h`) | 1,754 (91.31%) | 4.27 | 2.48 | 3.67 | 1.02 | 10.14 | Mean `[4.15, 4.38]` / Med `[3.49, 3.83]` |
| | `unknown` (`NaN`) | 155 (8.07%) | 4.27 | 2.60 | 3.89 | 1.00 | 9.81 | Mean `[3.87, 4.68]` / Med `[2.82, 4.43]` |
| **Valid (`479`)** | `urgent` (`<2.0h`) | **3** (0.63%) | 6.22 | 3.23 | 8.07 | 2.49 | 8.11 | — |
| | `standard` (`>=2.0h`) | 438 (91.44%) | 4.27 | 2.49 | 3.79 | 1.03 | 9.92 | — |
| | `unknown` (`NaN`) | 38 (7.93%) | 4.14 | 2.63 | 3.30 | 1.07 | 9.83 | — |

Key findings:
1. **Elevated rate floor & near-urgent drift:** Urgent loads never fall below **`$2.43/mile`** (vs. `standard` `Q25 = $2.14/mile`), and `2/3` validation urgent loads (`TR-00980` at `$8.07`, `TR-00302` at `$8.11`) sit near the upper tail, driving constant-median validation `MAE = 3.34 USD/mile`. Near-urgent `[2, 6)h` loads on train (`n = 46`) also show elevated rates (`mean = $4.83`, `median = $4.32`).
2. **`unknown` tracks `standard`:** Missing `hours_to_pickup` (`193` total; `155` train mean `$4.27`) tracks `standard` (`$4.27`), not `urgent`.
3. **Low single-split power:** With only `12` train and `3` valid urgent loads, a single split has wide uncertainty (train mean CI `[3.58, 5.77]`); downstream evaluation requires repeated stratified CV with interval estimates.

---

## 9. Operational Constraints, Refusal vs. Fallback Policy & Engineering Guardrails

Addressing every operational constraint in `freight_load_pricing/notes/from_the_ml_engineer.md`:

1. **Metric-First Reporting:** Always report **`MAE (USD/mile)`** and **`RMSE (USD/mile)`** alongside sample size and slice breakdown before quoting any score.
2. **Unseen-Input & 3am-Safe Schema Handling:**
   - All categorical encoders and lookup tables must explicitly handle `NaN` (`"<missing>"`) and unseen levels (`"<unknown>"`) via `.get(..., fallback)`—zero `KeyError` crashes.
   - Market pairs (`(origin_market, destination_market)`) must use **hierarchical shrinkage / additive marginal fallback** so unseen pairs (`Northeast -> Midwest` in validation; `Texas Gulf -> Mountain West`) gracefully back off to origin, destination, equipment, and global train estimates.
3. **Pre-Committed Refusal / Escalation vs. Offline Benchmark Fallback Policy:**
   To prevent retrofitting an ad-hoc confidence threshold post-launch, the operational boundary is fixed *now*:
   - **Offline Benchmark Rule (`src/baseline.py` & Week 1–3 CV):** Always emit a deterministic numeric prediction (`100%` coverage across all `479` validation loads) for apples-to-apples MAE/RMSE comparison against the `2.11 USD/mile` reference, while reporting slice metrics separately for `standard` (`438`), `urgent` (`3`), and `unknown` (`38`):
     - Missing `hours_to_pickup` (`unknown`) falls back to the `standard`/global regime (`is_hours_to_pickup_missing = 1`, never imputed to `0`).
     - Missing numeric inputs impute to training-fold medians + binary missingness indicators.
     - `urgent` (`< 2.0h`) uses an explicit `urgent`-regime estimate shrunk toward near-urgent/train-urgent rates and floored above the observed urgent minimum (`$2.43/mi`).
   - **Production Serving Escalation Rule (for Mentor/Ops Sign-Off):**
     - **Do NOT refuse on general missingness** (`41.2%` of quote-time rows have `>= 1` missing value; rejecting them breaks quoting availability, and missingness is MCAR). Instead, return the fallback quote with structured metadata flags (`fallback_reason`).
     - **Route/Flag `urgent` (`hours_to_pickup < 2.0`, `0.62%` of volume) and severe-missingness (`>= 3` missing quote-time features, `0.79%`) for dispatcher review / soft refusal** of unassisted auto-quoting, supplying the model's `urgent` point estimate and wide uncertainty band (`[3.58, 5.77] USD/mile`) to the pricing desk.
     - **Flag `hours_to_pickup` missing (`unknown`, `8.04%`)** with `missing_hours_to_pickup=True` (served using the `standard` fallback unless pickup lead time is required upstream before binding a quote).
4. **Routing-Engine Discrepancy Guardrail:** Never join, match, or deduplicate records on exact `lane_distance_miles` (`15–20` mile dual-engine variance); use `load_id` or `>= 25`-mile tolerance buckets.

---

## 10. Summary Risk Register & Open Questions for the Mentor

### 10.1 Risk Register
| # | Issue / Finding | Quantified Evidence (`train` / `full`) | Engineering Consequence |
|---|---|---|---|
| 1 | `finance_settlement_code` leakage | Train `eta_squared = 0.5795` (`p = 0.0005`); `7.17` vs `2.89 USD/mi` | Hard-drop at data loader (`load_train()`); block in feature selector |
| 2 | `carrier_bids_received` suspect timing | `33` zero-bid settled loads (`25` train); `rho = 0.0095`, `p = 0.6942` | Exclude from `QUOTE_TIME_FEATURES` pending mentor sign-off |
| 3 | Pervasive missingness | `6.08%–8.04%` per feature; `41.2%` (`988`) quote-time rows incomplete | Fold-safe median/mode imputation + indicators; never drop or zero-fill |
| 4 | Target outside `[1.05, 9.8]` | `24` rows (`1.0%`: `7` below `[1.00, 1.04]`, `17` above `[9.81, 10.14]`) | Retain unclipped; avoid hard-coded clamping |
| 5 | ~78% categorical dominance | `Southeast`, `Monday`, `Enterprise` `~78%`; `Intermodal` `4.79%` (`115`) | Slice-mandatory evaluation beyond aggregate MAE |
| 6 | Sparse 6×6 lane matrix | `25/36` pairs `< 10`; `Northeast -> Midwest` `0` train / `3` valid | Separate origin/dest effects + empirical-Bayes shrinkage |
| 7 | Stale geocoding & dual routers | `same_market` median `1,420.5` vs `cross` `1,523.5` (max `2,849`); `±15–20` mi | No exact-distance joins; no `same_market` short-haul assumptions |
| 8 | Urgent regime (`< 2.0h`) scarce | `15` loads total (`12` train / `3` valid); `min = $2.43/mi`; wide CI | Pre-committed urgent escalation rule + repeated stratified CV |
| 9 | Weak marginal quote-time signal | Only `hours_to_pickup` (`rho = -0.0576`, `p = 0.017`) distinguishes from noise | Test nonlinear/interaction structure in M2; suspect leakage on sudden leaps |

### 10.2 Five Concrete Open Questions for Mentor Sign-Off
1. **Timing of `carrier_bids_received`:** Is any bid count or historical lane bid proxy available *before* load posting, or is `carrier_bids_received` strictly post-posting (confirming permanent exclusion)?
2. **Documented Target Range vs. Observed Extremes:** Are the `24` bookings in `[1.00, 1.04]` and `[9.81, 10.14] USD/mile` legitimate edge contracts (confirming unclipped retention), or is `DATA_DICTIONARY.md` (`1.05–9.8`) a stale bound?
3. **Upstream Default Hypothesis (`~78%` Dominance):** Do the `~78%` shares for `Southeast`, `Monday`, and `Enterprise` represent genuine customer concentration, or upstream API/ETL default fallbacks when fields fail to populate?
4. **Urgent (`< 2.0h`) Sample Size & Production Refusal Rule:** Can additional `< 2.0h` urgent loads be extracted from historical logs, and should production **hard-refuse** automated quotes when `hours_to_pickup < 2.0` (`0.62%` of volume) or `hours_to_pickup` is missing (`8.04%`)?
5. **Granular Timestamps & Routing Keys:** Do upstream source systems retain posting timestamps (for temporal drift / time-based validation), shipper IDs, or origin/destination ZIP3 codes to resolve stale FMCSA market zones and `15–20` mile routing discrepancies?
