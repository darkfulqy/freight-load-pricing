# Week 3 Task 1 — Feature Engineering Scoping & Prioritized Backlog

**Project:** Freight Load Pricing (Pre-Posting Rate Prediction)  
**Target & Primary Metrics:** `agreed_rate_per_mile` (`USD/mile`, net of platform fee); Primary metric: **RMSE (`USD/mile`)** on chronological **5-Split Expanding-Window CV** (ordered by explicit numeric `load_id`), evaluated jointly with **MAE (`USD/mile`)**, **P90 `|Error|` (`USD/mile`)**, **Signed Bias (`USD/mile`)**, and **$R^2$**.  
**Data Governance:** All scoping diagnostics are computed strictly on the training split (`n = 1,921`, `SEED = 42`). The validation split (`n = 479`) is untouched during scoping, and the Week 4 holdout (`freight_load_pricing_holdout.csv`) remains sealed (`HoldoutSealedError`).

---

## 1. Executive Summary & Pre-Week-3 Calibration

Week 2 established that a pure-NumPy Batch Gradient Descent Ridge model on the 8 raw quote-time features (`39` encoded columns) beats the Week 1 heuristic baseline on RMSE (`2.4542` vs `2.5187 USD/mile` on Expanding-Window CV; `2.4938` vs `2.5516` on validation) and P90 tail error (`3.7784` vs `4.2340` on validation), while default GBDT (`100` trees, `max_depth=3`) severely overfits noise (`+0.2819 USD/mile` train-to-valid gap; best validation RMSE at iteration `1`).

Before engineering Week 3 features, we explicitly close four calibration items raised in the Week 2 mentor review and code review:

1. **What Near-Zero $R^2$ Means for Production Trust:** All leak-free Week 2 models sit near $R^2 \approx 0.000\text{–}0.004$. Economically, this means the 8 quote-time fields currently available in the quoting API explain **less than 1% of total spot-rate variance**; roughly 99%+ of rate variance is driven by unobserved market-side shocks (real-time truck-to-load capacity, carrier lane pricing history, fuel surcharges, contract vs spot tier, and calendar seasonality). Consequently, **no model built solely on the current 8 columns is trustworthy for autonomous pricing**. Until upstream data enrichment lifts held-out $R^2 \ge 0.25$, any Week 3 model must deploy strictly in **shadow or pricing-desk-assisted mode** with mandatory escalation guardrails (`hours_to_pickup < 2.0h` or `>= 3` missing quote-time features).
2. **Concrete Multi-Metric "Beats Baseline" & Complexity Gates:**
   - **Beats Heuristic Baseline:** Must simultaneously achieve (a) statistically significant lower RMSE on Primary Expanding-Window CV (`95%` paired bootstrap CI strictly `< 0`), (b) lower P90 tail error (`>= 0.20 USD/mile` improvement), (c) near-zero mean signed bias (`|Bias| <= 0.10 USD/mile`), and (d) zero regression in safe unseen-category / missing-value handling.
   - **Complexity Gate (Nonlinear Models vs Linear Ridge):** A tree ensemble (e.g., Regularized GBDT) must beat Enriched GD Ridge by **at least `0.05 USD/mile` RMSE** on Primary Expanding-Window CV with a paired bootstrap `95%` CI entirely below zero to justify replacing a transparent linear artifact with trees.
3. **Evaluation Policy for the `< 2.0h` Urgent Regime (`n = 12` train, `n = 3` valid):** Because `valid` contains only `n = 3` urgent rows (too small for statistically reliable inference), urgent-slice performance in Week 3 is evaluated primarily via **pooled 5-fold Stratified OOF predictions (`n = 12`)** alongside explicit sample-size disclaimers on `valid (n = 3)` and retention of the mandatory **pricing-desk escalation rule** for all `< 2.0h` quotes.
4. **Promotion of Expanding-Window CV to Primary Selection Track:** Addressing Week 2 Code Review Finding #1, we audited **feature-space covariate drift** across 5 chronological numeric `load_id` blocks (`src/cv.py::feature_drift_diagnostics`). Even though target lag autocorrelation is stationary (`max |ACF| = 0.0235 < 0.0447` Bartlett band), quote-time covariates shift across `load_id` blocks:
   - `day_of_week_posted` (`Monday` share): `9.03 pp` range across blocks (`chi2 = 31.54`, `df = 28`, block-1 vs block-5 TVD `= 0.072`).
   - `equipment_type` (`Reefer` share): `8.85 pp` range (`21.6%` -> `29.9%`, `chi2 = 26.00`, `df = 16`, TVD `= 0.084`).
   - `destination_market` (`Southeast` share): `5.79 pp` range (`75.6%` -> `69.8%`, TVD `= 0.068`).
   - Numeric shifts: `lane_distance_miles` (`0.165 SD`), `hours_to_pickup` (`0.157 SD`), `load_weight_lbs` (`0.153 SD`).
   - Therefore, **5-Split Expanding-Window CV ordered by explicitly parsed numeric `load_id`** (fixing Code Review Finding #3) is promoted to **PRIMARY** selection track (with `gap = 10` purge sensitivity), while 5-fold Stratified CV remains our rare-slice (`urgent < 2h`) diagnostic.

---

## 2. Error-Analysis Hypotheses Mapped to Candidate Features

Week 2 error analysis (`reports/06_error_analysis_initial_models.md`) isolated three structural failure modes that directly generate our Week 3 hypotheses:

| Week 2 Failure Mode | Empirical Clue on Train (`n = 1,921`) | Resulting Feature Hypotheses |
|---|---|---|
| **1. Lead-time nonlinearity & urgent/spot step changes** | `hours_to_pickup` is the single strongest quote-time predictor: `hours < 48h` (`n = 532`) averages `$4.519/mi` vs `$4.160/mi` for `>= 48h` (`+$0.359/mi` lift); `log1p(hours)` correlates `-0.0599` vs linear `-0.0570`; best single tree split occurs at `32.33h`. | `log1p_hours_to_pickup`, `inv_hours_plus2 = 1/(h+2)`, and zero-fill-safe threshold indicators (`<2h`, `<12h`, `<24h`, `<48h`) that evaluate `0` when missing. |
| **2. Quote-enrichment failures & sparse-lane uncertainty** | Mean rate rises monotonically with missing quote-time fields (`0 missing: $4.231/mi`, `1: $4.297`, `2: $4.386`, `3: $5.265`); `origin_market` missing (`n = 132`) averages `$4.543/mi`; `Southeast` holds `~73%` of all traffic while 34 of 47 lanes have `< 10` loads. | `missing_feature_count`, `any_market_missing`; fold-fit market outbound/inbound ratio proxy (`origin_ob_ib_ratio`, `dest_ob_ib_ratio`, `net_market_imbalance`, `lane_log_volume`); strictly causal past-only Empirical-Bayes lane rate (`lane_eb_rate_m50`). |
| **3. High-volatility slices (`Intermodal`, surge tail `>= $7/mi`, routing jitter)** | `Intermodal` (`n = 87` train, `std = 2.752`, `valid n = 28` actual mean `$4.910/mi`) is systematically under-quoted; dual routing engines introduce `15–20 mi` jitter on `lane_distance_miles`; surge tail `>= $7/mi` is unexplained by static load specs. | Coarse haul buckets (`<500`, `500–1200`, `>=1200 mi`), `log1p_lane_distance`, `weight_per_mile`, `spot48 x equipment` interactions; **plus upstream data requests** for real-time lane truck-to-load ratio, lagged carrier acceptance rates, and rail/drayage surcharges. |

---

## 3. Data Availability Audit (Including Brief Examples)

A disciplined scoping pass must distinguish between features that can be built safely from the existing 8 quote-time columns, rough proxies with structural limitations, unavailable signals requiring data engineering, and leaky columns that must stay banned:

- **Lane Supply-Demand Ratios (Named in Brief):**
  - *True Real-Time Lane Truck-to-Load Ratio:* **UNAVAILABLE** in the current export. Requires joining brokerage capacity feeds / active available-carrier counts per market-day prior to quote time.
  - *Historical Market Headhaul/Backhaul Volume Ratio Proxy:* **PROXY AVAILABLE NOW.** Computable strictly inside each training fold from `origin_market` outbound load counts divided by `destination_market` inbound load counts (Laplace-smoothed, `prior = 5`). *Caveat:* `Southeast` comprises `~73%` of both origins (`1,404/1,921`) and destinations (`1,382/1,921`), leaving minor markets with only `69–94` loads, so this proxy may carry high sampling variance relative to true spot capacity.
- **Carrier Historical Acceptance Rates (Named in Brief):**
  - *Historical Lagged Carrier Acceptance Rate:* **UNAVAILABLE** in the current export. There is no `carrier_id`, no carrier-level quote/acceptance event history, and no posting timestamp to lag historical acceptance rates before quote time. Requires an upstream Data Engineering join to the carrier bid management service using strictly lagged (`< quote_timestamp`) rolling 30-day lane-equipment acceptance rates.
  - *Explicit Anti-Leakage Warning:* `carrier_bids_received` is **NOT** a substitute for carrier historical acceptance rate — it counts bids accumulated *after* the current load is posted and remains **HARD-REJECTED**.
- **Post-Outcome Ledger Column (`finance_settlement_code`):** **REJECTED (Severe Target Leakage).** Populated only after settlement closes (`above_forecast` mean `$7.166/mi` vs `at_or_below_forecast` `$2.893/mi`, `eta^2 = 0.5795`). Hard-blocked by `validate_quote_features()`.

---

## 4. Prioritized Feature Engineering Backlog (14 Candidates)

| Priority | Feature / Group | Availability Status | Leakage Risk & Guardrail | Build Effort | Expected Impact Estimate (Primary Exp. CV) | Week 3 Action |
|---|---|---|---|---|---|---|
| **P1 (Build Now)** | **Lead-Time Nonlinearities (`lead_time`)**: `log1p_hours_to_pickup`, `inv_hours_plus2`, `is_urgent_lt_2h`, `is_tight_lt_12h`, `is_short_lt_24h`, `is_spot_lt_48h` | **Available Now** (derived from quote-time `hours_to_pickup`) | Low — strictly X-only; indicators forced `0` when `NaN` (no zero-fill) | Low (`< 0.5d`) | **Small–Moderate positive** (`-0.001` to `-0.003` RMSE; `-0.10` to `-0.20` urgent bias reduction) | **Build & Ablate** |
| **P2 (Build Now)** | **Quote Data Completeness (`quote_quality`)**: `missing_feature_count`, `any_market_missing` | **Available Now** (missingness across 8 quote-time cols) | Low — quote-time API payload completeness only | Low (`< 0.5d`) | **Small positive** (`-0.0001` to `-0.001` RMSE; captures geocoding job failures) | **Build & Ablate** |
| **P3 (Build & Audit)** | **Strictly Causal Expanding EB Lane Rate (`lane_eb_target`)**: `eng__lane_eb_rate_m50` | **Available Now** (requires `y_train` inside fold) | **High if naive** — must use strictly past-only numeric `load_id` expansion inside `fit_transform` + frozen map at inference; verify sign & label-shuffle | Medium (`1d`) | **Uncertain (`0.000` to `-0.002` RMSE)** — risk of shrinkage noise or sign inversion if between-lane SNR is near zero | **Build, Ablate & Sign-Audit** |
| **P4 (Build & Audit)** | **Market Supply-Demand Volume Proxy (`market_sd`)**: `origin_ob_ib_ratio`, `dest_ob_ib_ratio`, `net_market_imbalance`, `lane_log_volume`, `is_sparse_lane`, `is_same_market` | **Proxy Available Now** (fold-only volume counts; true capacity unavailable) | Medium — counts must be fit strictly inside each CV training fold | Medium (`0.5d`) | **Uncertain / Likely noisy** (`±0.001` RMSE) due to 73% Southeast dominance | **Build & Ablate (prune if hurts CV)** |
| **P5 (Build & Audit)** | **Routing-Jitter & Load Physics (`physical`)**: `log1p_lane_distance`, `weight_per_mile`, haul-band flags (`<500`, `500–1200`, `>=1200 mi`) | **Available Now** (quote-time distance & weight) | Low — strictly X-only; median-imputed inside fold | Low (`0.5d`) | **Negligible** (`±0.0005` RMSE) given weak univariate correlation (`|r| < 0.03`) | **Build & Ablate (prune if hurts CV)** |
| **P6 (Build & Audit)** | **Spot-Window × Equipment Interactions (`interactions`)**: `spot48_x_reefer`, `spot48_x_intermodal`, `spot48_x_flatbed` | **Available Now** (quote-time `hours_to_pickup` × `equipment_type`) | Low — strictly X-only; missing hours -> `0` | Low (`0.5d`) | **Small / Uncertain** (`±0.0005` RMSE); thin `Intermodal` cell (`n = 87`) risks variance | **Build & Ablate (prune if hurts CV)** |
| **P7 (Build & Audit)** | **Weekend Posting Flag (`weekend`)**: `is_weekend_post` (`Sat`/`Sun`) | **Available Now** (quote-time `day_of_week_posted`) | Low — strictly X-only | Low (`< 0.25d`) | **Negligible / Negative** (Saturday `$4.64` vs Sunday `$4.00` pull in opposite directions) | **Build & Ablate (prune if hurts CV)** |
| **P8 (Upstream DE — Tier 1)** | **Real-Time Lane Supply-Demand Ratio (Truck-to-Load Index)** | **Unavailable** — needs live brokerage capacity / load-board API feed joined at `quote_time` | Medium — must snapshot strictly at `quote_time` (no post-booking revision) | High (`2–3 wks` DE) | **Very High (`-0.20` to `-0.45` RMSE; `+0.10` to `+0.25 R^2`)** — directly attacks surge tail `>= $7/mi` | **Propose to DE / Platform** |
| **P9 (Upstream DE — Tier 1)** | **Lagged Carrier Historical Acceptance Rate (by Lane × Equipment, 30d rolling)** | **Unavailable** — no `carrier_id` or timestamped bid acceptance ledger in export | High — must lag strictly `< quote_time` (never use current load bids) | High (`2–3 wks` DE) | **High (`-0.15` to `-0.35` RMSE; `+0.08` to `+0.18 R^2`)** — captures carrier pricing power & tender rejection risk | **Propose to DE / Platform** |
| **P10 (Upstream DE — Tier 1)** | **True Posting Timestamp & Calendar Seasonality** (month, holiday, produce/Q4 peak) | **Unavailable** — only `load_id` sequence and `day_of_week_posted` exist | Low — known at quote creation | Low (`1 wk` DE) | **High (`-0.10` to `-0.25` RMSE)** — unlocks true time-based splits & seasonal regime pricing | **Propose to DE / Platform** |
| **P11 (Upstream DE — Tier 2)** | **Contract vs Spot Quote Flag & Shipper Historical Rate Tier** | **Unavailable** — `shipper_tier` only gives broad segment (`72% Enterprise`), no `shipper_id` or contract indicator | Medium — lag shipper history strictly `< quote_time` | Medium (`1–2 wks` DE) | **Moderate–High (`-0.10` to `-0.25` RMSE)** — separates stable contract quotes from volatile spot spikes | **Propose to DE / Platform** |
| **P12 (Upstream DE — Tier 2)** | **National/Regional Diesel Fuel Index & Intermodal Rail/Drayage Surcharge Flag** | **Unavailable** — external EIA diesel feed & port congestion telemetry missing | Low — published weekly prior to quote | Medium (`1–2 wks` DE) | **Moderate (`-0.05` to `-0.15` RMSE; directly targets `Intermodal` `-0.64` under-quoting bias)** | **Propose to DE / Platform** |
| **P13 (Blocked)** | **Current-Load Bid Count (`carrier_bids_received`)** | **Present in CSV — Rejected (Post-Posting Timing Leak)** | **Critical** — accumulates after quote is posted | N/A | Disqualified (even empirically `r = +0.0059` adds zero true quote-time signal) | **Hard-Blocked in Code** |
| **P14 (Blocked)** | **Settlement Status (`finance_settlement_code`)** | **Present in CSV — Rejected (Post-Outcome Target Leak)** | **Critical** — written after invoice settlement (`eta^2 = 0.5795`) | N/A | Disqualified (artificially inflates $R^2$ to `~0.56`, destroys real-world validity) | **Hard-Blocked in Code** |

---

## 5. Week 3 Execution & Pruning Discipline

To prevent overfitting in a low-SNR (`R^2 < 0.01`) tabular setting, Week 3 Task 2 & Task 3 will follow a strict three-stage protocol:
1. **Build all 7 available/proxy groups (`P1–P7`)** inside a modular, JSON-serializable `EngineeredFeaturePreprocessor` (`src/feature_engineering.py`) with hard whitelist enforcement and zero-fill protection.
2. **Prune ruthlessly on Primary Expanding-Window CV (`n = 1,921` train only):** Promote only feature groups that improve Expanding-Window CV RMSE/MAE **and** pass economic sign-consistency & permutation checks; drop noisy proxies (`market_sd`, `physical`, etc.) and any target encoding showing finite-sample sign inversion.
3. **Retrain three disciplined models** on the pruned engineered feature set — **Enriched Batch GD Ridge** (champion candidate), **Enriched Huber GD** (MAE-focused challenger), and **Regularized Shallow GBDT** (with L2 leaf regularization `reg_lambda` fixing Week 2's overfitting) — then run a **7-Gate Automated Leakage Audit** before locking the Week 3 checkpoint.
