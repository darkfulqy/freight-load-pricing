# Week 2 Reflection: Error Analysis of Initial Models

**Project:** Freight Load Pricing — Pre-Posting (`quote-time`) Rate Prediction  
**Target:** `agreed_rate_per_mile` (`USD/mile`, net of platform fee)  
**Scope:** Task 3 (Reflect — Error Analysis — Initial Models)  
**Evaluation Split:** Week 1 validation set (`n = 479`, `SEED = 42`, untouched during fitting)  
**Reproduce:** `.venv/bin/python -m src.error_analysis` (computes all slice tables and regenerates the four figures under `reports/figures/`)

---

## 1. Executive Summary

Evaluating our two default gradient-descent models (`gd_ridge_v1.json` and `gbdt_v1.json`) against the Week 1 L1-anchored heuristic scorecard (`src/baseline.py`) across **lane**, **load type**, and **lead time** reveals a nuanced picture:

- **Where ML Already Wins:** Switching from the heuristic's median-anchored L1 offsets to L2-trained **GD Ridge** eliminates `99.5%` of systematic under-quoting bias (`-0.5128 -> -0.0023 USD/mile`), cuts overall `RMSE` from `2.5516` to `2.4938 USD/mile` (`-2.27%`), reduces `P90 |Error|` by `-0.4556 USD/mile` (`4.2340 -> 3.7784`), and improves RMSE on nearly every major lane, equipment, and lead-time slice.
- **Where Initial Models Fail Relative to the Baseline:** Neither default model improves overall `MAE` (`2.1347` GD Ridge and `2.1311` GBDT vs `2.1068` Heuristic), GD Ridge wins only `48.23%` of individual loads head-to-head against the heuristic, and **Default GBDT actively degrades accuracy** on sparse/missing slices due to severe boosting variance (`+0.2819 USD/mile` train-to-valid RMSE gap).

![Optimization Convergence and Boosting Overfitting](figures/w2_01_optimization_and_overfitting.png)

---

## 2. Error Slices Across Required Operational Axes (`valid`, `n = 479`)

### 2.1 Slice Axis 1 — Lane (Sparsity Tier, Lane Type, Markets & Distance)

Lane sparsity tiers are assigned strictly using **training-set** origin-destination counts (`n = 1,921`) to prevent validation peeking.

| Lane Sparsity Tier (`train` support) | `n` | Actual Mean (`USD/mi`) | Heur MAE | GD Ridge MAE | GBDT MAE | Heur RMSE | GD Ridge RMSE | GBDT RMSE | `ΔRMSE` (GBDT - Ridge) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `core_SE_to_SE` (`train n = 1,007`) | 249 | 4.157 | **2.067** | 2.109 | 2.089 | 2.501 | **2.454** | 2.476 | +0.022 |
| `moderate_train_ge_10` | 144 | 4.462 | **2.112** | 2.137 | 2.142 | 2.546 | **2.471** | 2.526 | +0.055 |
| `sparse_train_1_to_9` | 14 | 4.749 | 2.424 | 2.349 | **2.314** | 3.096 | 2.954 | **2.943** | -0.011 |
| `unseen_lane_train_0` (`NE -> MW`) | 3 | 4.533 | 2.082 | 1.993 | **1.844** | 2.337 | 2.276 | **2.192** | -0.084 |
| `missing_market` (`origin` or `dest` NaN) | 69 | 4.151 | **2.174** | 2.186 | 2.235 | 2.630 | **2.589** | 2.660 | **+0.071** |

Additional lane patterns:
- **Cross-Market vs Same-Market:** `cross_market` loads (`n = 156`, actual mean `$4.52`) incur consistently higher RMSE (`2.527` Ridge, `2.577` GBDT, `2.617` Heuristic) and persistent under-quoting bias (`-0.26` Ridge, `-0.78` Heuristic) than `same_market` (`n = 254`, RMSE `2.446` Ridge).
- **Thin Geographic Markets:** `destination_market = Mountain West` (`n = 15`) is the worst geographic market slice across all models (`RMSE = 2.990` Ridge / `3.105` GBDT / `3.276` Heuristic; bias `-0.98` Ridge / `-1.54` Heuristic), followed by `origin_market = Midwest` (`n = 23`, `RMSE = 2.797` Ridge) and `destination_market = Pacific Northwest` (`n = 25`, `RMSE = 2.871` Ridge). On `origin_market = Mountain West` (`n = 18`), both ML models underperform the heuristic on RMSE (`2.397` Ridge, `2.575` GBDT vs `2.307` Heuristic).
- **Distance Bands:** Short hauls `< 250 mi` (`n = 31`) show the lowest absolute error (`RMSE = 2.122` Heuristic vs `2.136` Ridge and `2.157` GBDT), where both L2 models over-quote by `+0.36` to `+0.45 USD/mile` relative to the heuristic (`-0.09`).

### 2.2 Slice Axis 2 — Load Type (`equipment_type`, Weight Quartiles & Shipper Tier)

| Load Type (`equipment_type`) | `n` | Actual Mean (`USD/mi`) | Heur MAE | GD Ridge MAE | GBDT MAE | Heur RMSE | GD Ridge RMSE | GBDT RMSE | `ΔMAE` (Ridge - Heur) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dry Van` | 104 | 4.129 | **2.017** | 2.059 | 2.082 | 2.455 | **2.427** | 2.472 | +0.042 |
| `Reefer` | 121 | 4.357 | 2.197 | 2.190 | **2.173** | 2.585 | **2.510** | 2.533 | -0.007 |
| `Flatbed` | 109 | 4.027 | **1.936** | 1.981 | 1.963 | 2.408 | **2.366** | 2.401 | +0.045 |
| `Step Deck` | 117 | 4.398 | **2.118** | 2.171 | 2.179 | 2.587 | **2.534** | 2.584 | +0.053 |
| **`Intermodal`** (`4.8%` share) | **28** | **4.876** | 2.670 | 2.621 | **2.584** | 3.092 | **2.946** | 2.974 | -0.049 |

Additional load-characteristic patterns:
- **`Intermodal` Outlier Variance:** Every model suffers `+0.50` to `+0.58 USD/mile` higher RMSE on `Intermodal` (`2.946` Ridge vs `2.366–2.534` across the four truckload trailer types), driven by thin training support (`n = 87`) and elevated intrinsic rate dispersion (`train std = 2.753`).
- **Weight & Shipper Slices:** Light loads `Q1 (< 12k lbs, n = 106)` carry the highest weight-quartile RMSE (`2.624` Ridge, `2.638` GBDT, `2.748` Heuristic). On `shipper_tier = Mid-Market` (`n = 43`), **Default GBDT suffers a sharp RMSE spike to `2.836` (`MAE = 2.503`)**, degrading by **`+0.192 USD/mile` RMSE and `+0.235 USD/mile` MAE** versus the heuristic (`2.644 / 2.268`).

### 2.3 Slice Axis 3 — Lead Time (`hours_to_pickup` Operational Regimes)

| Lead-Time Bucket (`hours_to_pickup`) | `n` | Actual Mean (`USD/mi`) | Heur MAE | GD Ridge MAE | GBDT MAE | Heur RMSE | GD Ridge RMSE | GBDT RMSE | `ΔMAE` (GBDT - Heur) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`urgent (< 2h)`** | **3** | **6.223** | 3.132 | 3.080 | **2.867** | 3.294 | 3.195 | **2.904** | -0.265 |
| `near_urgent (2-6h)` | 12 | 4.581 | 2.264 | 2.241 | **2.223** | **2.636** | 2.641 | 2.661 | -0.041 |
| `same_day (6-24h)` | 58 | 4.307 | 2.076 | 2.093 | **2.028** | 2.417 | 2.419 | **2.387** | -0.048 |
| `short (24-72h)` | 123 | 4.374 | 2.123 | **2.113** | 2.125 | 2.554 | **2.485** | 2.518 | +0.002 |
| `planned (>= 72h)` | 245 | 4.180 | **2.072** | 2.117 | 2.125 | 2.551 | **2.481** | 2.538 | +0.053 |
| **`unknown (NaN)`** | **38** | 4.287 | **2.197** | 2.270 | 2.261 | 2.647 | **2.602** | 2.668 | **+0.064** |

![Validation RMSE Across Lane Sparsity, Load Type, and Lead Time](figures/w2_03_error_slices_lane_load_leadtime.png)

### 2.4 Target-Regime Tail Compression (`agreed_rate_per_mile` Bands)

| Actual Rate Regime (`USD/mile`) | `n` (`% valid`) | Heur MAE | GD Ridge MAE | GBDT MAE | Heur Bias | GD Ridge Bias | GBDT Bias |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `low (< $2.50)` | 163 (34.0%) | **2.010** | 2.538 | 2.543 | +1.999 | **+2.538** | **+2.541** |
| `core ($2.50–$5.00)` | 145 (30.3%) | **0.690** | 0.766 | 0.737 | +0.056 | +0.573 | +0.556 |
| `elevated ($5.00–$7.00)` | 78 (16.3%) | 2.108 | 1.632 | **1.600** | -2.108 | -1.632 | -1.594 |
| **`surge (>= $7.00)`** | **93 (19.4%)** | 4.484 | **3.981** | 4.027 | -4.484 | **-3.981** | **-4.027** |

![Overall Metric Comparison and Right-Tail Compression](figures/w2_02_model_comparison_and_residuals.png)

---

## 3. Top Three Failure Modes Relative to the Baseline

![Failure Modes Deep Dive and Prediction Spread](figures/w2_04_failure_modes_deep_dive.png)

### Failure Mode 1: Loss-Function Misalignment on Low-Rate Freight (`< $2.50/mi`) Coupled with Severe Unobserved Right-Tail Surge Compression (`>= $7.00/mi`)

- **Quantitative Footprint:** On the `163` low-rate validation loads (`34.0%` of `valid`), **both GD Ridge (`MAE = 2.538`) and Default GBDT (`MAE = 2.543`) fail dramatically relative to the Week 1 Heuristic (`MAE = 2.010`) — a `+0.53 USD/mile` MAE regression** (`+0.50 USD/mile` RMSE degradation). This loss directly explains why GD Ridge loses to the heuristic on MAE across high-volume core slices (`core_SE_to_SE`: `+0.042`, `planned >= 72h`: `+0.045`, `Dry Van`: `+0.042`, `Flatbed`: `+0.045`, `Step Deck`: `+0.053`). Simultaneously, on `93` surge loads (`>= $7.00/mi`), all three models collapse near the global center (`GD Ridge` predictions span only `[$4.08, $4.46]`, `std = 0.081` vs actual `std = 2.501`), producing **`-3.98` to `-4.48 USD/mile` under-quoting errors** (e.g., `TR-01469`: `Southeast -> Southeast` Intermodal, `147.5h` lead time, actual `$9.92`, GD Ridge `$4.22`, GBDT `$4.18`; `TR-00790`: Step Deck, actual `$9.83`, GD Ridge `$4.19`, GBDT `$3.58`).
- **Root Cause:** Two compounding mechanisms: (1) Training with **MSE (L2) loss** pulls predictions upward from the target median (`$3.67`) to the target mean (`$4.27`) to hedge against squared penalties on the `19.4%` surge tail, which systematically over-quotes the `34.0%` low-rate bulk (`+$2.54/mi` bias); (2) As Week 1 proved via post-outcome `finance_settlement_code` (`eta^2 = 0.5795`), the bimodal `$6.50–$10.14` upper shoulder is governed primarily by **unobserved spot-market capacity shocks** absent from the 8 quote-time inputs.
- **Remediation (Week 3):** Train **Huber / L1-loss (MAE) linear & boosted models** and **log-target / quantile regression** to align directly with operational quote-acceptance economics (balancing MAE vs tail RMSE), and scope upstream market-tightness features (lane tender rejection rates, spot-market indices, seasonal posting calendar).

### Failure Mode 2: Default GBDT Variance Blow-Up & Continuous Split-Selection Overfitting on Missing/Moderate Slices

- **Quantitative Footprint:** Default GBDT (`100` trees, `lr = 0.1`, `max_depth = 3`, `min_samples_leaf = 1`) inflates prediction spread nearly `5x` over GD Ridge (`std = 0.396`, range `[$2.45, $5.78]` vs GD Ridge `std = 0.081`, range `[$4.08, $4.46]`) without genuine signal support, creating a **`+0.2819 USD/mile` train-to-valid RMSE gap** (`train R^2 = +0.1821 -> valid R^2 = -0.0264`; `5-fold CV R^2 = -0.0596`; `expanding-window CV R^2 = -0.0957`). Relative to BOTH the Heuristic and GD Ridge, GBDT specifically fails on:
  - **`missing_market` lanes (`n = 69`):** RMSE degrades to `2.660` (worse than Heuristic `2.630` and GD Ridge `2.589`); MAE degrades `+0.061` vs Heuristic (`2.235` vs `2.174`).
  - **`unknown (NaN)` lead time (`n = 38`):** RMSE degrades to `2.668` (vs Heuristic `2.647` and GD Ridge `2.602`); MAE degrades `+0.064` vs Heuristic.
  - **`Dry Van` (`n = 104`) and `Mid-Market` shippers (`n = 43`):** GBDT RMSE spikes to `2.472` (worse than Heuristic `2.455`) and `2.836` (`+0.192` worse than Heuristic `2.644`).
  - **Concrete Misfires:** On `TR-00123` (`Southeast -> Mountain West`, Dry Van, `152h`, actual `$6.68`), GBDT predicts `$2.45` (`+1.69 USD/mile` worse than GD Ridge's `$4.14`). On `TR-01075` (`Texas Gulf -> Southeast`, Intermodal, `unknown` lead time, actual `$1.84`), GBDT predicts `$5.70` (`+1.48 USD/mile` worse than GD Ridge's `$4.22`).
- **Root Cause:** Exact-split CART trees exhibit classic **high-cardinality split-selection bias**: `load_weight_lbs` (`~1,800` unique values, `r = -0.0111` noise) captures **`27.75%`** of GBDT total split gain, and `lane_distance_miles` captures `24.70%`. With `min_samples_leaf = 1` and `100` unpruned stages, trees carve tiny noisy pockets that invert out-of-sample whenever missingness indicators or sparse categories intersect with arbitrary weight/distance thresholds.
- **Remediation (Week 3):** Apply **early stopping on CV (`n_estimators ≈ 5–20` or `lr = 0.01–0.03`)**, stronger tree regularization (`max_depth = 1–2`, `min_samples_leaf = 25–50`, L2 leaf regularization `lambda`, row/column subsampling), and test dropping or coarse-binning pure-noise continuous weight/distance features.

### Failure Mode 3: Thin-Support, High-Volatility Operational Pockets Across Urgent Lead Time, Sparse Lanes, and Intermodal Freight

- **Quantitative Footprint:** Across all three required axes, absolute error remains operationally severe (`RMSE ≈ 2.90–3.29 USD/mile`, `~20%–30%` worse than core truckload freight) in three thin-support segments:
  1. **Lead Time — `urgent (< 2h)` (`n = 3` valid, `n = 12` train) & `near_urgent (2-6h)` (`n = 12` valid):** `urgent` posts the single highest RMSE of any slice (`3.195` GD Ridge, `2.904` GBDT, `3.294` Heuristic; `100%` mispriced `> $1.00/mi`), while `near_urgent (2-6h)` degrades slightly in RMSE for both ML models (`2.641` Ridge, `2.661` GBDT vs `2.636` Heuristic). GD Ridge's single linear weight on `hours_to_pickup` (`-0.0683`) cannot model a steep `< 6h` nonlinear surge cliff.
  2. **Lane — Sparse lanes (`train n = 1..9`, `n = 14` valid) & thin non-Southeast markets:** `sparse_train_1_to_9` hits `RMSE = 2.954` (Ridge) / `2.943` (GBDT) / `3.096` (Heuristic) — `+0.50 USD/mile` worse than `core_SE_to_SE` (`2.454`). Thin markets like `destination_market = Mountain West` (`RMSE = 2.990`, bias `-0.98`) and `origin_market = Midwest` (`RMSE = 2.797`, bias `-0.71`) show systematic under-quoting.
  3. **Load Type — `Intermodal` (`n = 28` valid, `n = 87` train):** Highest equipment RMSE across all models (`2.946` Ridge, `2.974` GBDT, `3.092` Heuristic; `MAE = 2.584–2.670`), driven by `+$0.60/mi` higher realized mean (`$4.88`) and wide variance (`train std = 2.753`).
- **Root Cause:** One-hot encoding treats every origin/destination and equipment level independently without hierarchical pooling across geographic corridors, while linear `hours_to_pickup` fails to represent nonlinear `log1p(hours)` / piecewise urgency transitions. In `urgent (< 2h)`, `n = 12` training loads is fundamentally below the sample size needed for reliable automated ML quoting.
- **Remediation (Week 3):**
  - Engineer **nonlinear lead-time features** (`log1p(hours_to_pickup)`, `is_near_urgent_lt_6h`, `is_urgent_lt_2h`) and **out-of-fold empirical-Bayes target-shrunk lane/equipment encodings** (strictly fit inside CV folds).
  - **Retain Week 1's upfront pricing-desk escalation policy** (`TrainedModelBundle.predict_with_escalation_flags()`): automatically route `urgent (< 2h)` loads and loads with `>= 3` missing quote features (`1.46%` of `valid`) to human dispatchers, and consider extending review alerts to `Intermodal` on sparse cross-market corridors until additional data is collected.

---

## 4. Week 3 Prioritized Iteration Plan

| Priority | Action | Target Failure Mode | Expected Diagnostic Outcome |
| :---: | :--- | :--- | :--- |
| **P1** | Benchmark **Huber & L1-loss (LAD)** regularized linear and boosted models alongside **log-target** regression | Failure Mode 1 (L2 low-rate over-quoting vs surge tail) | Recover Week 1 Heuristic's `MAE <= 2.10` while preserving GD Ridge's `RMSE <= 2.50` and low `P90` |
| **P2** | Regularize GBDT (`max_depth = 1–2`, `min_samples_leaf = 30–50`, `lr = 0.02`, CV early stopping, L2 leaf penalty) and test **Random Forest** | Failure Mode 2 (GBDT continuous-split overfitting) | Collapse GBDT train-valid RMSE gap from `+0.28` to `< 0.03` and beat constant mean on both CV tracks |
| **P3** | Add domain feature engineering (`log1p(hours_to_pickup)`, urgency indicators, `same_market` flag, OOF shrunk lane/equipment stats) | Failure Mode 3 (urgent nonlinearity & sparse corridors) | Test whether engineered features lift `R^2` materially above `+0.004` without adding variance |
| **P4** | Document **Data Enrichment Proposal** for stakeholders (posting timestamp, lane spot-index / tender rejection rate, ZIP-3 corridor key) | Failure Mode 1 (unobserved `~58%` surge variance) | Clearly separate modeling ceiling from missing quote-time observability before Week 4 holdout unsealing |
