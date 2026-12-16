# Week 5 — Edge-Case & Sparse-Lane Scoping (Corrected v2 Dataset)

**Bottom Line for Simone (Product Manager):** On the corrected rate export, our pricing model now cuts average quoting error by 31% compared to predicting the average market rate (RMSE `$1.69/mi` vs. `$2.46/mi`, `R² = +0.53`), making it strong enough to assist automated pricing on standard truckload freight (`Dry Van`, `Reefer`, `Flatbed`, `Step Deck`) while routing high-variance `Intermodal` loads (`RMSE $2.22–$2.26/mi`) and urgent `<2h` quotes to human pricing desks with calibrated uncertainty bands.

---

- **Project:** Freight Load Pricing — Quote-Time Rate Prediction (`USD/mile`)
- **Stage:** Week 5 · Robustness & Fairness — Task 5.1 (`Research: Edge-Case & Sparse-Lane Scoping`)
- **Dataset Verification:** Corrected v2 export confirmed (`freight_load_pricing_train.csv` MD5 `7d75089eedfb8f2a0028dc20d4ea62e9` $\neq$ corrupted v1 `bd93e62ba6e3bf89b8d582581e169824`; `2,400` rows, deterministic stratified 80/20 split `train = 1,920` / `valid = 480`, `SEED = 42`)
- **Governance & Isolation:** Week 6 capstone holdout (`freight_load_pricing_holdout.csv`) remains **programmatically sealed (`HoldoutSealedError`, `FREIGHT_UNSEAL_HOLDOUT` unset)**; all Week 1–4 artifacts in `artifacts/models/` remain untouched while v2 re-run and Week 5 artifacts are isolated under `artifacts/models/week5/`
- **Reproducibility CLI:** `.venv/bin/python -m src.evaluate_week5` (runtime: `20.25s` CPU; zero forbidden third-party ML libraries)

---

## 1. Honest Reversal of Week 4 Conclusions: Unmodified 10-Model Re-Run + Naive Baselines

Following Cathleen's direction, we re-ran our **exact unmodified Week 4 training and 10-model selection pipeline** on the corrected v2 export before adding any Week 5 components, applying the identical pre-registered promotion gates (`<= -0.015 USD/mile` for single trees, `<= -0.030 USD/mile` for high-complexity architectures, `P(better) >= 90%`, `P90 regression <= +0.020`) and `B = 2,000` paired bootstrap tests, and adding **Naive Mean** and **Naive Median** baselines.

**The corrected v2 export completely overturns our Week 4 conclusion.** On v1, all ten models plateaued around `RMSE ~ $2.45–$2.50/mi` (`R² = +0.0027`), none beat predicting the average rate, and we retained `w3_gd_ridge_enriched` purely on parsimony. On v2, real quote-time pricing signal emerges cleanly (`R² = +0.5275` on `valid n = 480`), and **`w4_mlp_tuned` (`mlp_02_h16_silu_wd050`, 785 parameters) wins programmatic promotion** (`PROMOTED_WEEK4_ADVANCED_ARCHITECTURE`) by clearing every pre-registered gate by almost 10x.

### 1.1 Unmodified Week 4 10-Model Re-Run + Naive Baselines & Diagnostic Recalibrated Ridge (`USD/mile`)

| Candidate Model | Exp-CV (`gap=0`) RMSE | Exp-CV (`gap=10`) RMSE | 5-Fold Strat RMSE | Held-Out Valid RMSE (`n=480`) | Valid MAE | Valid P90 | Valid `R²` | Valid `Intermodal` RMSE (`n=25`, Bias) | Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_median` *(added baseline)* | `2.5319` | `2.5351` | `2.5345` | `2.5260` | `2.0823` | `4.3410` | `-0.0556` | `2.532 (-0.11)` | `1` |
| `naive_mean` *(added baseline)* | `2.4505` | `2.4525` | `2.4678` | `2.4586` | `2.1049` | `3.7642` | `0.0000` | `2.572 (+0.47)` | `1` |
| `w3_gbdt_regularized` *(v1 d=1, n=15)* | `2.2366` | `2.2402` | `2.2536` | `2.2173` | `1.8825` | `3.3540` | `+0.1867` | `2.406 (+0.35)` | `45` |
| `w4_gbdt_tuned` *(v1 constrained grid)* | `2.0447` | `2.0448` | `2.0453` | `1.9752` | `1.6738` | `3.1369` | `+0.3545` | `2.215 (+0.31)` | `350` |
| `w3_gd_ridge_enriched` *(v1 l2=3.0)* | `2.0313` | `2.0338` | `2.0515` | `2.0337` | `1.7398` | `3.2003` | `+0.3157` | `2.320 (+0.38)` | `48` |
| `w3_huber_gd_enriched` *(v1 l2=2.0)* | `2.0306` | `2.0335` | `2.0406` | `2.0171` | `1.6816` | `3.4011` | `+0.3269` | `2.275 (+0.09)` | `48` |
| `w1_heuristic_baseline` | `1.9548` | `1.9576` | `1.9490` | `1.9081` | `1.5632` | `3.1814` | `+0.3977` | `2.225 (+0.15)` | `28` |
| `w2_gd_ridge` *(raw 39 feat, l2=1.0)* | `1.9231` | `1.9265` | `1.9398` | `1.9229` | `1.6415` | `3.0526` | `+0.3883` | `2.276 (+0.43)` | `40` |
| `w4_ridge_gbdt_hybrid` | `1.9009` | `1.9028` | `1.9157` | `1.8673` | `1.5856` | `3.0119` | `+0.4232` | `2.208 (+0.32)` | `250` |
| `w2_gbdt_default` *(d=3, n=100, l=1.0)* | `1.7779` | `1.7730` | `1.7943` | `1.7369` | `1.4017` | `2.8537` | `+0.5009` | `2.233 (+0.52)` | `1,440` |
| `w4_stacked_ensemble` *(98.3% MLP)* | `1.7553` | `1.7626` | `1.7623` | `1.6911` | `1.3842` | `2.6918` | `+0.5269` | `2.258 (+0.73)` | `1,236` |
| **`w4_mlp_tuned` ★ (Unmodified Winner)** | `1.7410` | `1.7479` | `1.7614` | **`1.6900`** | **`1.3817`** | **`2.6876`** | **`+0.5275`** | `2.261 (+0.74)` | `785` |
| `w5_ridge_recalibrated` *(diagnostic l2=0.1)* | **`1.7208`** | **`1.7246`** | **`1.7436`** | `1.6956` | `1.3982` | `2.7131` | `+0.5244` | **`2.144 (+0.42)`** | **`48`** |

### 1.2 Pre-Registered Gate Audit & Why Week 3/4 Tree and Ridge Baselines Lagged

- **Pre-Registered Promotion Gates (vs. `w3_gd_ridge_enriched`, `B = 2,000` bootstrap):**
  - **`w4_mlp_tuned`:** Exp-CV0 gain = **`+0.2902 USD/mile`** (gate `>= 0.030`), `P(better) = 100.0%` (`95% CI [-0.3404, -0.2382]`), P90 delta = `-0.3514`, Valid delta = **`-0.3437 [-0.4243, -0.2632]`** (`P = 100.0%`) $\rightarrow$ **PROMOTED**.
  - **`w4_stacked_ensemble`:** Exp-CV0 gain = `+0.2760` (`P = 100.0%`), Simplex meta-learner placed `98.3%` weight on `w4_mlp_tuned` $\rightarrow$ **PROMOTED (#2)**.
  - **`w4_ridge_gbdt_hybrid`:** Exp-CV0 gain = `+0.1304` (`P = 100.0%`) $\rightarrow$ **PROMOTED (#3)**.
  - **`w4_gbdt_tuned`:** Exp-CV0 gain = `-0.0134` (`P = 8.9%`) $\rightarrow$ **FAILED** (underfit due to v1-era grid cap `max_depth <= 2, reg_lambda >= 25`).
- **Paired Bootstrap vs. Baselines on Valid (`n = 480`):**
  - `w4_mlp_tuned` vs. `naive_mean`: **`-0.7685 USD/mile`** (`95% CI [-0.8887, -0.6478]`, `P = 100.0%`).
  - `w4_mlp_tuned` vs. `naive_median`: **`-0.8360 USD/mile`** (`95% CI [-0.9776, -0.6911]`, `P = 100.0%`).
  - `w4_mlp_tuned` vs. `w2_gbdt_default`: **`-0.0468 USD/mile`** (`95% CI [-0.0895, -0.0057]`, `P = 98.9%`).
- **Critical Diagnostic Insight (Hyperparameter Regime Shift):** Why did `w3_gd_ridge_enriched` (`2.0313`) underperform `w2_gd_ridge` (`1.9231`) and `w4_mlp_tuned` (`1.7410`)? Strictly because `WEEK3_RIDGE_PARAMS` froze heavy L2 shrinkage (`l2_reg = 3.0`) tuned for the zero-signal v1 export (just as `w3_gbdt_regularized` froze `depth = 1, n = 15, reg_lambda = 25`). Holding `l2_reg = 1.0` constant, the Week 3 engineered features immediately beat raw W2 Ridge (`1.8386` vs. `1.9231`). Recalibrating Ridge `l2_reg` strictly on `train` Exp-CV0 (`3.0 -> 0.10`) drops 48-parameter convex Ridge to **`Exp-CV0 = 1.7208`** (statistically beating `w4_mlp_tuned` on `train` OOF by `-0.0199 [-0.0340, -0.0062]`, `P = 99.75%`, while tying on `valid`: `1.6956` vs. `1.6900`, `P = 26.9%`, with zero MLP early-stopping double-dip and best `Intermodal` RMSE `2.144`). We therefore carry **both** `w4_mlp_tuned` (the unmodified Week 4 promoted champion) and `w5_ridge_recalibrated` (the 48-parameter parsimonious challenger) into Week 5 uncertainty and stress testing.

---

## 2. Lead-Time Hypothesis Verification & Leakage Gate Confirmation

### 2.1 Lead-Time Hypothesis: Strongly Confirmed

On the corrected v2 training set (`n = 1,920`), `hours_to_pickup` is by far the #1 quote-time predictor (**Spearman $\rho = -0.6469, p = 0.0005$**), followed by `lane_distance_miles` (**Spearman $\rho = -0.4075, p = 0.0005$**) and `equipment_type` ($\eta^2 = 0.0060, p = 0.0215$). Twenty-repeat grouped permutation importance confirms `lead_time_family (raw + eng)` at **`+0.4225 ± 0.0210 USD/mile`** (`>20σ`), over 4x larger than `lane_distance_miles` (`+0.1056 ± 0.0064 USD/mile`).

| Lead-Time Bucket (`train`, `n = 1,920`) | Count (`n`) | Mean Rate (`USD/mi`) | Median Rate (`USD/mi`) | Std Dev (`USD/mi`) | P90 Rate (`USD/mi`) | Operational Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `< 2h` (Urgent) | `12` | `$6.88` | `$6.69` | `$1.61` | `$8.77` | Severe scarcity; too thin (`n=12`) for autonomous quoting |
| `2–12h` (Tight) | `114` | `$7.06` | `$7.17` | `$1.93` | `$9.19` | Peak spot premium (`2.9x` advance rate) |
| `12–24h` (Short) | `126` | `$6.25` | `$6.48` | `$2.11` | `$9.08` | Steep short-notice surcharge |
| `24–48h` (Spot) | `275` | `$5.92` | `$5.89` | `$2.28` | `$8.99` | Highest residual dispersion (`SD = $2.28/mi`) |
| `48–120h` (Standard) | `731` | `$4.11` | `$3.72` | `$2.16` | `$7.31` | Core mid-range market |
| `>= 120h` (Advance) | `508` | `$2.40` | `$1.83` | `$1.51` | `$4.60` | Predictable contract/advance floor |
| **Missing `hours_to_pickup`** | `154` | **`$4.07`** | `$3.54` | `$2.14` | `$7.47` | **Matches Standard (`$4.11`), NOT Urgent (`$6.88`) — validates zero-fill ban** |

**Cross-Family Engineered Lead-Time Ablation (`train` Exp-CV0, `B = 2,000` paired bootstrap):**

| Model Family | No Lead-Time RMSE (`R²`) | Raw `hours_to_pickup` Only RMSE (`R²`) | Raw + Engineered Lead-Time RMSE (`R²`) | Raw vs. No-LT Δ (`P`) | Engineered vs. Raw Δ [95% CI] (`P`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge (`l2=0.1`)** | `2.2733 (+0.134)` | `1.7347 (+0.497)` | **`1.7207 (+0.505)`** | `-0.5376 (100.0%)` | **`-0.0139 [-0.0232, -0.0051] (99.9%)`** |
| **W4 Tabular MLP** | `2.2898 (+0.122)` | `1.7558 (+0.483)` | **`1.7410 (+0.493)`** | `-0.5342 (100.0%)` | **`-0.0140 [-0.0311, +0.0038] (94.1%)`** |
| **GBDT (`d=3, n=100`)** | `2.2972 (+0.116)` | `1.7423 (+0.492)` | `1.7418 (+0.492)` | `-0.5544 (100.0%)` | `-0.0003 [-0.0052, +0.0046] (56.2%)` |

The nonlinear lead-time transforms (`eng__log1p_hours_to_pickup`, `eng__inv_hours_plus2`, `eng__is_spot_lt_48h`) deliver statistically significant accuracy lift on both Ridge (`P = 99.9%`) and MLP (`P = 94.1%`), whereas CART trees are invariant to monotonic single-feature transforms. Separately, closing Week 4 Code Review Suggestion #5, dropping `day_of_week_posted` (the `77.9%` Monday anomaly) produces zero change (`-0.0003 USD/mile`, `P = 58.4%` in Ridge; `+0.0000`, `P = 49.1%` in MLP), confirming it neither helps nor significantly hurts regularized models.

![Corrected v2 Re-Run Benchmark and Lead-Time Empirical Cliff](figures/w5_01_v2_rerun_and_lead_time_proof.png)

### 2.2 Leakage Gates & Negative Controls Confirmed on v2

- **`finance_settlement_code` remains a severe post-outcome leak on v2 ($\eta^2 = 0.5913, p = 0.0005$)** and stays strictly excluded by `src/data.py` and `validate_quote_features`. `carrier_bids_received` (Spearman $\rho = -0.2886$, post-posting) also remains quarantined.
- **Automated 7-Gate Leakage Audit:** **`PASS (7/7 gates)`** across all repository modules including new Week 5 modules (`src/uncertainty.py`, `src/robustness.py`, `src/evaluate_week5.py`) under Gate 7 AST inspection.
- **Upgraded 20-Permutation Gate 5 Label-Shuffle Check** on promoted `w4_mlp_tuned`: `mean OOF R² = -0.00725`, `max OOF R² = -0.00020` (**`PASS`** — zero pipeline leakage).

---

## 3. High-Risk Edge-Case & Sparse-Lane Inventory (Train OOF `n = 1,920`)

All risk scoping below is computed strictly on 5-fold stratified out-of-fold predictions of `w4_mlp_tuned` on `train (n = 1,920)` — never tuning on `valid`:

### 3.1 Lane Sparsity & Geographic Concentration

- Out of `36` possible known `origin -> destination` market pairs, `35` appear in training (`1` unseen pair), but **volume is heavily concentrated**: `Southeast -> Southeast` alone accounts for **`59.4%` (`986 / 1,660` known-O-D loads)**, while **`24` of `35` observed O-D lanes are sparse (`<10` training loads, minimum `1` load)**.
- Including missing-market records, **`134` training loads (`7.0%`)** fall on sparse lanes (`<10` occurrences), showing modestly elevated error (`RMSE = $1.840/mi`, `R² = +0.439`, `Bias = -$0.211/mi`) relative to Core lanes (`>=200` loads: `RMSE = $1.763/mi`, `R² = +0.500`).

### 3.2 High-Risk Operational Segments & Heteroscedasticity Audit

| High-Risk Segment (`train` OOF, `n = 1,920`) | Count (`n`, Share) | Actual Mean | OOF RMSE | OOF MAE | OOF P90 `\|err\|` | OOF Bias | OOF `R²` | Primary Risk Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Intermodal` equipment** | `90 (4.7%)` | `$5.03` | **`$2.215`** | **`$1.847`** | **`$3.419`** | `-$0.002` | **`+0.222`** | Weaker lead-time coupling ($\rho = -0.454$ vs. `-0.62 to -0.69`), persistent high variance (`SD = $2.30–$2.57`) |
| **Spot (`<48h` lead time)** | `527 (27.4%)` | `$6.27` | `$2.010` | `$1.687` | `$3.158` | `-$0.038` | `+0.162` | Volatile spot-market capacity spikes |
| **Ultra-short haul (`<300 mi`)** | `152 (7.9%)` | `$5.85` | `$1.976` | `$1.661` | `$3.085` | `-$0.254` | `+0.337` | Minimum flat-charge economics inflate USD/mile variance |
| **Missing `hours_to_pickup`** | `154 (8.0%)` | `$4.07` | `$1.943` | `$1.587` | `$3.222` | `+$0.035` | `+0.172` | Primary predictor absent; reverts toward conditional average |
| **Missing `>=3` quote cols** | `15 (0.8%)` | `$3.81` | `$1.851` | `$1.585` | `$3.053` | `-$0.250` | `-0.041` | Severe information loss; already covered by Tier 1 escalation |
| **Sparse lanes (`<10` loads)** | `134 (7.0%)` | `$4.57` | `$1.840` | `$1.493` | `$3.031` | `-$0.211` | `+0.439` | Thin lane history & cold-start lane risk |
| **Urgent (`<2h` lead time)** | `12 (0.6%)` | `$6.88` | `$1.839` | `$1.464` | `$2.678` | `+$0.918` | `-0.417` | Underpowered (`n=12`); already covered by Tier 1 escalation |
| *Contrast: Advance (`>=120h`)* | *`508 (26.5%)`* | *`$2.40`* | *`$1.344`* | *`$0.981`* | *`$2.128`* | *`+$0.149`* | *`+0.204`* | *Low-variance contract floor* |

**Strong Heteroscedasticity Finding (`2.18x` P90 Error Spread):** Grouping `train` OOF residuals by predicted rate quartile reveals dramatic error heteroscedasticity:
- **Q1 (`pred <= $2.97/mi`, Advance):** residual SD = `$1.119/mi`, MAE = `$0.802/mi`, **P90 `|err|` = `$1.502/mi`**.
- **Q2 (`$2.97–$4.14/mi`):** residual SD = `$1.754/mi`, MAE = `$1.447/mi`, **P90 `|err|` = `$2.606/mi`**.
- **Q3 (`$4.14–$5.51/mi`):** residual SD = `$2.032/mi`, MAE = `$1.717/mi`, **P90 `|err|` = `$3.280/mi`**.
- **Q4 (`pred > $5.51/mi`, Spot):** residual SD = `$1.990/mi`, MAE = `$1.659/mi`, **P90 `|err|` = `$3.144/mi`**.

A naive constant-width prediction interval will therefore over-cover Advance loads by ~2x width while systematically under-covering `Intermodal` (`P90 = $3.42/mi`) and Spot (`P90 = $3.16/mi`) loads.

### 3.3 Why `Intermodal` Requires Uncertainty + Routing Rather Than a Separate Sub-Model

Addressing Week 4 Code Review Suggestion #4 directly on `train` 5-Fold Stratified OOF (`n_Intermodal = 90`), we tested two targeted point-prediction interventions against recalibrated Ridge (`Intermodal RMSE = $2.1873/mi, R² = +0.2412`):
1. **Explicit `Intermodal × (log1p_hours, distance)` + `hours × distance` interactions:** `Intermodal RMSE = $2.1884/mi` (`+0.0011`, no lift).
2. **Dedicated regularized `Intermodal` Ridge sub-model (`l2 = 1.0`):** `Intermodal RMSE = $2.3054/mi` (`+0.1181` **worse** due to `n = 72/fold` variance blowup, even though bias shrank to `+$0.020`).

This proves `Intermodal`'s `1.26x` higher error is driven by unmodeled rail/drayage variance (flat `$2.30–$2.57/mi` standard deviation even on `>=120h` advance loads where truckload drops to `$1.46/mi`), not a missed linear interaction.

---

## 4. Uncertainty Quantification & Fallback Plan (Executed in Task 5.2)

1. **Four-Tier Conformal Interval Benchmark (`src/uncertainty.py`):** Implement pure-NumPy **Global Split Conformal**, **5-Fold Cross-Conformal (CV+ Global)**, **Heteroscedastic Residual-Scale Adaptive Cross-Conformal**, and **Group-Conditional Mondrian Adaptive Cross-Conformal** (risk strata: `intermodal`, `spot_or_missing_lt`, `standard_truckload`, `advance_truckload`) calibrated strictly inside `train (n = 1,920)` at 80% and 90% nominal coverage, enforcing a physical `$0.00/mi` lower floor and interval monotonicity.
2. **Five-Scenario OOD & Market-Spike Stress Suite (`src/robustness.py`):** Test unseen lanes/categories, progressive missingness (verifying our zero-fill ban), extreme numerical OOD tails (auditing MLP vs. Ridge vs. GBDT extrapolation safety), `+25%` spot / `+$1.20/mi` fuel market shocks with **Online Adaptive Conformal Inference (ACI)** recovery, and realistic quote-jitter Lipschitz stability.
3. **Tiered Fallback & Pricing-Desk Escalation Policy:** Upgrade Week 3–4's Tier 1 hard guardrail (`hours_to_pickup < 2h` or `>=3` missing quote columns) to **Tier 2** by adding `equipment_type == "Intermodal"` (where `R² = 0.20–0.24 < 0.25`) plus quote-time domain range checks (`hours_to_pickup` and `lane_distance_miles` out of training bounds) to catch linear/MLP extrapolation failures.
