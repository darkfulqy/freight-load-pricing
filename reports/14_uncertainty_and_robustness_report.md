# Week 5 — Uncertainty Estimation & Robustness Testing Report

**Bottom Line for Simone (Product Manager):** Wrapping our Week 4 pricing model in a group-aware adaptive conformal layer gives pricing reps reliable 90% rate bands (`92.1%` actual coverage on held-out loads, sharpening advance-booked quotes by `24.6%` while raising `Intermodal` coverage from `80.0%` to `88.0%`), and pairing it with online recalibration plus a `6.5%` escalation rule protects quotes during sudden market spikes and extreme data-entry errors. A simpler bounded follow-up model (`w5_latent_rate`, detailed in [Report 16](16_latent_rate_model.md)) subsequently outperformed the MLP on both quotes and intervals and prevents negative extreme-input quotes by construction.

> **Follow-up Note:** `w5_latent_rate` ([Report 16](16_latent_rate_model.md)) now leads the Week 6 holdout shortlist (`Valid RMSE = $1.6687/mi`, `90% Winkler = 6.097`, `91.2%` coverage), with `w4_mlp_tuned` and `w5_ridge_recalibrated` benchmarked beside it. The conformal comparison, stress tests, and escalation tables below document the full Week 5 evaluation on `w4_mlp_tuned` and `w5_ridge_recalibrated`.

---

- **Project:** Freight Load Pricing — Quote-Time Rate Prediction (`USD/mile`)
- **Stage:** Week 5 · Robustness & Fairness — Task 5.2 (`Build: Uncertainty Estimation & Robustness Testing`)
- **Primary Model Evaluated:** **`w4_mlp_tuned`** (unmodified Week 4 promoted champion on corrected v2 data: Valid `RMSE = $1.6900/mi`, `R² = +0.5275`) alongside parsimonious challenger **`w5_ridge_recalibrated`** (`l2 = 0.10`, `48` params, Valid `RMSE = $1.6956/mi`, `Intermodal RMSE = $2.144/mi`)
- **Artifacts Saved Separately (Week 4 Artifacts Untouched):**
  - `artifacts/models/week5/w5_conformal_mlp_v1.json` (JSON round-trip max abs diff = `0.00e+00`)
  - `artifacts/models/week5/w5_conformal_ridge_v1.json` (JSON round-trip max abs diff = `0.00e+00`)
  - `artifacts/models/week5/w5_ridge_recalibrated_v1.json` (JSON round-trip max abs diff = `0.00e+00`)
  - `artifacts/models/week5/week5_comprehensive_summary.json`
- **Holdout Governance:** `freight_load_pricing_holdout.csv` remains sealed (`HoldoutSealedError`, `FREIGHT_UNSEAL_HOLDOUT` unset); all interval quantiles and residual-scale parameters are learned strictly inside `train (n = 1,920)` with out-of-fold scale honesty and evaluated once on untouched `valid (n = 480)`.

---

## 1. Pure-NumPy Calibrated Conformal Prediction Intervals

Because Task 5.1 proved `2.18x` heteroscedasticity across predicted rate quartiles (`P90 = $1.50/mi` on Advance loads vs. `$3.28/mi` on Spot) and elevated `Intermodal` variance (`RMSE = $2.215/mi`, `R² = +0.222`), we built and compared four distribution-free conformal wrappers in `src/uncertainty.py` using only NumPy and Pandas:

1. **`split_global` (Homoscedastic Split Conformal):** Constant half-width calibrated on the chronological last 20% of `train` (`n_cal = 384`).
2. **`cv_global` (Homoscedastic 5-Fold Cross-Conformal):** Constant half-width calibrated on all `n = 1,920` 5-fold stratified OOF residuals (`q_90 = $2.905/mi`, `q_80 = $2.309/mi`).
3. **`cv_adaptive` (Heteroscedastic Locally-Weighted Cross-Conformal):** Fits a regularized log-residual spread estimator $\hat{\sigma}(x)$ strictly out-of-fold (`l2 = 5.0`, using quote-time signals: predicted rate, `Intermodal`, lead-time regime, missingness count, distance, sparse-lane indicator) and calibrates normalized conformity scores $s_i = |y_i - \hat{y}_i| / \hat{\sigma}_{-k}(x_i)$.
4. **`cv_mondrian_adaptive` (Mondrian Group-Conditional + Adaptive Cross-Conformal — Recommended):** Combines $\hat{\sigma}(x)$ with separate exact finite-sample conformal quantiles $q_{1-\alpha, g}$ across four quote-time risk strata (`intermodal` `n=90`, `spot_or_missing_lt` `n=641`, `standard_truckload` `n=698`, `advance_truckload` `n=491`), guaranteeing valid coverage on thin, volatile `Intermodal` loads without inflating truckload intervals.

### 1.1 Empirical Coverage & Sharpness Results (80% & 90% Nominal Targets)

**A. Promoted Champion (`w4_mlp_tuned`) on Untouched Held-Out Valid (`n = 480`, `Intermodal n = 25`):**

| Conformal Method | 80% Cov (`Width`) | 90% Cov (`Width`) | `Intermodal` 90% Cov (`Width`) | Sparse Lanes 90% Cov (`Width`) | Spot `<48h` 90% Cov (`Width`) | Advance `>=120h` 90% Cov (`Width`) | 90% Winkler Score (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `split_global` | `81.2% ($4.27)` | `90.4% ($5.37)` | **`80.0% ($5.47)`** | `88.2% ($5.46)` | `85.2% ($5.52)` | `97.6% ($5.05)` | `6.61` |
| `cv_global` | `85.0% ($4.58)` | `91.5% ($5.63)` | **`80.0% ($5.74)`** | `88.2% ($5.72)` | `88.1% ($5.81)` | `97.6% ($5.25)` | `6.60` |
| `cv_adaptive` | `84.8% ($4.48)` | `91.5% ($5.54)` | `80.0% ($5.71)` | `88.2% ($5.67)` | `87.4% ($5.83)` | `97.6% ($4.97)` | `6.54` |
| **`cv_mondrian_adaptive` ★** | **`83.5% ($4.42)`** | **`92.1% ($5.45)`** | **`88.0% ($6.80)`** | `85.3% ($5.50)` | **`92.6% ($6.27)`** | **`93.5% ($3.96)`** | **`6.35`** |

**B. High-Power Confirmation on Train Stratified 5-Fold OOF (`n = 1,920`, `Intermodal n = 90`):**

| Conformal Method | Overall 90% Cov (`Width`) | `Intermodal (n=90)` 90% Cov (`Width`) | Non-Intermodal 90% Cov | 90% Winkler Score (↓) |
| :--- | :---: | :---: | :---: | :---: |
| `cv_global` | `90.2% ($5.64)` | **`83.3% ($5.76)`** *(-6.7pp deficit)* | `90.5%` | `7.03` |
| `cv_adaptive` | `90.3% ($5.54)` | `81.1% ($5.73)` *(-8.9pp deficit)* | `90.8%` | `6.94` |
| **`cv_mondrian_adaptive` ★** | **`90.2% ($5.42)`** | **`90.0% ($6.75)`** *(calibrated on these groups)* | **`90.2%`** | **`6.86`** |

**C. Parsimonious Challenger (`w5_ridge_recalibrated`, 48 params) on Valid (`n = 480`):**
- `cv_mondrian_adaptive` achieves **`82.5%` Cov80 (`$4.38`)**, **`92.3%` Cov90 (`$5.50`)**, **`96.0%` `Intermodal` Cov90 (`$6.95`)** (vs. `84.0%` under `cv_global`), **`$3.92` Advance width**, and the lowest overall **90% Winkler Score of `6.30`** — proving that calibrated Mondrian Adaptive intervals generalize cleanly across model families.

**Key Uncertainty Takeaway:** `cv_mondrian_adaptive` improves on constant-width conformal intervals in most segments (sparse lanes are the exception: coverage falls from `88.2%` to `85.3%`, `n = 34`): it reduces `Intermodal` under-coverage (`83.3% -> 90.0%` OOF; `80.0% -> 88.0%` Valid), narrows overall 90% intervals (`$5.63 -> $5.45`), cuts bloated Advance-booking bands by **`24.6%`** (`$5.25 -> $3.96`), and wins overall Winkler Score (`6.35` vs. `6.60–6.61`).

![Adaptive vs Global 90% Conformal Intervals and Segment Coverage Parity](figures/w5_02_conformal_intervals_and_coverage.png)

---

## 2. Five-Scenario OOD & Market-Spike Robustness Stress Tests

All five stress scenarios were executed on `valid (n = 480)` via `src/robustness.py` comparing `w4_mlp_tuned`, `w5_ridge_recalibrated`, and `w2_gbdt_default`:

### Scenario 1 — Unseen Lanes & Cold-Start Categories (`PASS`)
- Replacing every origin/destination market and shipper tier with unseen values (`"Alaska_Unseen"`, `"Canada_East_Unseen"`, `"Enterprise_Platinum_Unseen"`) produced **zero NaNs/crashes** across all models; `w4_mlp_tuned` shifted by `mean |Δŷ| = $0.215/mi` (`RMSE = $1.714/mi`, Mondrian 90% coverage **`92.9%`**). Even when `equipment_type` was simultaneously replaced with `"Tanker_Unseen"`, all predictions remained finite and well-calibrated (`mean |Δŷ| = $0.275/mi`, `RMSE = $1.724/mi`, `Cov90 = 92.3%`).

### Scenario 2 — Progressive Missingness Corruption & Zero-Fill Guard Proof (`PASS WITH EXPECTED SIGNAL LOSS`)

| Missingness Corruption Scenario (`valid n = 480`) | Point RMSE (`Δ vs Base`) | Point `R²` | Mondrian Cov90 (`Width`) | Global Cov90 (`Width`) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (observed missingness) | `$1.690 (+0.000)` | `+0.527` | `92.1% ($5.45)` | `91.5% ($5.63)` |
| Drop `origin_market` + `destination_market` (100% NaN) | `$1.727 (+0.037)` | `+0.506` | **`92.1% ($5.53)`** | `92.5% ($5.71)` |
| Drop `lane_distance_miles` (100% NaN) | `$1.921 (+0.231)` | `+0.389` | `87.5% ($5.47)` | `86.7% ($5.65)` |
| Drop `hours_to_pickup` (100% NaN) | `$2.336 (+0.646)` | `+0.097` | **`81.5% ($6.17)`** | `77.5% ($5.78)` |
| Drop `hours_to_pickup` + `lane_distance_miles` | `$2.504 (+0.814)` | `-0.037` | **`81.0% ($6.19)`** | `78.1% ($5.81)` |
| Drop 4 quote columns (`hours + dist + markets`) | `$2.470 (+0.780)` | `-0.010` | **`82.3% ($6.25)`** | `76.5% ($5.81)` |

- **Zero-Fill Prohibition Proof:** Masking `hours_to_pickup` to `NaN` on all `124` Advance (`>=120h`) valid loads shifts mean prediction from `$2.59/mi` to `$4.09/mi` (matching the empirical Standard average), whereas naive `0.0` imputation spikes predictions to **`$7.90/mi`** — our missingness architecture prevents a **`+$3.81/mi` catastrophic quoting failure**!
- **Adaptive Width Response:** When `hours_to_pickup` disappears, Mondrian Adaptive automatically widens intervals from `$5.45` to `$6.17–$6.25/mi`, retaining `+4.0 to +5.8pp` higher 90% coverage than constant-width Global Conformal (`82.3%` vs. `76.5%`). Because losing both `hours_to_pickup` and `lane_distance_miles` collapses `R²` below `0`, any quote missing **both** core numerical fields must be hard-escalated.

### Scenario 3 — Extreme Numerical OOD Tails: Real Extrapolation Failure Caught! (`ACTIONABLE FINDING`)

| Synthetic OOD Stress Probe | `w4_mlp_tuned` Pred | `w5_ridge_recalibrated` Pred | `w2_gbdt_default` Pred | MLP Mondrian 90% Band |
| :--- | :---: | :---: | :---: | :---: |
| Nominal Standard Load (`72h, 1400mi, 30k lbs`) | `$4.40` | `$4.41` | `$4.47` | `[$1.51, $7.28]` (`W=$5.77`) |
| Extreme Urgent (`0.1h`) | `$7.87` | `$7.60` | `$6.39` | `[$4.90, $10.85]` (`W=$5.94`) |
| **Extreme Advance (`1,000h`, ~6x max train)** | **`-$10.04 [!OOB]`** | **`-$14.71 [!OOB]`** | **`$2.10` (Safe)** | `[$0.00, $0.00]` *(clipped)* |
| Ultra-Short Haul (`10 mi`) | `$6.12` | `$5.89` | `$8.06` | `[$3.11, $9.14]` (`W=$6.03`) |
| **Transcontinental OOD (`6,000 mi`)** | `$0.29` | **`-$0.50 [!OOB]`** | **`$2.87` (Safe)** | `[$0.00, $2.26]` |
| Extreme Overweight (`120,000 lbs`) | `$3.88` | `$4.18` | `$5.00` | `[$1.04, $6.72]` |
| Corrupted Negative Hours (`-10h`) | `$8.06` | `$7.80` | `$6.39` | `[$5.13, $11.00]` |
| Joint Worst-Case (`0.1h, 10mi, Intermodal`) | `$9.33` | `$9.19` | `$8.82` | `[$6.23, $12.44]` (`W=$6.20`) |

- **Two Genuine Engineering Catches:**
  1. **Unbounded Linear/SiLU Extrapolation:** Both `w4_mlp_tuned` (`-$10.04/mi`) and `w5_ridge_recalibrated` (`-$14.71/mi`) extrapolate into physically impossible negative rates at `1,000h`, whereas tree-based `w2_gbdt_default` stays safely bounded (`$2.10/mi`).
  2. **Interval Inversion Bug Fixed:** During initial testing, `lower = max(0.0, y_pred - hw)` paired with unclipped `upper = y_pred + hw` produced an inverted negative-width band at `-$10.04/mi`; we immediately hardened `ConformalIntervalCalibrator.predict_interval()` to enforce `upper = max(lower, y_pred + hw)` and added a unit test verifying monotonicity under extreme OOD inputs.
- **Required Serving Guardrail:** Enforce hard quote-time input domain checks (`hours_to_pickup in [2, 240]h`, `lane_distance_miles in [50, 3000] mi`, `load_weight_lbs in [2000, 60000] lbs`); route any out-of-range payload to the pricing desk (or tree fallback).

### Scenario 4 — Market Spikes & Covariate Shift + Online ACI Recovery (`PASS WITH ONLINE ACI`)

| Market Shock Scenario (`valid` chronological stream, `n = 480`) | Point RMSE (`Bias`) | Static Conformal Cov90 (`Width`) | Online ACI Cov90 Overall (`Late Stabilized`) | Online ACI Mean Width |
| :--- | :---: | :---: | :---: | :---: |
| **Shock A:** `+25%` Spot Surge (`hours < 48h`) | `$2.07 (-$0.40)` | **`83.3%`** *(-6.7pp collapse)* (`$5.54`) | **`90.0%` (`90.4%` late)** | `$6.70` |
| **Shock B:** `+$1.20/mi` Uniform Fuel/Capacity Shock | `$2.05 (-$1.16)` | **`81.7%`** *(-8.3pp collapse)* (`$5.54`) | **`89.6%` (`90.0%` late)** | `$6.67` |
| **Shock C:** `3x` Volume Shift to Spot & `Intermodal` (no concept drift) | `$1.91` | Global: `87.9%` (`$5.70`) | **Mondrian Adaptive: `88.8%`** (`$5.79`) | `$5.79` |

Static conformal intervals rely on exchangeability and drop to `81.7%–83.3%` during active rate shocks. Enabling **Online Adaptive Conformal Inference (ACI, `gamma = 0.05`, rolling `120`-load window)** in `src/uncertainty.py` automatically widens intervals as misses accumulate and restores exact **`90.0%–90.4%`** coverage in the second half of the shock stream without retraining the base model.

### Scenario 5 — Realistic Quote-Input Jitter Stability (`PASS — SMOOTH MODELS WIN`)
- Injecting `±5%` weight/distance jitter and `±1h` lead-time jitter exposes the exact complementary trade-off to Scenario 3:
  - **`w4_mlp_tuned`:** mean `|Δŷ| = $0.0417/mi`, P95 `$0.112`, max `$0.370` (`RMSE 1.690 -> 1.693`).
  - **`w5_ridge_recalibrated`:** mean `|Δŷ| = $0.0411/mi`, P95 `$0.118`, max **`$0.268`** (`RMSE 1.696 -> 1.698`).
  - **`w2_gbdt_default`:** mean `|Δŷ| = $0.1479/mi` (`3.5x` noisier), P95 `$0.625`, **max `$2.362/mi`** due to discontinuous tree threshold jumps.

![Missingness Stress Degradation and Online ACI Market-Spike Recovery](figures/w5_03_robustness_stress_tests.png)

---

## 3. Tiered Escalation & Selective Automation Policy (`valid n = 480`)

| Escalation Policy Tier | Escalated (`n`, %) | Auto Coverage | Auto-Quoted RMSE (`R²`) | Auto 90% Cov | Escalated Load RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 0:** No Escalation (100% Auto) | `0 (0.0%)` | `100.0%` | `$1.690 (+0.527)` | `92.1%` | `--` |
| **Tier 1:** Hard Guardrail (`<2h` or `>=3` missing) | `7 (1.5%)` | `98.5%` | `$1.690 (+0.530)` | `92.0%` | `$1.720` |
| **Tier 2 (Recommended):** Tier 1 + **`Intermodal`** Review | **`31 (6.5%)`** | **`93.5%`** | **`$1.655 (+0.546)`** | **`92.2%`** | **`$2.135`** |
| **Tier 3a:** Tier 2 + 90% Width `> $6.5/mi` | `37 (7.7%)` | `92.3%` | `$1.652 (+0.549)` | `92.1%` | `$2.092` |
| **Tier 3b:** Tier 2 + 90% Width `> $6.0/mi` | `196 (40.8%)` | `59.2%` | `$1.455 (+0.434)` | `93.3%` | `$1.982` |

**Deployment Recommendation:** Ship **Tier 2** escalation (`6.5%` of volume: `<2h` urgent, `>=3` missing or dual-core missing, out-of-range OOD inputs, and `Intermodal`), hard input range bounds, and Online ACI monitoring. For `w4_mlp_tuned + w5_conformal_mlp_v1.json`, Tier 2 isolates the `$2.135/mi` high-error tail while delivering `$1.655/mi` RMSE (`R² = +0.546`) and `92.2%` 90% interval coverage across `93.5%` of loads. Following the post-build analysis in [Report 16](16_latent_rate_model.md), promote the 5-parameter bounded **`w5_latent_rate`** (`Valid RMSE = $1.6687/mi`, `90% Winkler = 6.097`, bounded against negative OOD extrapolation by construction) as the lead candidate for Week 6 final holdout evaluation alongside `w4_mlp_tuned`, `w5_ridge_recalibrated`, and the Naive Mean/Median baselines.
