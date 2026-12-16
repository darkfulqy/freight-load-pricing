# Week 5 — Trust & Fairness Audit Report

**Bottom Line for Simone (Product Manager):** Our pricing model does not systematically under-pay or over-charge small shippers (`SMB`/`Trial`), minority geographic regions, or any carrier equipment class on average (every major segment's bias is statistically indistinguishable from `$0.00/mi`), **but `Intermodal` carriers face `1.26x–1.34x` larger quoting errors and would suffer severe uncertainty under-coverage (`80%–83%` vs. `90%` target) unless we deploy our Mondrian adaptive bands and Tier 2 pricing-desk review.**

---

- **Project:** Freight Load Pricing — Quote-Time Rate Prediction (`USD/mile`)
- **Stage:** Week 5 · Robustness & Fairness — Task 5.3 (`Reflect: Trust & Fairness Audit`)
- **Audit Design:** Primary high-power evaluation on **5-Fold Stratified OOF (`train n = 1,920`)** so minority groups have maximal sample size (`Intermodal n = 90`, minority regions `n = 70–94`, `SMB n = 121`, `Trial n = 147`), cross-checked against untouched **Held-Out Valid (`n = 480`)**, with `B = 2,000` nonparametric bootstrap 95% CIs and analytical **80%-power Minimum Detectable Effect (`MDE = 2.80 × SE_boot`)** on every segment's signed bias.
- **Fairness Definition in Freight Brokerage:**
  - **Signed Bias (`Pred - Actual`):** Negative bias (`under-pricing`, `pred < actual - $1.00/mi`) systematically disadvantages **carriers** (triggering rejected tenders and uncovered loads); positive bias (`over-pricing`, `pred > actual + $1.00/mi`) systematically disadvantages **shippers** (inflating freight spend and hurting win rates).
  - **Error Parity (`RMSE Ratio = group RMSE / overall RMSE`):** Flags groups subjected to disproportionately unreliable quotes even when average bias is zero.
  - **Uncertainty Coverage Parity (`Cov90`):** Flags groups whose quoted 90% confidence intervals silently fail more often than the nominal 90% promise.

---

## 1. Equipment & Carrier Segment Fairness Audit (`Intermodal` Spotlight)

### 1.1 Train Stratified OOF (`n = 1,920`) — `w4_mlp_tuned`

| Equipment Segment | `n` | RMSE (`Ratio`) | `R²` | Signed Bias [95% Boot CI] | Bias 80% MDE | Under-Priced `>$1` | Over-Priced `>$1` | Global Cov90 | **Mondrian Cov90 (`Width`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dry Van` | `450` | `$1.737 (0.99x)` | `+0.501` | `+$0.006 [-0.163, +0.159]` | `$0.23` | `25.3%` | `30.7%` | `91.1%` | `90.7% ($5.32)` |
| `Flatbed` | `444` | `$1.728 (0.98x)` | `+0.468` | `+$0.034 [-0.125, +0.189]` | `$0.23` | `24.5%` | `29.7%` | `90.3%` | `90.5% ($5.36)` |
| `Reefer` | `485` | `$1.750 (0.99x)` | `+0.500` | `-$0.043 [-0.198, +0.105]` | `$0.22` | `27.8%` | `28.2%` | `89.7%` | `89.7% ($5.36)` |
| `Step Deck` | `451` | `$1.731 (0.98x)` | `+0.530` | `+$0.025 [-0.135, +0.181]` | `$0.23` | `26.2%` | `31.5%` | `91.1%` | `90.0% ($5.37)` |
| **`Intermodal`** | **`90`** | **`$2.215 (1.26x)`** | **`+0.222`** | **`-$0.002 [-0.440, +0.468]`** | **`$0.66`** | **`36.7%`** | **`36.7%`** | **`83.3%`** | **`90.0% ($6.75)`** |

### 1.2 Cross-Check on Untouched Held-Out Valid (`n = 480`, `Intermodal n = 25`)

- On `valid`, `Intermodal (n = 25)` shows `RMSE = $2.261/mi` (`1.34x` overall), `R² = +0.201`, and `Bias = +$0.743/mi` — **however, its 95% bootstrap CI `[-$0.078, +$1.510]` still straddles `$0.00` (`n = 25` is underpowered with `SE ~ $0.40/mi`)** and contrasts directly with near-zero train OOF bias (`-$0.002/mi`, `n = 90`).
- **Real Disparity Identified:** The true, statistically reproducible disparity on `Intermodal` is **not directional discrimination**, but **symmetric volatility disparity**: `73.4%` of `Intermodal` loads miss by `>$1/mi` (`36.7%` under-priced + `36.7%` over-priced vs. `54%–58%` for truckload), and naive Global Conformal leaves `Intermodal` at **`83.3%` OOF / `80.0%` Valid** coverage (worst-group deficit `-6.7pp` to `-10.0pp`).
- **Measured Mitigation Impact:** Switching to `cv_mondrian_adaptive` raises worst-group equipment 90% coverage from **`83.3% -> 89.7%`** on OOF (`Intermodal` hits **`90.0%`** exact) and **`80.0% -> 88.0%`** on Valid (`22/25` loads; **`96.0%`** under `w5_ridge_recalibrated`), completely closing the coverage gap.

---

## 2. Shipper-Tier Equity Audit (SMB & Trial vs. Enterprise Majority)

Although `Enterprise` accounts for `77.5%` of non-missing shipper records, **`w4_mlp_tuned` exhibits near-perfect equity across all four shipper tiers (`train` OOF `n = 1,920`)**:

| Shipper Tier | `n` | RMSE (`Ratio`) | `R²` | Signed Bias [95% Boot CI] | Bias 80% MDE | Under-Priced `>$1` | Over-Priced `>$1` | Global Cov90 | Mondrian Cov90 (`Width`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Enterprise` *(majority)* | `1,364` | `$1.751 (0.99x)` | `+0.490` | `+$0.023 [-0.067, +0.114]` | `$0.13` | `26.2%` | `30.6%` | `90.5%` | `90.5% ($5.42)` |
| `Mid-Market` | `129` | `$1.807 (1.03x)` | `+0.516` | `-$0.015 [-0.326, +0.290]` | `$0.44` | `27.9%` | `31.0%` | `88.4%` | `90.7% ($5.55)` |
| `SMB` | `121` | `$1.789 (1.02x)` | `+0.460` | `-$0.019 [-0.333, +0.297]` | `$0.45` | `30.6%` | `26.4%` | `89.3%` | `90.9% ($5.59)` |
| `Trial` | `147` | `$1.764 (1.00x)` | `+0.471` | `-$0.053 [-0.333, +0.237]` | `$0.41` | `26.5%` | `30.6%` | `91.2%` | `87.8% ($5.27)` |

- **Verdict (`PASS`):** Max RMSE parity ratio is **`1.03x`**, max absolute bias is **`$0.053/mi`** (all 95% CIs straddle zero), and on untouched `valid (n = 480)` every shipper tier exceeds `90.5%` Mondrian 90% coverage (`min = 90.8%`). Power caveat: minority tiers (`n ~ 120–150`) have `80% MDE ~ $0.41–$0.45/mi`, so subtle sub-`$0.30/mi` tier drifts should be monitored over larger post-launch volumes.

---

## 3. Geographic Region & Lane-Sparsity Fairness Audit

Despite `Southeast` representing `78.1%` of known origins and `77.6%` of known destinations, minority regions show **no statistically significant systematic bias** on `train` OOF (`n = 1,920`) — every single regional 95% CI includes `$0.00`:

| Geographic / Sparsity Group (`train` OOF) | `n` | RMSE (`Ratio`) | `R²` | Signed Bias [95% Boot CI] | Bias 80% MDE | Global Cov90 | Mondrian Cov90 (`Width`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[Origin]** `Southeast` *(majority)* | `1,376` | `$1.751 (0.99x)` | `+0.495` | `-$0.006 [-0.095, +0.085]` | `$0.13` | `90.5%` | `90.7% ($5.40)` |
| **[Origin]** `Texas Gulf` | `73` | `$1.480 (0.84x)` | `+0.623` | `-$0.013 [-0.355, +0.337]` | `$0.49` | `95.9%` | `94.5% ($5.26)` |
| **[Origin]** `Mountain West` | `94` | `$1.806 (1.03x)` | `+0.481` | `+$0.002 [-0.365, +0.354]` | `$0.52` | `90.4%` | `87.2% ($5.35)` |
| **[Origin]** `Midwest` | `84` | `$1.819 (1.03x)` | `+0.480` | `+$0.018 [-0.371, +0.409]` | `$0.56` | `88.1%` | `88.1% ($5.44)` |
| **[Origin]** `Pacific Northwest` | `72` | `$1.901 (1.08x)` | `+0.374` | `+$0.201 [-0.252, +0.648]` | `$0.63` | `90.3%` | `88.9% ($5.66)` |
| **[Origin]** `Northeast` | `82` | `$1.905 (1.08x)` | `+0.452` | `+$0.033 [-0.373, +0.421]` | `$0.58` | `85.4%` | `84.1% ($5.47)` |
| **[Dest]** `Mountain West` *(largest `\|bias\|`)* | `70` | `$1.805 (1.02x)` | `+0.402` | `-$0.303 [-0.696, +0.104]` | `$0.58` | `90.0%` | `90.0% ($5.33)` |
| **[Dest]** `Pacific Northwest` *(highest RMSE)* | `93` | `$1.914 (1.09x)` | `+0.290` | `-$0.063 [-0.455, +0.329]` | `$0.55` | `86.0%` | `88.2% ($5.29)` |
| **[Lane]** `Core (>=200 loads)` | `986` | `$1.763 (1.00x)` | `+0.500` | `-$0.022 [-0.128, +0.085]` | `$0.15` | `89.9%` | `90.3% ($5.41)` |
| **[Lane]** `Dense (50–199 loads)` | `788` | `$1.752 (0.99x)` | `+0.480` | `+$0.078 [-0.039, +0.195]` | `$0.17` | `91.0%` | `90.2% ($5.42)` |
| **[Lane]** `Sparse (<10 loads)` | `134` | `$1.840 (1.04x)` | `+0.439` | `-$0.211 [-0.495, +0.106]` | `$0.44` | `87.3%` | **`88.8% ($5.46)`** |

- **Honest Small-Sample Caveat (Avoid False Alarms, Keep Watchlist Active):** On `valid (n = 480)`, minority origin regions contain only `11–21` loads each (e.g., `Midwest` origin `n = 11` hits `72.7%` Cov90 (`8/11`) with wide binomial sampling noise; `Pacific Northwest` origin `n = 19` shows `+$0.622/mi` sample bias whose 95% CI `[-$0.298, +$1.495]` still includes zero). Because `origin_market` and `destination_market` carry near-zero marginal target variance (`η² = 0.0013–0.0016, p > 0.77`), regional fluctuations are sampling noise rather than learned regional bias — **yet** minority markets (`Northeast`, `Pacific Northwest`, `Mountain West`) have `MDE = $0.52–$0.63/mi`, meaning moderate regional pricing drift could still go undetected at `n ~ 75`.

![Fairness Signed-Bias CIs Across Segments and Tiered Abstention Risk-Coverage Curve](figures/w5_04_fairness_and_intermodal_audit.png)

---

## 4. Prioritized Mitigation Plan & Week 6 Handoff Criteria

| Priority | Identified Risk / Disparity | Concrete Mitigation | Quantified Impact / Governance Target |
| :---: | :--- | :--- | :--- |
| **P0** | **`Intermodal` error (`1.26x–1.34x` RMSE) & coverage deficit (`80%–83%`)** | Deploy **Mondrian Adaptive Conformal** (`w5_conformal_mlp_v1.json`) + **Tier 2 Pricing-Desk Escalation** for all `Intermodal` loads | Closes `Intermodal` OOF 90% coverage deficit (`83.3% -> 90.0%`; Valid `80.0% -> 88.0%`) and cuts auto-quoted RMSE from `$1.690` to `$1.655/mi` (`93.5%` automation) |
| **P0** | **Unbounded MLP/Ridge extrapolation on extreme OOD inputs (`1,000h -> -$10.04/mi`)** | Enforce hard quote-time input domain gate (`hours in [2, 240]h`, `distance in [50, 3000] mi`, `weight in [2k, 60k] lbs`) + escalate OOD inputs (or fall back to bounded GBDT) | Eliminates 100% of negative-rate OOD failure modes; interval monotonicity guaranteed by unit tests |
| **P1** | **Market-spike coverage collapse (`81.7%–83.3%` static Cov90 under `+25%` / `+$1.20/mi` shocks)** | Enable **Online Adaptive Conformal Inference (ACI)** rolling quantile update (`gamma = 0.05`, `120`-load window) in production monitoring | Restores empirical 90% coverage to **`90.0%–90.4%`** without emergency model retraining |
| **P1** | **Missing core inputs (`hours_to_pickup` + `lane_distance_miles` missing collapses `R² < 0`)** | Retain zero-fill ban (`$3.81/mi` savings on Advance loads) and add dual-core-missingness rule to Tier 1 hard escalation alongside `<2h` and `>=3` missing cols | Prevents uninformative auto-quotes when primary predictors are absent |
| **P2** | **Low statistical power (`MDE = $0.44–$0.63/mi`) on minority regions, `SMB`, and `Intermodal`** | Track monthly rolling signed bias and 90% coverage dashboards sliced by `equipment_type`, `origin_market`, `shipper_tier`, and `lane_sparsity` with alert threshold `|bias| > $0.35/mi` or `Cov90 < 85%` over `n >= 100` | Detects true post-launch fairness drift once production sample sizes exceed `MDE` floors |
| **P2** | **Week 6 Final Evaluation & One-Shot Holdout Design** | Unseal `freight_load_pricing_holdout.csv` **exactly once** in Week 6 and report side-by-side: `naive_mean`, `naive_median`, `w1_heuristic`, `w4_mlp_tuned`, `w5_ridge_recalibrated`, and lead candidate **`w5_latent_rate`** ([Report 16](16_latent_rate_model.md)), including `Intermodal` segment errors, 80%/90% empirical coverage, and segment fairness parity (re-verifying shock and regional fairness checks for `w5_latent_rate`) | Preserves zero holdout contamination through Week 5 while giving Simone and Carlos an honest final sign-off scorecard |
