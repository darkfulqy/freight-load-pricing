# Week 3 Task 2 — Feature Construction & Model Retraining Report

**Project:** Freight Load Pricing (Pre-Posting Rate Prediction)  
**Primary Selection Criterion:** **RMSE (`USD/mile`)** on **5-Split Expanding-Window CV** ordered by explicitly parsed numeric `load_id` (`gap = 0`, verified with `gap = 10` purge sensitivity), alongside **MAE**, **P90 `|Error|`**, **Bias**, and **$R^2$**.  
**Diagnostic Track:** 5-Fold Stratified CV (`pickup_regime x target_quintile`, guaranteeing `>= 2` urgent loads/fold) + Untouched Validation Split (`n = 479`, `SEED = 42`). Week 4 Holdout remains sealed (`HoldoutSealedError`).  
**Reproducibility CLI:** `.venv/bin/python -m src.train_week3`  
**Artifacts Exported:**
- `artifacts/models/w3_gd_ridge_enriched_v1.json` (**Selected Week 3 Champion**)
- `artifacts/models/w3_huber_gd_enriched_v1.json` (MAE-balanced Huber GD challenger)
- `artifacts/models/w3_gbdt_regularized_v1.json` (Regularized shallow GBDT challenger)
- `artifacts/models/week3_benchmark_summary.json` (Complete CV, validation, bootstrap, and slice metrics)

---

## 1. Week 2 Code Review & Mentor Feedback Closure

Every finding from the Week 2 automated code review and Priya Nath's written feedback has been directly resolved in code before retraining Week 3 models:

| Week 2 Finding / Mentor Action Item | Week 3 Code & Process Resolution | Verification |
|---|---|---|
| **CR-1 (Warning):** Stratified K-fold was primary despite time-ordered IDs | Audited covariate drift across 5 `load_id` blocks (`src/cv.py::feature_drift_diagnostics`, finding `8.85–9.03 pp` shifts in `equipment_type` and `day_of_week_posted`) and promoted **Expanding-Window CV** to primary model-selection criterion (`gap = 0` & `gap = 10`). | `src/cv.py`, `src/train_week3.py` |
| **CR-2 (Warning):** Default GBDT hit best valid RMSE at iteration 1 (`gap = +0.2819`) | Added L2 leaf regularization (`reg_lambda = 25.0`), shallow depth (`max_depth = 1`), large leaves (`min_samples_leaf = 60`), low `lr = 0.03`, `n_estimators = 15`. Best valid iteration moved from `1 / 100` -> **`15 / 15`**; generalization gap dropped **20x** (`+0.2819` -> **`+0.0139`**). | `src/models.py`, `src/train_week3.py` |
| **CR-3 (Warning):** String sorting on `load_id` assumed zero-padding | Added `extract_numeric_load_id()` regex integer extractor in `src/cv.py`, used in both CV splitters, stationarity audit, and causal EB sorting. | `tests/test_unit_week3.py` |
| **CR-4 (Suggestion):** `Intermodal` slice needs explicit callout | Added dedicated `valid_intermodal` diagnostics (`n = 28`, actual mean `$4.910/mi`, systematic `-0.63 USD/mi` under-quoting) in Section 5. | `artifacts/models/week3_benchmark_summary.json` |
| **CR-5 (Suggestion):** Document `_exact_mean` / `_exact_median` sort rationale | Added concise docstring explaining bit-for-bit floating-point row-order invariance in `src/baseline.py`. | `src/baseline.py` |
| **Mentor Next Steps:** Attach model JSON artifacts directly; define complexity gate, urgent `<2h` eval policy, & production trust under near-zero $R^2$ | All 3 Week 3 JSON artifacts verified at `0.00e+00` round-trip diff and submitted directly; `-0.05 USD/mile` GBDT gate applied; pooled OOF urgent eval (`n = 12`) + `valid n = 3` disclaimer + shadow-only deployment verdict documented. | Sections 3–6 & Morrio upload |

---

## 2. Feature Construction & Pruning Summary (`src/feature_engineering.py`)

We built `EngineeredFeaturePreprocessor` wrapping the Week 2 `QuoteFeaturePreprocessor` (`39` base quote-time features) with **7 toggleable, strictly fold-fit candidate feature groups (`+24` candidate features total)**. Every group enforces the strict 8-column `QUOTE_TIME_FEATURES` whitelist (`validate_quote_features`), never zero-fills missing lead times, and serializes cleanly to JSON.

Using **Primary Expanding-Window CV (`n = 1,921` train only, Ridge `l2_reg = 3.0`)**, we evaluated all 7 candidate groups via add-one ablation and compared the full unpruned set (`+24` features) against our disciplined pruned bundle:

| Ablation Configuration | +Eng Feats | Total Feats | Expanding CV RMSE (Primary) | Delta Exp RMSE | Expanding CV MAE | Stratified CV RMSE | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| `raw_week2_features` (Ridge `l2=3.0`) | 0 | 39 | 2.45320 | +0.00000 | 2.07417 | 2.48677 | Baseline |
| **`+lead_time`** | **+6** | **45** | **2.45195** | **-0.00125** | **2.07281** | **2.48590** | **Promoted (#1 signal)** |
| **`+quote_quality`** | **+2** | **41** | **2.45306** | **-0.00014** | **2.07402** | 2.48719 | **Promoted (#2 signal)** |
| `+lane_eb_target` (causal past-only EB) | +1 | 40 | 2.45285 | -0.00036 | 2.07338 | 2.48597 | **Rejected (sign inversion)** |
| `+interactions` (`spot48 x equip`) | +3 | 42 | 2.45314 | -0.00006 | 2.07415 | 2.48675 | Pruned (negligible / noisy) |
| `+weekend` (`Sat`/`Sun` flag) | +1 | 40 | 2.45322 | +0.00001 | 2.07418 | 2.48678 | Pruned (conflates Sat/Sun) |
| `+physical` (log dist, weight/mi, haul bands) | +5 | 44 | 2.45347 | +0.00027 | 2.07405 | 2.48676 | Pruned (degrades Exp CV) |
| `+market_sd` (outbound/inbound ratio proxy) | +6 | 45 | 2.45419 | +0.00099 | 2.07512 | 2.48762 | Pruned (highest noise) |
| `all_candidate_groups_unpruned` | +24 | 63 | 2.45251 | -0.00069 | 2.07263 | 2.48638 | Pruned (inferior to pruned) |
| **`selected_week3_pruned` (`lead_time + quote_quality`)** | **+8** | **47** | **2.45178** | **-0.00142** | **2.07260** | **2.48632** | **Selected Production Set** |

![Week 3 Feature-Group Ablation on Primary Expanding-Window CV](figures/w3_01_feature_ablation_cv.png)

### Why We Promoted 8 Pure Quote-Time Features (`47` Total) and Rejected `lane_eb_target` & `market_sd`
- **Promoted (`lead_time` + `quote_quality`, `+8` features):** `eng__log1p_hours_to_pickup`, `eng__inv_hours_plus2`, `eng__is_urgent_lt_2h`, `eng__is_tight_lt_12h`, `eng__is_short_lt_24h`, `eng__is_spot_lt_48h`, `eng__missing_feature_count`, and `eng__any_market_missing`. All 8 are strictly quote-time X-only transforms (zero target usage), preserve missing-value semantics without zero-filling, deliver the strongest Expanding-Window CV improvement (`-0.00142` vs tuned raw Ridge; `-0.00242` vs Week 2 Ridge checkpoint), and carry **100% economically valid weight signs** (documented in `reports/09_feature_importance_and_leakage_audit.md`).
- **Rejected (`lane_eb_target`):** Although strictly causal past-only EB lane encoding ticked CV RMSE down slightly (`-0.00036`), weight inspection uncovered **finite-sample negative-correlation sign inversion** (`train corr = -0.0546`, Ridge weight `-0.0349`, valid `corr = -0.0025`). Because a negative weight predicts *lower* rates for historically *higher*-rate lanes, it is economically invalid and rejected from production.
- **Pruned (`market_sd`, `physical`, `interactions`, `weekend`):** Historical market outbound/inbound volume ratios degraded Expanding-Window CV the most (`+0.00099 USD/mile`), confirming empirically that historical load counts (dominated `73%` by `Southeast`) cannot substitute for true real-time truck-to-load supply-demand feeds.

---

## 3. Model Retraining & Full Benchmark Comparison vs Week 2 Checkpoints

We trained three pure-NumPy models on the selected 47-feature representation (`EngineeredFeaturePreprocessor`):
1. **W3 Enriched Batch GD Ridge (`w3_gd_ridge_enriched_v1.json`, Champion):** `l2_reg = 3.0`, `lr = 0.05`, `tol = 1e-8`; converged in `426` iterations (`final_grad_norm = 9.91e-09`), verified against exact closed-form Ridge to **`1.85e-08`**.
2. **W3 Enriched Huber GD (`w3_huber_gd_enriched_v1.json`, MAE Challenger):** `HuberGradientDescentRegressor` (`delta = 2.0`, `l2_reg = 2.0`, unpenalized median-initialized intercept); converged in `1,010` iterations (`final_grad_norm = 9.89e-09`), targeting the Week 2 P1 MAE-vs-RMSE tradeoff.
3. **W3 Enriched Regularized GBDT (`w3_gbdt_regularized_v1.json`, Tree Challenger):** Decision stumps (`max_depth = 1`, `n_estimators = 15`, `lr = 0.03`, `min_samples_leaf = 60`, `reg_lambda = 25.0`); `train RMSE = 2.4841` -> `valid RMSE = 2.4980` (`best_valid_iter = 15 / 15`, generalization gap **`+0.0139`** vs Week 2 Default GBDT `+0.2819`).

### Table 3A — Primary Track: 5-Split Expanding-Window CV (Numeric `load_id`, `gap = 0`, `USD/mile`)

| Model | Features | RMSE (mean ± std) | MAE (mean ± std) | $R^2$ | P90 `|Err|` | Bias | Embargoed `gap=10` RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1/W2 Heuristic Baseline | 8 raw | 2.5187 ± 0.0735 | **2.0404 ± 0.0842** | -0.05708 | 4.2575 | -0.5750 | 2.5156 |
| W2 GD Ridge Checkpoint | 39 raw | 2.4542 ± 0.0746 | 2.0734 ± 0.0784 | -0.00344 | **3.7491** | -0.0520 | 2.4504 |
| W2 GBDT Default Checkpoint | 39 raw | 2.5638 ± 0.0709 | 2.1558 ± 0.0623 | -0.09575 | 4.0504 | -0.0515 | 2.5506 |
| **W3 GD Ridge Enriched (CHAMP)** | **47 eng** | **2.4518 ± 0.0727** | 2.0726 ± 0.0770 | **-0.00150** | 3.7509 | -0.0531 | **2.4481** |
| W3 Huber GD Enriched | 47 eng | 2.5006 ± 0.0777 | 2.0430 ± 0.0838 | -0.04188 | 4.1825 | -0.4988 | 2.4974 |
| W3 GBDT Regularized | 47 eng | 2.4533 ± 0.0740 | 2.0750 ± 0.0776 | -0.00269 | 3.7632 | -0.0563 | 2.4494 |

### Table 3B — Diagnostic Track: 5-Fold Stratified CV & Untouched Validation Split (`n = 479`, `USD/mile`)

| Model | Strat CV RMSE | Strat CV MAE | Strat CV $R^2$ | Valid RMSE | Valid MAE | Valid $R^2$ | Valid MedAE | Valid P90 | Valid Bias | Valid Misp >$1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1/W2 Heuristic Baseline | 2.5400 | **2.0783** | -0.04321 | 2.5516 | **2.1068** | -0.04286 | **1.8309** | 4.2340 | -0.5128 | 76.20% |
| W2 GD Ridge Checkpoint | 2.4871 | 2.1221 | -0.00023 | **2.4938** | 2.1347 | **+0.00381** | 2.1414 | 3.7784 | -0.0023 | 75.99% |
| W2 GBDT Default Checkpoint | 2.5598 | 2.1663 | -0.05958 | 2.5314 | 2.1311 | -0.02642 | 2.0746 | 3.9830 | -0.0079 | **75.16%** |
| **W3 GD Ridge Enriched (CHAMP)** | **2.4863** | 2.1214 | **+0.00042** | 2.4952 | 2.1364 | +0.00272 | 2.1295 | **3.7703** | **-0.0022** | 76.20% |
| W3 Huber GD Enriched | 2.5230 | 2.0809 | -0.02925 | 2.5318 | 2.1071 | -0.02679 | 1.9320 | 4.2117 | -0.4341 | 75.99% |
| W3 GBDT Regularized | 2.4875 | 2.1226 | -0.00054 | 2.4980 | 2.1386 | +0.00047 | 2.1246 | 3.8238 | -0.0063 | 75.99% |

---

## 4. Statistical Significance & Decision Gate Evaluation (Paired Bootstrap, `n_boot = 1,000`)

![Week 2 vs Week 3 Model Benchmark and Paired Bootstrap 95% CIs](figures/w3_02_model_comparison_w2_vs_w3.png)

| Comparison (Candidate − Baseline; Negative = Better) | Split | Metric | Observed Diff | 95% Bootstrap CI | `P(Cand < Base)` | Gate Outcome |
|---|---|---|---:|---:|---:|---|
| **W3 Enriched Ridge vs W2 Raw Ridge** | Expanding OOF (`n=1,249`) | RMSE | **-0.0025** | `[-0.0050, +0.0001]` | **97.3%** | Consistent directional CV gain (also `-0.0023` at `gap=10`) |
| **W3 Enriched Ridge vs W2 Raw Ridge** | Valid (`n=479`) | RMSE / P90 | `+0.0014` / **`-0.0082`** | `[-0.0017, +0.0046]` | 19.6% / 60.5% | Statistically tied on `n=479` valid (no validation tuning) |
| **W3 Enriched Ridge vs Heuristic Baseline** | Expanding OOF (`n=1,249`) | RMSE / P90 | **`-0.0668`** / **`-0.4853`** | `[-0.0952, -0.0353]` | **100.0% / 100.0%** | **PASSES "Beats Baseline" RMSE, P90 & Bias gates** |
| **W3 Enriched Ridge vs Heuristic Baseline** | Valid (`n=479`) | RMSE / P90 | **`-0.0564`** / **`-0.4638`** | `[-0.1033, -0.0106]` | **99.1% / 100.0%** | **PASSES on held-out validation** |
| **W3 Reg GBDT vs W2 Default GBDT** | Expanding OOF (`n=1,249`) | RMSE / MAE | **`-0.1102`** / **`-0.0806`** | `[-0.1408, -0.0793]` | **100.0% / 100.0%** | **MASSIVE overfitting repair (`-0.110 USD/mile`)** |
| **W3 Reg GBDT vs W3 Enriched Ridge** | Expanding OOF (`n=1,249`) | RMSE | `+0.0015` | `[-0.0014, +0.0045]` | 16.2% | **FAILS `-0.05` Complexity Gate -> Champion stays Ridge** |
| **W3 Huber GD vs Heuristic Baseline** | Expanding OOF (`n=1,249`) | RMSE / MAE | **`-0.0180`** / `+0.0025` | `[-0.0272, -0.0077]` | **100.0%** / 30.9% | Pareto bridge: beats Heuristic RMSE at parity MAE |

### Key Takeaways from Model Comparison
1. **Enriched GD Ridge (`w3_gd_ridge_enriched_v1.json`) Wins Champion Selection:** It posts the best Primary Expanding-Window CV RMSE (`2.4518` at `gap=0`; `2.4481` at `gap=10`), best Stratified CV RMSE (`2.4863`, strictly positive `$R^2 = +0.00042$`), best Validation P90 tail error (`3.7703`), near-zero bias (`-0.0022`), exact closed-form convergence (`1.85e-08`), and linear auditability.
2. **Regularized GBDT Repairs Week 2 Variance Blow-Up Without Crossing the Complexity Gate:** Adding `reg_lambda = 25.0`, `max_depth = 1`, and `min_samples_leaf = 60` slashes Expanding-Window CV RMSE by **`-0.1102 USD/mile`** (`2.5638 -> 2.4533`, `P = 100%`) and flips Validation $R^2$ from `-0.0264` to `+0.0005`. Because it trails Enriched Ridge by `+0.0015 USD/mile` (far short of the `-0.05` complexity threshold), trees are not justified over Ridge.
3. **Huber GD Exposes the Structural Skew Tradeoff:** On right-skewed spot rates (`mean $4.27` vs `median $3.67`), Huber (`delta = 2.0`) cuts Expanding CV MAE to `2.0430` (matching Heuristic `2.0404`) and beats Heuristic RMSE by `-0.0180 USD/mile` (`P = 100%`), at the cost of `-0.43 USD/mile` negative under-quoting bias. Stakeholders optimizing strictly for L1 median quotes would pick Huber; stakeholders minimizing squared tail exposure (carrier margin protection) pick Champion Enriched Ridge.

---

## 5. High-Priority Operational Slice Callouts

| Operational Slice | Split & `n` | Actual Mean / Med | Heuristic RMSE (Bias) | W2 Ridge RMSE (Bias) | **W3 Ridge RMSE (Bias)** | Diagnostic Interpretation |
|---|---|---:|---:|---:|---:|---|
| **Urgent `< 2.0h` (Primary Eval)** | Strat OOF (`n=12`) | $4.609 / $4.375 | 2.0642 (-0.4394) | 1.9481 (-0.2183) | **1.9467 (-0.0773)** | **65% reduction in urgent under-quoting bias** vs W2 Ridge; mandatory escalation still retained |
| **Urgent `< 2.0h` *(Underpowered)*** | Valid (`n=3`) | $6.223 / $8.070 | 3.2936 (-2.0056) | 3.1950 (-1.8273) | **3.1437 (-1.7128)** | Directionally improved, but `n=3` is **too small for statistical inference**; do not auto-quote |
| **Intermodal *(CR-4 Callout)*** | Valid (`n=28`) | **$4.910 / $5.095** | 3.0918 (-1.0784) | 2.9460 (-0.6401) | 2.9514 (-0.6334) | **Smallest, highest-volatility equipment class** (`n=87` train, `std=2.752`); all models systematically under-quote by `~$0.63/mi` without rail/drayage surcharge feeds |
| **Spot Window `< 48h`** | Valid (`n=130`) | $4.370 / $3.835 | 2.6038 (-0.2381) | 2.5881 (-0.0104) | 2.5894 (**-0.0046**) | Essentially zero bias (`-$0.005/mi`) vs `-0.238` Heuristic under-quoting |
| **Unknown Lead Time (`NaN`)** | Valid (`n=38`) | $4.144 / $3.300 | 2.6474 (-0.4767) | 2.6022 (+0.1188) | **2.5999 (+0.1188)** | Cleanly guarded against zero-fill; beats both Heuristic and W2 Ridge |
| **Sparse Lanes (`train n < 10`)** | Valid (`n=39`) | $4.947 / $4.540 | 2.9940 (-1.2300) | 2.8289 (-0.6818) | 2.8334 (-0.6747) | Rejecting noisy lane encodings prevented sparse-lane blow-up |
| **Missing Market (`orig/dest NaN`)** | Valid (`n=69`) | $4.159 / $3.860 | 2.6302 (-0.3393) | 2.5887 (+0.1338) | 2.5912 (+0.1466) | Safe handling of geocoding job failures |

---

## 6. Artifact Verification, Escalation Policy & Production-Readiness Verdict

- **Bit-for-Bit JSON Portability:** Reloading all three serialized JSON bundles (`w3_gd_ridge_enriched_v1.json`, `w3_huber_gd_enriched_v1.json`, `w3_gbdt_regularized_v1.json`) via `TrainedModelBundle.load()` matches in-memory validation predictions with **`max_abs_diff = 0.00e+00`**.
- **Pricing-Desk Escalation Guardrails:** All three Week 3 bundles flag the exact `7 / 479` (`1.46%`) high-risk validation quotes (`3` `urgent_pickup_lt_2h` + `4` `sparse_quote_features_ge_3_missing`) for human pricing-desk review while routing `38` `unknown_lead_time_median_imputed` rows safely without triggering false urgency.
- **Honest Production Verdict (`NOT AUTONOMOUS-READY`):** While Week 3 feature engineering achieved genuine, leak-free improvements on Primary Expanding-Window CV (`-0.0025` vs W2 Ridge; `-0.0668` vs Heuristic) and fixed GBDT overfitting (`-0.1102`), Champion Validation $R^2$ remains **`+0.0027`** (far below our `0.25` autonomous deployment threshold). We have empirically mapped the information ceiling of the current 8 quote-time columns: **deploy `w3_gd_ridge_enriched_v1.json` in shadow / pricing-desk-assisted mode with mandatory escalation**, and prioritize the Tier-1 upstream Data Engineering feeds (`real-time lane truck-to-load ratio`, `lagged 30-day carrier acceptance rates`, and `posting timestamps`) scoped in `reports/07_feature_engineering_scoping.md`.
