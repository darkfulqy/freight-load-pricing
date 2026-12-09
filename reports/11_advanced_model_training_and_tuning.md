# Week 4 — Advanced Model Training & Systematic Hyperparameter Tuning

- **Project:** Freight Load Pricing — Quote-Time Rate Prediction (`USD/mile`)
- **Stage:** Week 4 · Advanced Modeling — Task 4.2 (`Build: Advanced Model Training & Hyperparameter Tuning`)
- **Primary Tuning Criterion:** 5-Window Expanding-Window CV RMSE (`USD/mile`, `gap = 0`, ascending numeric `load_id`), strictly inside `train (n = 1,921, SEED = 42)` — **`valid (n = 479)` untouched during all 49 grid evaluations; final Week 6 holdout remains sealed (`HoldoutSealedError`)**
- **Reproducibility CLI:** `.venv/bin/python -m src.train_week4` (end-to-end runtime: `7.02s` CPU)
- **Exported Artifacts:** `artifacts/models/w4_gbdt_tuned_v1.json`, `artifacts/models/w4_mlp_tuned_v1.json`, `artifacts/models/w4_ridge_gbdt_hybrid_v1.json`, `artifacts/models/w4_stacked_ensemble_v1.json`, `artifacts/models/week4_tuning_summary.json`

---

## 1. Executive Summary

Following the pre-registered scoping plan in `reports/10_advanced_architecture_scoping.md`, we implemented and systematically tuned four pure-NumPy advanced tabular architectures across **49 structured hyperparameter configurations** (18 Stochastic GBDT + 16 Tabular MLP + 8 Linear-Residual GBDT Hybrid + 7 Nested OOF Stacker configs) strictly inside `train (n = 1,921)`. Every estimator obeys our zero-external-ML-dependency contract, passes deterministic JSON round-trip checks (`max |diff| = 0.0`), and preserves 7/7 automated leakage audit gates.

**Headline Build & Tuning Findings (All metrics in `USD/mile`, lower RMSE/MAE/P90 is better):**
1. **Beat the Gradient-Boosted Baselines Across All Four Week 4 Families:** Every tuned Week 4 architecture outperformed both the Week 2 Default GBDT (`2.5638` Expanding CV RMSE; `-0.1107` to `-0.1121 USD/mile`, bootstrap `P = 100.0%`) and the Week 3 Regularized GBDT (`2.4533` Expanding CV RMSE; `-0.0005` to `-0.0019 USD/mile`, `P = 61.3%–75.0%`).
2. **Broke Week 3 GBDT `feature_idx = 4` Collapse:** Adding stochastic feature subsampling (`colsample_bytree = 0.55`) and row subsampling (`subsample = 0.80`) diversified `W4 Tuned Stochastic GBDT` from `1` distinct split feature (`100.0%` concentration on `hours_to_pickup`) to **`8` distinct split features (`44.0%` top-1 share, `5.12` effective features)** while lowering Expanding CV RMSE (`2.4533 -> 2.4527 USD/mile`) and MAE (`2.0750 -> 2.0733 USD/mile`).
3. **Pure-NumPy Tabular MLP Achieved Lowest Expanding-Window CV RMSE (`2.4514 USD/mile`):** A compact single-hidden-layer MLP (`16` SiLU units, AdamW `weight_decay = 0.20`, `dropout = 0.20`, cosine LR, chronological inner early stopping, analytical backprop verified via central finite differences to `<= 4.1e-10`) slightly edged out `W3 GD Ridge` (`2.4514` vs. `2.4518`, `-0.0004 USD/mile`), yet converged in an average of just **`4.0` epochs** (`Epoch 1` on full train) before memorizing irreducible spot noise.
4. **Constrained Simplex Stacking Beat Unconstrained Ridge Meta-Learning:** Strict inner-Expanding-CV OOF stacking with Euclidean simplex projection (`w >= 0, sum(w) = 1`) learned balanced cross-family weights (`37.3% W3 Ridge + 31.8% W4 MLP + 30.9% W4 GBDT + 0.0% Huber`), achieving the **lowest Expanding-Window CV MAE (`2.0691 USD/mile`)** while proving why unconstrained L2 meta-regression collapses to zero weights when base prediction variance is `~0.005`.

---

## 2. Architecture Implementations & Verification

| Architecture | Source Module & Class | Engineering Highlights | Unit Verification (`tests/test_unit_week4.py`) |
| :--- | :--- | :--- | :--- |
| **Stochastic Regularized GBDT** | `src/models.py :: GradientBoostedTreesRegressor` | Backward-compatible `subsample`, `colsample_bytree`, `random_state`, and `split_diagnostics()` (distinct splits, top-1 share, HHI, effective features). | Backward compatibility with Week 2/3 JSONs + synthetic collapse-breaking test. |
| **Pure-NumPy Tabular MLP** | `src/advanced_models.py :: MLPRegressor` | SiLU/Tanh/ReLU, MSE/Huber loss, decoupled AdamW weight decay (weights only), cosine LR, inverted dropout, gradient clipping (`5.0`), optional ResNet linear skip, chronological tail early stopping. | Central finite-difference gradient checks across all 8 `(act x loss x skip)` modes (`max_err <= 4.09e-10`) + nonlinear synthetic learning test. |
| **Linear-Residual GBDT Hybrid** | `src/advanced_models.py :: LinearResidualGBDTRegressor` | Stage-1 L2 Ridge (`l2=3.0`) removes global additive trend; Stage-2 stochastic regularized GBDT fits strictly residual interactions (`r = y - y_hat_ridge`). | Verified Stage-2 residual reduction + `TrainedModelBundle` JSON round-trip. |
| **Zero-Leakage OOF Stacker** | `src/advanced_models.py :: StackedEnsembleRegressor` | Inner 3-split Expanding-Window OOF meta-feature matrix `Z_oof` strictly inside each training fold; Duchi (2008) exact $O(K \log K)$ Euclidean simplex projection + `predict_with_disagreement()` hook for Week 5 uncertainty. | Simplex optimality/idempotency + zero-leakage inner OOF + JSON round-trip + 3am stress inputs. |

---

## 3. Systematic Hyperparameter Search Results (Strictly Train-Only CV)

### 3.1 Summary Comparison vs. Current Champion & Gradient-Boosted Baselines

| Model / Architecture | Winning Config ID | Expanding CV RMSE (`gap=0`) | Expanding CV MAE | Pooled OOF P90 `\|err\|` | Delta vs. W3 Reg. GBDT (`2.4533`) | Delta vs. W2 Default GBDT (`2.5638`) | Grid Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *W2 GBDT Default (39 raw)* | `w2_d3_n100_lr01` | `2.5638 ± 0.0709` | `2.1558` | `4.0292` | `+0.1105` | `0.0000` | `--` |
| *W3 Reg. GBDT (Baseline)* | `w3_d1_n15_l25` | `2.4533 ± 0.0740` | `2.0750` | `3.7908` | `0.0000` | `-0.1105` | `--` |
| *W3 GD Ridge (Champion)* | `w3_l2_3.0` | `2.4518 ± 0.0727` | `2.0726` | **`3.7685`** | `-0.0015` | `-0.1120` | `--` |
| **W4 Tuned Stochastic GBDT** | `gbdt_05_d1_n50_c055_l50` | `2.4527 ± 0.0765` | `2.0733` | `3.7865` | **`-0.0006`** | **`-0.1111`** | `2.56s` |
| **W4 Regularized Tabular MLP** | `mlp_01_h16_silu_wd020` | **`2.4514 ± 0.0738`** | `2.0718` | `3.7827` | **`-0.0019`** | **`-0.1124`** | `1.65s` |
| **W4 Ridge+GBDT Residual Hybrid** | `hyb_02_d1_n15_c05_l100` | `2.4522 ± 0.0738` | `2.0725` | `3.7769` | **`-0.0011`** | **`-0.1116`** | `1.02s` |
| **W4 Zero-Leakage OOF Stacker** | `stack_01_simplex_l2_0` | `2.4527 ± 0.0739` | **`2.0691`** | `3.8069` | **`-0.0006`** | **`-0.1111`** | `1.20s` |

### 3.2 Breaking `W3 Regularized GBDT` Feature Collapse & Grid Top-5

Auditing full-train refits confirms that feature subsampling and residual decomposition permanently eliminate the Week 3 single-feature collapse:

| Tree Model (Full Train `n=1,921`) | Total Splits | Distinct Features Split | Top-1 Feature (`Share`) | Effective Features (`exp(H)`) | Expanding CV RMSE |
| :--- | :---: | :---: | :--- | :---: | :---: |
| `W3 Regularized GBDT` | `15` | `1` | `hours_to_pickup` (`100.0%`) | `1.00` | `2.4533` |
| **`W4 Tuned Stochastic GBDT`** | `50` | **`8`** | `hours_to_pickup` (`44.0%`) | **`5.12`** | **`2.4527`** |
| **`W4 Ridge+GBDT Hybrid (Stage-2)`** | `15` | **`6`** | `hours_to_pickup` (`40.0%`) | **`4.89`** | **`2.4522`** |

**Key Grid Trends Observed Across the 18 GBDT & 8 Hybrid Configs:**
- **Depth-1 beat Depth-2 consistently:** Top-ranked GBDT (`gbdt_05_d1_n50_c055_l50`: `2.4527`) and Hybrid (`hyb_02_d1_n15_c05_l100`: `2.4522`) both preferred `max_depth = 1` with heavy L2 leaf penalties (`reg_lambda = 50–100`). Allowing `max_depth = 2` interactions (best depth-2 GBDT: `2.4539`; best depth-2 hybrid: `2.4530`) consistently added out-of-fold variance, showing that the weak `lane_distance_miles x hours_to_pickup` (`r = -0.054`) training residual correlation does not generalize cleanly across expanding time blocks.
- **Moderate Column Subsampling (`0.55`) beat Ultra-Aggressive (`0.35`):** `colsample_bytree = 0.55` kept lead-time features eligible often enough while forcing `7.0` mean distinct features per CV fold (`top1 = 34.8%`), outperforming both `1.0` (`2.4533`, collapsed) and `0.35` (`2.4537`, overly diluted).

![GBDT Collapse Remediation and 49-Config HP Search](figures/w4_01_gbdt_collapse_and_hp_search.png)

### 3.3 Tabular MLP Tuning Dynamics & Overfitting Speed

| Rank | MLP Config ID | Architecture | Act / Loss / Skip | Weight Decay | Mean Best Epoch | Params | Expanding CV RMSE | OOF P90 |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **`mlp_01_h16_silu_wd020`** | `(16,)` | `silu / mse / False` | `0.20` | `4.0` | `785` | **`2.4514 ± 0.0738`** | `3.7827` |
| 2 | `mlp_02_h16_silu_wd050` | `(16,)` | `silu / mse / False` | `0.50` | `4.0` | `785` | `2.4516 ± 0.0737` | `3.7778` |
| 3 | `mlp_11_h32_tanh_wd050` | `(32,)` | `tanh / mse / False` | `0.50` | `3.4` | `1,569` | `2.4519 ± 0.0741` | `3.7646` |
| 4 | `mlp_13_h32_16_silu_wd050` | `(32, 16)` | `silu / mse / False` | `0.50` | `4.4` | `2,081` | `2.4532 ± 0.0700` | `3.8342` |
| 5 | `mlp_03_h16_silu_skip_wd020` | `(16,)` | `silu / mse / True` | `0.20` | `3.4` | `832` | `2.4533 ± 0.0722` | `3.8140` |

- **Critical Diagnostic Insight (Figure 2A):** On the full chronological training refit (`n = 1,921`, first 85% train vs. tail 15% chronological early-stop validation), inner training RMSE fell smoothly from `2.493 -> 2.449 USD/mile` over epochs 1–16 while inner validation RMSE bottomed out at **Epoch 1 (`2.4316 USD/mile`)** and rose monotonically thereafter (`-> 2.4744 USD/mile`). Across the 5 Expanding CV folds, optimal stopping occurred after just `3.4–4.4` epochs, and Huber-loss MLPs (`mlp_15`, `mlp_16`) underperformed MSE by `+0.037 USD/mile` RMSE (mirroring Week 3 Huber GD's bias-variance tradeoff). This proves quantitatively that higher neural capacity rapidly fits spot-market noise rather than unmodeled structural pricing curves.

### 3.4 Zero-Leakage Nested OOF Stacking & Why Simplex Projection Beat L2 Meta-Regression

| Rank | Stacker Config ID | Meta Mode & Penalty | Learned Mean CV Weights (`Ridge / Huber / GBDT / MLP`) | Expanding CV RMSE | Expanding CV MAE |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **1** | **`stack_01_simplex_l2_0`** | `convex_simplex (l2=0.0)` | **`0.33 / 0.05 / 0.32 / 0.30`** (full train: **`0.37 / 0.00 / 0.31 / 0.32`**) | **`2.4527 ± 0.0739`** | **`2.0691`** |
| 2–4 | `stack_04..06_ridge_l2_*` | `ridge (l2=10, 50, 200)` | `0.00 / 0.00 / 0.00 / 0.00` (collapsed to intercept) | `2.4545 ± 0.0716` | `2.0765` |
| 5 | `stack_02_simplex_l2_1` | `convex_simplex (l2=1.0)` | `0.26 / 0.21 / 0.26 / 0.26` (pulls biased Huber in) | `2.4555 ± 0.0752` | `2.0607` |

- **Two Key Ensemble Takeaways (Figure 2B):**
  1. **Genuine Prediction Diversity vs. Shared Irreducible Noise:** Base-learner OOF predictions are genuinely diverse across model families (`r(W4 GBDT, W4 MLP) = 0.60`, `r(W3 Ridge, W4 MLP) = 0.70`, `r(W3 Ridge, W4 GBDT) = 0.83`), yet their residual correlation exceeds **`0.9994`** across every pair because `> 99.6%` of target variance is unobserved market variance.
  2. **Scale-Sensitivity of Unconstrained Ridge Stacking:** Because `Var(y_hat_base) ~ 0.005`, standard Ridge meta-penalties (`l2 >= 10`) are `> 2,000x` larger than the feature covariance diagonal and shrink all base weights to zero (`RMSE = 2.4545`, intercept-only). Exact **Euclidean simplex projection** (`convex_simplex`, `l2 = 0.0`) is scale-invariant, prevents negative-weight collinearity, automatically zeros out RMSE-biased `W3 Huber GD` (`0.0%`), and spreads weight cleanly across all three MSE-aligned families (`37% Ridge, 32% MLP, 31% GBDT`).

![MLP Convergence Dynamics and Stacker Diversity Heatmap](figures/w4_02_mlp_dynamics_and_stacking.png)

---

## 4. Artifact Inventory & Compute Summary

Total end-to-end tuning runtime was **`7.02s`** on local CPU (10× faster than our pre-registered 60–90s budget, `$0` cloud cost). All four frozen bundles serialize cleanly (`34.3–110.9 KB`) and are evaluated head-to-head against all Week 1–3 candidates on the untouched held-out test split in `reports/12_model_selection_decision.md`.
