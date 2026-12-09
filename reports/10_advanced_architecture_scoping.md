# Week 4 — Advanced Architecture Scoping & Experiment Plan

- **Project:** Freight Load Pricing — Quote-Time Rate Prediction (`USD/mile`)
- **Stage:** Week 4 · Advanced Modeling — Task 4.1 (`Research: Advanced Architecture Scoping`)
- **Current Champion (Week 3):** `w3_gd_ridge_enriched_v1` (47 quote-time features, `l2_reg=3.0`, Expanding-Window CV `RMSE = 2.4518 ± 0.0727 USD/mile`)
- **Current Gradient-Boosted Baseline (Week 3):** `w3_gbdt_regularized_v1` (`n_estimators=15, max_depth=1, lr=0.03, reg_lambda=25.0`, Expanding-Window CV `RMSE = 2.4533 ± 0.0740 USD/mile`; Week 2 unregularized GBDT `RMSE = 2.5638 USD/mile`)
- **Governance Rule:** All diagnostic numbers below are computed strictly on the training partition (`n = 1,921`, `SEED = 42`) and its walk-forward Expanding-Window OOF predictions (`n_oof = 1,249`). The held-out model-selection split (`valid`, `n = 479`) is untouched during scoping and tuning; the final capstone holdout (`freight_load_pricing_holdout.csv`) remains programmatically sealed (`HoldoutSealedError`) through Weeks 4–5 for Week 6 Final Evaluation & Handoff.

---

## 1. Executive Summary & Scoping Thesis

Across Weeks 2–3, linear regularization (`W3 GD Ridge Enriched`, 47 quote-time features) outperformed both the operational heuristic baseline (`-0.0668 USD/mile` Expanding-Window CV RMSE, paired bootstrap `P = 100%`) and our heavily regularized tree baseline (`W3 Regularized GBDT`, `2.4533 USD/mile`). However, Week 3 Code Review exposed two unresolved technical questions that directly frame Week 4:

1. **Why did `W3 Regularized GBDT` collapse onto a single feature (`feature_idx = 4`) across all 15 trees?** Our pre-experiment audit reveals that `feature_idx = 4` (`hours_to_pickup`) captured `100%` of split gain not because other features are completely inert, but because of four interacting structural bottlenecks (large initial gain gap + slow residual decay, CART monotonic-transform tie-breaking, depth-1 stump rigidity, and `min_samples_leaf = 60` blocking rare spot regimes).
2. **Can a smooth neural network (`MLP`), a de-collapsed stochastic tree / linear-residual hybrid (`Ridge + GBDT`), or an out-of-fold stacked ensemble extract nonlinear or interaction signal that linear and collapsed-tree models miss — or have we already reached the Bayes noise floor of the 8 quote-time columns?**

This document pre-registers four falsifiable hypotheses, four pure-NumPy candidate architectures, systematic zero-leakage tuning grids, explicit complexity-adjusted promotion gates, and a CPU compute budget (< 2 minutes end-to-end) **before** training any Week 4 model.

---

## 2. Residual Error & Tree-Collapse Diagnostics (Train-Only, `n_oof = 1,249`)

### 2.1 Root-Cause Post-Mortem of `W3 Regularized GBDT` Feature Collapse

Auditing `artifacts/models/w3_gbdt_regularized_v1.json` confirms that all 15 depth-1 stumps split exclusively on `feature_names[4] = hours_to_pickup`, cycling across only three thresholds (`30.80h`, `32.32h`, `46.83h`). Four quantitative mechanisms caused this collapse:

| Mechanism | Quantitative Evidence (`n_train = 1,921`, 47 features) | Direct Modeling Consequence |
| :--- | :--- | :--- |
| **1. Initial Gain Gap + Slow Decay** | Pre-Tree-1 gain of `hours_to_pickup` is `50.1041` vs. #2 non-lead-time feature `lane_distance_miles` (`20.1047`, a `2.49x` gap). At `lr = 0.03` and `reg_lambda = 25.0`, gain decays only `~4.8%/tree`, leaving `hours_to_pickup` at `23.2535 > 20.0572` even after Tree 15. | Secondary features (`lane_distance_miles`, `load_weight_lbs`) cannot win a split until **Tree 19** and **Tree 28**, respectively. |
| **2. CART Monotonic Tie-Breaking** | `eng__log1p_hours_to_pickup` (`idx=39`) and `eng__inv_hours_plus2` (`idx=40`) are strictly monotonic transforms of `hours_to_pickup` (`idx=4`) with identical split gain (`50.1041`). `_fit_cart_tree` breaks ties strictly by lowest index (`cand_gain > best_gain + 1e-12`). | All engineered nonlinear lead-time signals are shadowed by raw index `4` inside CART splits. |
| **3. Depth-1 Stumps Without Column Subsampling** | `max_depth = 1` and `colsample_bytree = 1.0` evaluate all 47 features greedily at every root and forbid depth-2 interaction children. | Zero capacity to learn pairwise interactions (e.g., `lane_distance_miles x hours_to_pickup`). |
| **4. Leaf-Size Floor Blocking Rare Regimes** | `min_samples_leaf = 60` strictly disqualifies binary indicators with `< 60` positives (`eng__is_urgent_lt_2h`, `n_pos = 12`; `Tuesday`, `n_pos = 58`). | GBDT underpredicts `Urgent <2h` train OOF (`bias = -0.1634 USD/mile` vs. Ridge `-0.0081 USD/mile`). |

### 2.2 Residual Structure Left Behind by Week 3 Models (Expanding OOF, `n = 1,249`)

Inspecting strictly out-of-fold training residuals (`y - y_hat`, target `mean = 4.2962`, `std = 2.4534 USD/mile`) reveals **both** weak exploitable structure and a sobering signal-to-noise reality:

| Diagnostic Signal (Train Expanding OOF) | `W3 GD Ridge` | `W3 Reg. GBDT` | Architectural Implication |
| :--- | :---: | :---: | :--- |
| Prediction dispersion `std(y_hat)` (`USD/mile`) | `0.0764` | `0.0620` | Signal variance is `< 0.1%` of target variance (`R² ~ 0.003`); aggressive regularization is mandatory. |
| Prediction corr vs. Residual corr (`Ridge` vs. `GBDT`) | `r(y_hat) = 0.7371` | `r(resid) = 0.9998` | Moderate prediction diversity exists (`r = 0.74`), yet residual variance is overwhelmingly shared noise. |
| Residual skewness / excess kurtosis | `+0.5632 / -0.8195` | `+0.5625 / -0.8244` | Right-skewed spot tail + flat mid-range; smooth bounded activations & Huber loss warrant testing. |
| `lane_distance_miles x hours_to_pickup` residual corr | `-0.0541` | `-0.0538` | Strongest unmodeled pairwise interaction (`|z| ~ 1.8` on `n ~ 1,100`); testable by depth-2 trees & MLP. |
| `hours_to_pickup` residual linear / quadratic corr | `-0.0304 / +0.0297` | `-0.0418 / +0.0295` | Weak residual curvature in lead time that 3-threshold stumps leave behind. |
| `load_weight_lbs` linear / `weight x distance` corr | `-0.0355 / +0.0290` | `-0.0323 / +0.0288` | Subtle physical interaction candidate for multi-feature architectures. |
| `Spot <48h` OOF (`n = 357`, `mean_y = 4.5370`) bias | `-0.2115` | `-0.2415` | Both models slightly under-react to short-notice spot premiums. |
| `Missing >=2 quote features` OOF (`n = 99`) bias | `-0.2622` | `-0.3057` | Sparse quotes carry systematically higher spot rates (`$4.52/mi`). |
| `Intermodal` OOF (`n = 55`, train `n = 87, std = 2.7523`) | `bias = -0.0851`, `RMSE = 2.7028` | `bias = -0.0906` | Highest-variance equipment class (`std = 2.75`). Explains Week 3's `-0.63` valid (`n=28`) bias as mostly small-sample variance (`SE = 2.75/sqrt(28) = 0.52 USD/mi`) atop a modest `+$0.19/mi` true premium — **do not** hard-code an unregularized intercept shift without CV proof! |

---

## 3. Falsifiable Hypotheses & Pre-Registered Decision Gates

| ID | Hypothesis | Concrete Test | Falsification / Rejection Criterion |
| :---: | :--- | :--- | :--- |
| **H1 (Neural Net)** | A compact, strongly regularized pure-NumPy **MLP** (SiLU/Tanh, AdamW weight decay, dropout, optional linear residual skip, inner chronological early stopping) captures smooth lead-time curvature and `distance x lead_time` interactions without CART collapse. | Systematic grid search on Expanding-Window CV (`gap=0`), checking convergence, finite-difference gradient accuracy (`< 1e-6`), and OOF slice bias. | Reject as champion if CV RMSE fails to beat `W3 GD Ridge` (`2.4518`) by at least **`0.030 USD/mile`** or bootstrap `P(better) < 0.90`. |
| **H2 (De-Collapsed Trees & Hybrid)** | Adding feature subsampling (`colsample_bytree < 1.0`), row subsampling, deeper trees (`max_depth=2`), or fitting trees on **Ridge residuals** (`Ridge + GBDT` hybrid) breaks `feature_idx=4` collapse and improves over `W3 Regularized GBDT` (`2.4533`). | Audit distinct split feature count & top-1 split share (target: `>= 5` features, top-1 `< 50%`) and compare Expanding CV RMSE vs. W3 GBDT and W3 Ridge. | Reject as champion if CV RMSE fails to beat `W3 GD Ridge` by **`>= 0.015 USD/mile`** (single tuned GBDT) or **`>= 0.030 USD/mile`** (two-stage hybrid) at `P >= 0.90`. |
| **H3 (OOF Stacked Ensemble)** | A zero-leakage **Out-of-Fold Stacked Ensemble** combining 4 diverse model families (`W3 GD Ridge`, `W3 Huber GD`, `W4 Tuned Stochastic GBDT`, `W4 Tuned MLP`) via simplex-constrained convex blending or L2 Ridge meta-learning reduces variance and P90 tail error. | Strictly nested inner-Expanding-CV OOF meta-fitting inside every outer fold; audit base residual correlation matrix and meta-weight stability. | Reject as champion if CV RMSE fails to beat `W3 GD Ridge` by **`>= 0.030 USD/mile`** at `P >= 0.90` OR degrades P90 absolute error by `> 0.02 USD/mile`. |
| **H4 (SNR Ceiling / Parsimony)** | If all three expressive families (MLP, Stochastic/Hybrid GBDT, Stacked Ensemble) converge within `< 0.015 USD/mile` of `W3 GD Ridge`, then the residual variance is fundamentally **feature-limited (unobserved spot supply/demand)** rather than model-capacity-limited, making parsimonious `W3 GD Ridge` the scientifically correct production choice. | Confirm via head-to-head Expanding CV (`gap=0` and `gap=10`), 5-fold Stratified CV, and one-shot evaluation on untouched `valid (n=479)` with paired bootstrap 95% CIs and MDE power analysis. | Overturned only if an advanced architecture passes its pre-registered complexity gate AND holds up on untouched `valid (n=479)`. |

### Pre-Registered Complexity & Power Rules
- **Primary Selection Metric:** 5-Window Expanding-Window CV **RMSE (`USD/mile`, `gap=0`)**, cross-checked with `gap=10` temporal lag sensitivity, 5-fold Stratified CV RMSE, `P90 |error|`, and `bias`.
- **Complexity Promotion Thresholds:**
  - Single tuned tree (`W4 Tuned GBDT`): must beat `W3 GD Ridge` by `>= 0.015 USD/mile` AND `P(better) >= 0.90`.
  - Higher-complexity serving models (`MLP`, `Ridge+GBDT Hybrid`, `Stacked Ensemble`): must beat `W3 GD Ridge` by `>= 0.030 USD/mile` AND `P(better) >= 0.90`, with no `> 0.02 USD/mile` regression on `P90 |error|`.
- **Statistical Power / MDE Awareness:** On `n_oof = 1,249` (`std ~ 2.45`), correlated model comparisons with `r_resid ~ 0.999` can detect tiny `~0.003–0.010 USD/mile` differences, whereas on `valid (n = 479)` or `Urgent <2h (n = 12)` wide bootstrap CIs must be flagged explicitly as underpowered rather than over-interpreted.
- **Production Autonomous Gate (Unchanged):** `R² >= 0.25` remains required before autonomous quoting; below that threshold, the selected champion ships strictly in shadow/human-assisted mode with Week 3 escalation guardrails.

---

## 4. Chosen Candidate Architectures & Systematic Search Space

All implementations strictly adhere to our repository contract (`numpy`, `pandas`, `matplotlib`, Python stdlib only — zero external ML frameworks) and serialize cleanly through `TrainedModelBundle` JSON schemas:

| Candidate Architecture | Module & Class | Why It Targets Tree/Linear Blind Spots | Systematic Hyperparameter Search Space (Train Expanding CV Only) |
| :--- | :--- | :--- | :--- |
| **1. W4 Tuned Stochastic GBDT** | `src/models.py :: GradientBoostedTreesRegressor` (extended with `subsample`, `colsample_bytree`, `random_state`) | Directly breaks `feature_idx=4` collapse via feature subsampling, row subsampling, and depth-2 interaction splits while retaining L2 leaf shrinkage. | `18` structured configs spanning `max_depth ∈ {1, 2}`, `n_estimators ∈ {30, 50}`, `lr ∈ {0.02, 0.03}`, `colsample_bytree ∈ {0.35, 0.55, 1.0}`, `subsample ∈ {0.8, 1.0}`, `min_samples_leaf ∈ {25, 45, 60}`, `reg_lambda ∈ {25.0, 50.0, 100.0}`. |
| **2. W4 Regularized Tabular MLP** | `src/advanced_models.py :: MLPRegressor` | Smooth, differentiable nonlinear representations across all 47 features simultaneously; optional ResNet-style linear skip (`W_skip x + MLP(x)`) lets network smoothly deviate from Ridge only where data supports it. | `16` structured configs spanning `hidden_dims ∈ {(16,), (32,), (32, 16)}`, `activation ∈ {silu, tanh}`, `weight_decay ∈ {0.05, 0.20, 0.50}`, `dropout ∈ {0.0, 0.2}`, `use_skip ∈ {False, True}`, `loss ∈ {mse, huber}`, AdamW + cosine LR + inner chronological early stopping (`val_fraction=0.15`, `patience=15`). |
| **3. W4 Linear-Residual GBDT Hybrid** | `src/advanced_models.py :: LinearResidualGBDTRegressor` | Fits `W3 GD Ridge` (`l2=3.0`) first so trees never waste capacity re-learning monotonic `hours_to_pickup` effects; Stage-2 stochastic GBDT models strictly residual interactions (`r = y - y_hat_ridge`). | `8` structured configs on Stage-2 residual GBDT: `max_depth ∈ {1, 2}`, `n_estimators ∈ {15, 30}`, `lr ∈ {0.02, 0.03}`, `colsample_bytree ∈ {0.5, 0.8}`, `min_samples_leaf ∈ {30, 60}`, `reg_lambda ∈ {40.0, 100.0}`. |
| **4. W4 Out-of-Fold Stacked Ensemble** | `src/advanced_models.py :: StackedEnsembleRegressor` | Aggregates 4 structurally distinct base families (`W3 GD Ridge`, `W3 Huber GD`, `W4 Tuned GBDT`, `W4 Tuned MLP`) using strictly nested inner-Expanding-CV OOF meta-features (zero target/fold leakage); also exposes base-model disagreement std for Week 5 uncertainty. | `6` meta-learner configs comparing **Simplex Convex Blend** (`w >= 0, sum(w) = 1`, shrinkage `l2 ∈ {0.0, 1.0, 10.0}`) vs. **L2 Ridge Stacker** (`meta_l2 ∈ {10.0, 50.0, 200.0}`) vs. equal-weight reference. |

---

## 5. Compute Budget & Execution Plan

Because `X_train` is compact (`1,921 x 47`, `< 1 MB` in float64 — fully resident in CPU L2 cache), pure-NumPy implementations execute deterministically on a single local CPU core with zero GPU expenditure:

| Experiment Stage | Search Configs | Inner/Outer Fits | Parameter Scale | Est. CPU Runtime | Risk & Mitigation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Tuned Stochastic GBDT Grid** | `18` configs × 5 splits | `90` tree ensembles | `30–50` trees (`depth <= 2`) | `~15–25 s` | Overfitting on depth-2 splits -> enforce `reg_lambda >= 25` & `min_samples_leaf >= 25`. |
| **2. Regularized MLP Grid** | `16` configs × 5 splits | `80` neural nets | `785 – 2,129` weights | `~8–15 s` | Optimization instability / gradient bugs -> verify exact analytical vs. finite-difference gradients (`< 1e-6`) in unit tests before tuning; clip grad norm at `5.0`. |
| **3. Ridge + GBDT Residual Hybrid** | `8` configs × 5 splits | `40` two-stage fits | `48` linear + `15–30` trees | `~6–10 s` | Stage-2 fitting noise -> enforce heavy Stage-2 L2 (`reg_lambda >= 40`) and verify Stage-2 CV improvement over Stage-1 alone. |
| **4. Nested OOF Stacked Ensemble** | `6` meta-configs (5 outer × 3 inner splits) | `4` base families × `20` nested fits | `4` meta-weights + base models | `~12–20 s` | Meta-learner leakage or negative-weight collinearity -> compute `Z_oof` strictly inside each outer training fold; test simplex constraint (`w >= 0, sum=1`). |
| **5. Head-to-Head Selection, Bootstrap (`B=2000`), Figures & 20-Perm Shuffle Audit** | `10` final models + 4 figures | `10` evaluations + `20` label shuffles | Full artifact suite | `~15–20 s` | Holdout leakage -> automated Gate 7 AST check guarantees `freight_load_pricing_holdout.csv` stays untouched (`HoldoutSealedError`). |
| **Total End-to-End Budget** | **`48` tuned configs + `10` final evals** | **Deterministic (`SEED=42`)** | **Zero external GPU/cloud cost (`$0`)** | **`~60–90 s` wall-clock** | Fully reproducible via `src.train_week4` & `src.evaluate_week4`. |

---

## 6. Data Governance & 6-Week Holdout Protection Charter

- **Split Hygiene:** All feature engineering statistics (`EngineeredFeaturePreprocessor`), architecture tuning, inner early stopping, and stacking meta-weights are fit strictly inside `train (n = 1,921)`.
- **Task 4.3 Evaluation Split:** Head-to-head model selection across all 10 Week 1–4 candidates is executed **once** on the untouched stratified held-out test partition (`valid`, `n = 479`, `SEED = 42`), paired with `B = 2,000` paired bootstrap CIs and explicit MDE power flags.
- **Why `freight_load_pricing_holdout.csv` Stays Sealed Until Week 6:** Because this internship continues into **Week 5 (`Robustness & Fairness`: uncertainty estimation, sparse-lane stress tests, abstention calibration)** and concludes with **Week 6 (`Evaluation & Handoff`: Final Evaluation Design & Final Model Evaluation)**, unsealing the final holdout file in Week 4 would permanently invalidate our Week 6 capstone evaluation. Keeping `load_holdout()` sealed preserves a true one-shot final exam for Week 6.
