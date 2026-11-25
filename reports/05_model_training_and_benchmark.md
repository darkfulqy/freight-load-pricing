# Week 2 Build Report: First Regression Model Training & Benchmark

**Project:** Freight Load Pricing — Pre-Posting (`quote-time`) Rate Prediction  
**Target:** `agreed_rate_per_mile` (`USD/mile`, net of platform fee)  
**Scope:** Task 2 (Build — First Regression Model Training)  
**Reproduce:** `.venv/bin/python -m src.train` (exports deterministic model artifacts and prints all tables below)

---

## 1. Executive Summary

We trained two default-hyperparameter regression models strictly on the cleaned Week 1 training split (`n = 1,921`, `SEED = 42`, `8` legal `QUOTE_TIME_FEATURES` encoded into `39` leakage-safe columns) using pure-NumPy gradient descent implementations:

1. **Regularized Linear Regression (`gd_ridge`):** L2-regularized linear model trained via **batch gradient descent in parameter space** (`l2_reg = 1.0`, `learning_rate = 0.05`, `max_iter = 2000`, `tol = 1e-8`). Converged cleanly at iteration `970` (`final_grad_norm = 9.91e-09`), matching the exact closed-form Ridge optimum to `3.36e-08`.
2. **Gradient-Boosted Decision Trees (`gbdt`):** Exact-split CART regression tree ensemble trained via **functional gradient descent** with canonical default hyperparameters (`n_estimators = 100`, `learning_rate = 0.1`, `max_depth = 3`, `min_samples_split = 2`, `min_samples_leaf = 1`).

**Headline Validation Result (`n = 479`, untouched during fitting):**
- **GD Ridge** achieves the **best Validation RMSE (`2.4938 USD/mile`)**, beating the Week 1 Heuristic (`2.5516`) by **`-0.0578 USD/mile` (`-2.27%`)**, achieving the **only positive validation `R^2` (`+0.0038`)**, slashing **`P90 |Error|` by `-0.4556 USD/mile` (`-10.76%`, from `4.2340` to `3.7784`)**, and eliminating `99.5%` of the heuristic's systematic under-quoting bias (`-0.5128 -> -0.0023 USD/mile`). Because L2 loss targets the conditional mean (`$4.27`) rather than the median (`$3.67`) on a right-skewed target, GD Ridge trades `+0.0279 USD/mile` in `MAE` (`2.1347` vs `2.1068`).
- **Default GBDT** achieves `Validation RMSE = 2.5314 USD/mile` (`R^2 = -0.0264`) and `MAE = 2.1311 USD/mile`, improving marginally over the heuristic on RMSE (`-0.0202`) and mispriced share (`75.16%` vs `76.20%`) **but clearly overfitting training noise**: training RMSE plunges to `2.2495` (`train R^2 = +0.1821`), creating a **`+0.2819 USD/mile` generalization gap** and degrading both 5-fold Stratified CV (`RMSE = 2.5598`) and Expanding-Window CV (`RMSE = 2.5638`) below both GD Ridge and the Week 1 heuristic.

---

## 2. Default Hyperparameters & Pipeline Configuration

All preprocessing parameters (numeric medians, standardization moments, and categorical vocabularies) are fit strictly inside each training fold by `src/features.py` (`QuoteFeaturePreprocessor`). Zero-filling is never used; missing numeric entries receive the training median plus an explicit `<col>__is_missing` binary indicator, and unseen categories map safely to all-zero indicators.

| Model | Implementation (`src/models.py`) | Default Hyperparameters | Optimization Method | Encoded Features |
| :--- | :--- | :--- | :--- | :---: |
| **Heuristic Baseline** | `src.baseline.fit_baseline` | Week 1 frozen 3-stage shrunk rate card (`L1` median anchor) | Closed-form shrunk offsets | 8 raw quote cols |
| **GD Ridge (`gd_ridge`)** | `GradientDescentRidgeRegressor` | `l2_reg=1.0`, `learning_rate=0.05`, `max_iter=2000`, `tol=1e-8` | Batch gradient descent on `(1/2n)||Xw+b-y||^2 + (l2/2)||w||^2` | 39 |
| **Default GBDT (`gbdt`)** | `GradientBoostedTreesRegressor` | `n_estimators=100`, `learning_rate=0.1`, `max_depth=3`, `min_samples_split=2`, `min_samples_leaf=1` | Functional gradient descent (exact MSE CART trees) | 39 |

---

## 3. Validation & Cross-Validation Comparison Tables

### 3.1 Held-Out Validation Set (`n = 479`, `SEED = 42`, Untouched During Fitting)

| Model | Val MAE (`USD/mi`) | Val RMSE (`USD/mi`) | Val `R^2` | Val MedAE (`USD/mi`) | Val P90 `\|Err\|` (`USD/mi`) | Mean Bias (`USD/mi`) | Mispriced `> $1.00` | Train RMSE (`USD/mi`) | Gen. Gap (`Val - Tr` RMSE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Constant Train Median (`$3.67`) | 2.1096 | 2.5704 | -0.0583 | 1.8500 | 4.4720 | -0.6035 | 75.57% | 2.5582 | +0.0122 |
| Constant Train Mean (`$4.27`) | 2.1406 | 2.4986 | -0.0000 | 2.1321 | 3.8741 | -0.0056 | 77.04% | 2.4874 | +0.0112 |
| **Week 1 Heuristic Baseline (L1)** | **2.1068** | 2.5516 | -0.0429 | **1.8309** | 4.2340 | -0.5128 | 76.20% | 2.5364 | +0.0152 |
| **GD Ridge (Default L2)** | 2.1347 | **2.4938** | **+0.0038** | 2.1414 | **3.7784** | **-0.0023** | 75.99% | 2.4827 | **+0.0111** |
| **Default GBDT (100 Trees)** | 2.1311 | 2.5314 | -0.0264 | 2.0746 | 3.9830 | -0.0079 | **75.16%** | 2.2495 | +0.2819 |

*Notes:* Metric-first definitions follow `src/cv.py:compute_regression_metrics`. Positive bias = over-quoting; negative bias = under-quoting. `constant_mean` achieves `R^2 ≈ 0.0000` by construction; GD Ridge is the sole model beating both constant benchmarks and the Week 1 heuristic on validation RMSE and `P90 |Err|`.

### 3.2 Dual-Track Cross-Validation on Training Split (`n = 1,921`)

| CV Track (`train`, `n = 1,921`) | Model | CV MAE (`mean ± std`) | CV RMSE (`mean ± std`) | CV `R^2` (`mean ± std`) | CV Mispriced `> $1.00` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **5-Fold Stratified CV** (Primary) | Heuristic Baseline | **2.0783 ± 0.0383** | 2.5400 ± 0.0581 | -0.0432 ± 0.0241 | **74.54%** |
| **5-Fold Stratified CV** (Primary) | **GD Ridge (Default)** | 2.1221 ± 0.0283 | **2.4871 ± 0.0372** | **-0.0002 ± 0.0025** | 77.20% |
| **5-Fold Stratified CV** (Primary) | Default GBDT | 2.1663 ± 0.0208 | 2.5598 ± 0.0337 | -0.0596 ± 0.0039 | 76.68% |
| **5-Split Expanding-Window CV** (`load_id` ordered) | Heuristic Baseline | **2.0404 ± 0.0842** | 2.5187 ± 0.0735 | -0.0571 ± 0.0198 | **73.50%** |
| **5-Split Expanding-Window CV** (`load_id` ordered) | **GD Ridge (Default)** | 2.0734 ± 0.0784 | **2.4542 ± 0.0746** | **-0.0034 ± 0.0039** | 76.22% |
| **5-Split Expanding-Window CV** (`load_id` ordered) | Default GBDT | 2.1558 ± 0.0623 | 2.5638 ± 0.0709 | -0.0957 ± 0.0404 | 76.46% |

### 3.3 Expanding-Window Chronological Fold Stability (`load_id` Proxy)

| Fold | `n_train` (`urgent`) | `n_valid` (`urgent`) | Heuristic RMSE (`USD/mi`) | GD Ridge RMSE (`USD/mi`) | Default GBDT RMSE (`USD/mi`) | Best Model |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 672 (4) | 249 (1) | 2.468 | **2.383** | 2.494 | GD Ridge |
| 2 | 921 (5) | 249 (2) | 2.480 | **2.421** | 2.570 | GD Ridge |
| 3 | 1,170 (7) | 249 (1) | 2.525 | **2.444** | 2.602 | GD Ridge |
| 4 | 1,419 (8) | 249 (3) | 2.644 | **2.580** | 2.658 | GD Ridge |
| 5 | 1,668 (11) | 253 (1) | 2.476 | **2.443** | 2.494 | GD Ridge |

**Key Takeaway:** GD Ridge wins **5 out of 5** chronological expanding-window folds on RMSE, while default GBDT finishes last on **5 out of 5** folds — confirming both chronological stability and severe small-sample variance blow-up in unregularized boosting.

---

## 4. Optimization, Overfitting & Learned Signal Diagnostics

### 4.1 Batch Gradient Descent Convergence (`gd_ridge`)

- **Convergence:** Reached `tol = 1e-8` at iteration **`970 / 2000`** with `initial_loss = 3.0935 -> final_loss = 3.0861`, `initial_grad_norm = 0.258 -> final_grad_norm = 9.91e-09`.
- **Closed-Form Verification:** Maximum absolute parameter discrepancy against the analytical Ridge solution `(X^T X / n + l2_reg * I)^(-1) (X^T y / n)` is **`3.36e-08`**, verifying exact numerical convergence of the gradient descent optimizer.
- **Top Learned Weights (Intercept `b = 4.2683 USD/mile`):**
  1. `hours_to_pickup`: **`-0.0683`** (largest magnitude; matches Week 1 EDA's sole significant negative lead-time slope)
  2. `lane_distance_miles`: **`+0.0365`** (mild positive haul-length slope)
  3. `origin_market=<missing>`: `+0.0178`
  4. `equipment_type=Flatbed`: `-0.0164`
  5. `lane_distance_miles__is_missing`: `-0.0143`
  - Strong L2 shrinkage appropriately dampens sparse one-hot noise (`|w| < 0.018` across all categorical indicators), keeping `train R^2 = +0.0038` aligned with `valid R^2 = +0.0038`.

### 4.2 Functional Gradient Descent Overfitting (`gbdt`)

- **Staged Boosting Trajectory (`1..100` trees):** Training RMSE falls monotonically from `2.4827` (tree 1) to `2.2495` (tree 100), whereas validation RMSE hits its minimum at **iteration `1` (`2.4987 USD/mile`)** and rises steadily to `2.5314 USD/mile` by iteration `100` (`+0.2819 USD/mile` generalization gap; visualized in `reports/figures/w2_01_optimization_and_overfitting.png`).
- **Split-Selection Bias Toward Noisy Continuous Columns:** Top impurity-gain importances are `load_weight_lbs` (**`27.75%`**, despite univariate `r = -0.0111, p = 0.3143`), `lane_distance_miles` (`24.70%`), and `hours_to_pickup` (`23.51%`). Because CART evaluates ~`1,800` candidate thresholds on continuous weight per node versus `1` split on a binary indicator, default depth-3 boosting memorizes random residual fluctuations in weight and distance.

---

## 5. Trained Model Artifacts & Governance Verification

All model artifacts are serialized as portable, human-inspectable JSON files (`TrainedModelBundle` in `src/models.py`) combining the fitted `QuoteFeaturePreprocessor`, estimator parameters, and training metadata — avoiding binary `pickle` security risks.

| Artifact Path | Size | Contents | Round-Trip Prediction Parity (`max \|diff\|` on `valid`) |
| :--- | :---: | :--- | :---: |
| `artifacts/models/gd_ridge_v1.json` | ~22 KB | Preprocessor + 39 GD Ridge weights, intercept, convergence curve | `0.0` |
| `artifacts/models/gbdt_v1.json` | ~235 KB | Preprocessor + 100 serialized CART trees, feature importances, staged loss | `0.0` |
| `artifacts/models/week2_benchmark_summary.json` | ~42 KB | Full dual-track CV, train/valid metrics, stationarity audit, diagnostics | N/A |

### Safety & Leakage Verification
- **Zero Holdout Access:** Verified across `src/features.py`, `src/cv.py`, `src/models.py`, `src/train.py`, and `src/error_analysis.py` by static AST audit (`tests/e2e/test_tier2_boundaries.py`).
- **Leakage Rejection:** Passing `finance_settlement_code`, `carrier_bids_received`, `load_id`, or `agreed_rate_per_mile` into `QuoteFeaturePreprocessor` raises `ValueError` (verified in `tests/test_unit_week2.py`).
- **Unseen Inputs & Escalation Hook:** `TrainedModelBundle.predict_with_escalation_flags()` handles unseen markets/equipment, all-NaN rows, and empty frames cleanly while preserving Week 1's `urgent (< 2h)` and `>= 3` missing feature escalation flags (`7 / 479 = 1.46%` escalated on `valid`).
