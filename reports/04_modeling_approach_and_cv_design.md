# Week 2 Design Doc: Modeling Approach Selection & Cross-Validation Design

**Project:** Freight Load Pricing — Pre-Posting (`quote-time`) Rate Prediction  
**Target:** `agreed_rate_per_mile` (`USD/mile`, net of platform fee)  
**Scope:** Task 1 (Research — Modeling Approach Selection)  
**Data Governance:** Strictly limited to the Week 1 training split (`n = 1,921`, `SEED = 42`) derived from `freight_load_pricing_train.csv`. The Week 1 validation split (`n = 479`) is held untouched for final benchmark evaluation and error slicing; the Week 4 holdout CSV remains sealed.

---

## 1. Decision Context Grounded in Week 1 Findings

Before choosing candidate model families and validation mechanics, five empirical facts from Week 1 (`reports/01_problem_framing_and_data_audit.md`, `reports/02_eda_and_feature_ranking_writeup.md`, `reports/03_heuristic_baseline_scorecard.md`) constrain the modeling problem:

1. **Strict Causal Feature Boundary (`8` Quote-Time Inputs Only):** Only `QUOTE_TIME_FEATURES` (`load_weight_lbs`, `lane_distance_miles`, `hours_to_pickup`, `origin_market`, `destination_market`, `equipment_type`, `day_of_week_posted`, `shipper_tier`) exist before a load is posted. Post-outcome settlement leakage (`finance_settlement_code`, `eta^2 = 0.5795`) and post-posting bid counts (`carrier_bids_received`) are excluded in code.
2. **Low Marginal Signal-to-Noise Ratio & Right-Skewed Target:** Across `train` (`n = 1,921`), `agreed_rate_per_mile` spans `[1.00, 10.14]` USD/mile with strong right skew (`skew = +0.566`; `mean = 4.268`, `median = 3.670`, `std = 2.488`). Only `hours_to_pickup` exhibits a statistically consistent univariate association (`Spearman rho = -0.0576`, `p = 0.0170`; `log1p(hours_to_pickup)` `r = -0.0599`). Every other quote-time feature explains `< 0.7%` marginal variance. High-capacity models therefore carry severe overfitting risk unless regularized.
3. **High Row-Level Missingness (MCAR-like):** `40.29%` of training rows (`774 / 1,921`) miss at least one quote-time feature (`6.5%–8.0%` per column, except `equipment_type = 0%`). Missingness shows no systematic target bias (`eta^2 <= 0.0009`). Zero-filling is strictly banned because replacing missing `hours_to_pickup` with `0` falsely triggers the `< 2.0h` urgent regime.
4. **Severe Sparsity & Rare Urgent Tail:** Four categorical columns are `~78%` dominated by a single level (`Southeast`, `Monday`, `Enterprise`), `25 / 36` origin-destination lanes have `< 10` training rows (with `Northeast -> Midwest` unseen in `train` and `3` rows in `valid`), and `urgent (< 2.0h)` loads represent only `n = 12` training rows (`0.62%`) and `n = 3` validation rows.
5. **Metric-First Loss Tension:** Week 1's L1-anchored heuristic baseline (`src/baseline.py`) achieves `MAE = 2.1068 USD/mile` and `RMSE = 2.5516 USD/mile` on `valid`, but carries a `-0.5128 USD/mile` systematic under-quoting bias because its median anchor (`$3.67`) sits `$0.60` below the mean (`$4.27`). Comparing L2-optimized models against this L1 baseline will directly quantify the MAE-vs-RMSE/bias trade-off.

---

## 2. Candidate Modeling Strategies

To progress methodically from the Week 1 heuristic scorecard to production-grade ML without jumping blindly into black-box tuning, we framed six competing modeling strategies:

| Strategy | Objective / Mechanism | Strengths for Freight Pricing | Key Risks on This Dataset | Week 2 Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **1. Heuristic 3-Stage Rate Card** (`src/baseline.py`) | L1 median anchor + empirical-Bayes shrunk lead-time & additive rate-card offsets | Zero variance blow-up, explicit `< 2h` uplift, transparent escalation hooks | `-0.51 USD/mi` mean under-quoting bias; cannot capture multi-feature interactions; hard-coded bin boundaries | **Benchmark Control** (Week 1 reference) |
| **2. Regularized Linear Regression — L2 Ridge via Batch Gradient Descent** (`GradientDescentRidgeRegressor`) | Parameter-space gradient descent minimizing sample-normalized MSE + `(l2_reg / 2) * ||w||_2^2` (intercept unpenalized) | Convex, globally optimal, numerically transparent via loss/gradient curves; strong L2 shrinkage stabilizes collinear one-hot + missingness indicators; fixes mean bias & RMSE | Linear additivity cannot model sharp `< 2h` lead-time cliffs or lane x equipment interactions without feature engineering; L2 loss penalizes low-rate MAE under right skew | **Selected (First-Pass Model 1)** |
| **3. Gradient-Boosted Decision Trees — GBDT** (`GradientBoostedTreesRegressor`) | Functional gradient descent fitting sequential exact-split CART trees to negative squared-error gradients | Captures nonlinear thresholds (e.g., `hours_to_pickup` regimes) and high-order feature interactions automatically; industry standard for tabular pricing | High variance under low SNR with default hyperparameters (`100` trees, `max_depth=3`, `min_samples_leaf=1`); CART split-selection bias favors noisy continuous columns (`load_weight_lbs`) | **Selected (First-Pass Model 2)** |
| **4. Random Forest / Bagged CART** | Variance-reducing bootstrap ensemble of parallel regression trees | Lower overfitting risk than sequential boosting in noisy regimes | Less effective at additive bias reduction; Week 2 specifically pairs a regularized linear model with a gradient-boosted tree | **Deferred to Week 3** (if GBDT variance proves intractable) |
| **5. Robust-Loss / GLM Family** (Huber, L1/Quantile Boosting, Log-Target / Gamma GLM) | Optimizes absolute/Huber error or multiplicative log-rate variance | Directly aligns with skewed `agreed_rate_per_mile` and `MAE` business metric while bounding tail blow-up | Requires custom loss tuning and inverse-link bias correction (`smearing` factor) beyond Week 2 default baselines | **Deferred to Week 3** (primary tuning candidate) |
| **6. Tabular MLP / Neural Network** | Dense layers trained via SGD/Adam with embeddings | Universal nonlinear approximator | Severely over-parameterized for `n = 1,921` noisy tabular rows with `40%` missingness; poor interpretability | **Rejected** for this data scale |

### Rationale for Chosen First-Pass Pair (Unified Gradient Descent View)

Pairing **Batch Gradient Descent L2 Ridge** (`src/models.py`) with **Functional Gradient Descent GBDT** (`src/models.py`) creates a clean, controlled scientific contrast across the bias-variance spectrum while remaining `100%` self-contained in pure NumPy/Pandas (preserving the repository's lightweight zero-external-ML-dependency contract and producing human-inspectable JSON artifacts instead of unsafe binary pickles):

1. **Same Optimization Paradigm, Opposite Capacity Regimes:** Both models minimize squared-error loss via gradient descent — GD Ridge descends in a smooth `39`-dimensional parameter space with convex L2 shrinkage (`l2_reg = 1.0`, `learning_rate = 0.05`, `tol = 1e-8`, verified to match the closed-form Ridge solution within `1e-7`), while GBDT descends in function space by adding `100` depth-3 CART trees (`learning_rate = 0.1`, `min_samples_split = 2`, `min_samples_leaf = 1`).
2. **Diagnostic Value Under Low SNR:** If GBDT substantially beats GD Ridge on validation and CV, the dataset contains genuine nonlinear or interaction signal hidden from Week 1 univariate scans. Conversely, if GD Ridge outperforms default GBDT while GBDT opens a large train-to-valid gap, we gain concrete empirical proof that variance control and loss-function alignment (rather than model complexity) are the binding bottlenecks for Week 3.
3. **Production-Safe Preprocessing Contract (`src/features.py`):** Both models consume an identical leakage-enforced `QuoteFeaturePreprocessor` fit strictly inside each training fold:
   - Enforces the 8-column `QUOTE_TIME_FEATURES` allowlist (`ValueError` on leakage, timing-suspect, ID, or target columns).
   - Imputes numeric columns (`load_weight_lbs`, `lane_distance_miles`, `hours_to_pickup`) with the **training-fold median** (never `0`) plus explicit binary `<col>__is_missing` indicators.
   - Standardizes imputed numerics (`(x - mean) / std` fit on train only) for well-conditioned batch gradient descent.
   - Encodes all 5 categoricals via deterministic sorted one-hot columns with explicit `<missing>` levels; **unseen categories at inference time map cleanly to an all-zero indicator vector** (falling back to the model intercept without raising `KeyError`, satisfying the ML engineer's 3 a.m. operational resilience requirement).
   - Preserves unclipped target values `[1.00, 10.14]` and attaches Week 1's upfront pricing-desk escalation flags (`urgent < 2h` or `>= 3` missing quote features).

---

## 3. Cross-Validation Design for Time-Ordered Load Data

### 3.1 Schema & Stationarity Audit for Temporal Structure

Designing a time-aware CV scheme first requires auditing what temporal fields actually exist in the dataset:

- **Schema Finding:** `freight_load_pricing_train.csv` contains **no posting timestamp, booking date, or shipper identifier**. The only sequential index is `load_id` (`TR-00001` through `TR-02400`), alongside cyclic `day_of_week_posted` (which repeats weekly without a calendar date).
- **Empirical Stationarity Audit on `train` (`n = 1,921`, ordered by `load_id` via `src/cv.py`):**
  - Target lag autocorrelations across lags `{1, 2, 3, 5, 10, 20}` span **`[-0.0235, +0.0225]`**, well inside the `95%` Bartlett white-noise confidence band (`±0.0447`).
  - Splitting `train` chronologically into 5 equal `load_id` blocks confirms no mean drift, variance shift, or regime trend:

| Chronological `load_id` Block (`train`) | `n` | ID Span | Target Mean (`USD/mi`) | Target Median (`USD/mi`) | Target Std (`USD/mi`) | Urgent (`< 2h`) Count |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Block 1 | 385 | `TR-00001..TR-00487` | 4.294 | 3.590 | 2.576 | 2 |
| Block 2 | 384 | `TR-00488..TR-00943` | 4.146 | 3.630 | 2.479 | 2 |
| Block 3 | 384 | `TR-00944..TR-01418` | 4.238 | 3.685 | 2.424 | 2 |
| Block 4 | 384 | `TR-01422..TR-01921` | 4.456 | 4.085 | 2.500 | 5 |
| Block 5 | 384 | `TR-01922..TR-02400` | 4.206 | 3.415 | 2.461 | 1 |

### 3.2 Candidate CV Schemes Evaluated

| CV Scheme | Implementation Mechanic | Pros | Cons on Current Export | Role in Week 2 |
| :--- | :--- | :--- | :--- | :--- |
| **Expanding-Window (Walk-Forward) Time-Series CV** | Order rows by time key (`load_id` proxy now; `posted_at` in prod); train on `[:t - gap]`, validate on `[t : t + h]`; monotonically advance `t` | Strictly prevents future-to-past leakage; directly measures temporal drift, seasonality shift, and sample-size learning curves; matches live deployment | Early windows (`n_train = 672`) have higher variance and contain only `4–5` urgent loads (`1–3` in validation blocks), making rare-regime estimates noisy | **Secondary Temporal-Order Diagnostic & Production Blueprint** |
| **5-Fold Stratified CV** | Sort by `load_id` for order invariance, stratify on `pickup_regime x target_quintile` (`urgent` isolated as its own stratum), `SEED = 42` | Uses full `80%` (`n ≈ 1,537`) training data per fold; guarantees `2–3` urgent loads and identical right-tail coverage in every fold; low estimator variance | Assumes conditional stationarity (which would leak if strong calendar drift existed) | **Primary Model-Selection CV** (justified by proven `load_id` stationarity) |
| **GroupKFold (by Lane or Shipper)** | Keep all loads for a group in one fold | Tests cold-start generalization to unseen accounts/corridors | `shipper_id` is absent from export; `Southeast -> Southeast` accounts for `60.5%` of known lanes, collapsing lane-group CV into one degenerate fold | **Rejected** (replaced by explicit sparse/unseen lane error slicing) |

### 3.3 Chosen Dual-Track Validation Strategy (`src/cv.py`)

To satisfy both **chronological rigor for time-ordered freight loads** and **statistical precision for rare regimes**, we implement a **Dual-Track CV Architecture** strictly inside `train` (`n = 1,921`), keeping the Week 1 validation set (`n = 479`) untouched for final benchmark reporting and the Week 4 holdout sealed:

1. **Track A — Primary CV (5-Fold Stratified CV on `train`):** `make_stratified_folds(train_df, n_splits=5, seed=42)` distributes all `12` urgent training loads evenly (`2–3` per fold) and balances all 5 target quintiles. Every preprocessing step (medians, means/stds, one-hot vocabularies) is refit strictly inside each training fold via `evaluate_cv()`.
2. **Track B — Temporal-Order Diagnostic CV (5-Split Expanding-Window CV on `train`):** `make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=0)` enforces `max(train load_id) < min(valid load_id)` across five sequential windows (`n_train = 672 -> 921 -> 1,170 -> 1,419 -> 1,668`, `n_valid ≈ 249`). This verifies that relative model rankings hold chronologically and exposes small-sample variance inflation in early windows.
3. **Production Embargo Blueprint (`gap > 0`):** Because live freight quotes can remain open up to `max(hours_to_pickup) ≈ 168h` (`7` days) before booking settlement, once upstream quoting API logs supply a true `posted_at` timestamp, `make_expanding_window_splits(..., gap=embargo_rows)` will enforce a **7-day purge gap** between the training cutoff and validation start so unsettled loads cannot leak future spot-market regime information across the split boundary.
4. **Final Benchmark Split (`valid`, `n = 479`):** Untouched during all Week 2 modeling decisions (strictly default hyperparameters only), used once to produce the apples-to-apples metric comparison table (`reports/05_model_training_and_benchmark.md`) and slice-level error breakdown (`reports/06_error_analysis_initial_models.md`) against `src/baseline.py`.

---

## 4. Metric-First Evaluation Protocol

All models are reported metric-first in `USD/mile`:

- **Primary Accuracy Metrics:** `RMSE` (L2 tail-sensitive loss matching both Week 2 models) and `MAE` (L1 operational error matching Week 1's scorecard).
- **Calibration & Business Guardrail Metrics:** `R^2`, `MedAE`, `P90 |Error|` (worst-decile quote exposure), `Mean Signed Bias` (`pred - actual`; negative = under-quoting margin erosion), and `Mispriced > $1.00/mi (%)` split into under-quoted vs over-quoted shares.
- **Promotion Gate:** A candidate model only earns promotion over the Week 1 heuristic baseline if it improves generalization across **both** CV tracks and the validation split without degrading catastrophic tail risk (`P90 |Error|`) or silently breaking unseen-input / escalation contracts.
