# Freight Load Pricing — Weeks 1–5 Deliverables

Predicting the final contracted rate per mile (`agreed_rate_per_mile`, in **USD per mile** net of platform fee) for a freight load *before* it is posted to the carrier marketplace, from historical load booking records.

**Status: Weeks 1–4 complete on initial v1 export (preserved untouched in `artifacts/models/`), and Week 5 complete on the corrected v2 rate export (`freight_load_pricing_train.csv` MD5 `7d75089eedfb8f2a0028dc20d4ea62e9`): unmodified Week 4 10-model re-run + Naive Mean/Median baselines, lead-time hypothesis verification, 7-gate leakage audit, pure-NumPy Mondrian Adaptive Conformal prediction intervals (80% & 90%), 5-scenario OOD & Online ACI market-spike stress tests, segment fairness audit (`Intermodal`, geographic markets, shipper tiers, lane sparsity), and the follow-up 5-parameter bounded logit-normal `w5_latent_rate` lead candidate (`reports/16_latent_rate_model.md`). Final Week 6 holdout remains programmatically sealed.**

## Deliverables Index

### Week 1 — Data Audit, EDA & Heuristic Baseline

| Week 1 Task | Primary Submission Deliverable | Supporting Code Module |
|---|---|---|
| **1. Problem Framing & Data Audit** | `reports/01_problem_framing_and_data_audit.md` | `src/data.py`, `src/checks.py` |
| **2. Exploratory Data Analysis (EDA)** | `notebooks/01_data_exploration.ipynb` *(executed)* | `src/eda.py`, `src/plotstyle.py` |
| **3. Heuristic Baseline Benchmark** | `reports/03_heuristic_baseline_scorecard.md` | `src/baseline.py`, `tests/test_unit_repo.py` |

### Week 2 — Baseline Modeling & Error Analysis

| Week 2 Task | Primary Submission Deliverable | Supporting Code & Artifacts |
|---|---|---|
| **1. Research — Modeling Approach & CV Design** | `reports/04_modeling_approach_and_cv_design.md` | `src/features.py`, `src/cv.py` |
| **2. Build — First Regression Model Training** | `reports/05_model_training_and_benchmark.md`, `notebooks/02_baseline_modeling_and_error_analysis.ipynb` *(executed)* | `src/models.py`, `src/train.py`, `artifacts/models/gd_ridge_v1.json`, `artifacts/models/gbdt_v1.json` |
| **3. Reflect — Error Analysis (Initial Models)** | `reports/06_error_analysis_initial_models.md` *(with 4 figures under `reports/figures/`)* | `src/error_analysis.py`, `tests/test_unit_week2.py` |

### Week 3 — Feature Engineering, Retraining & Leakage Audit

| Week 3 Task | Primary Submission Deliverable | Supporting Code & Artifacts |
|---|---|---|
| **1. Research — Feature Engineering Scoping** | `reports/07_feature_engineering_scoping.md` | `src/cv.py`, `src/feature_engineering.py` |
| **2. Build — Feature Construction & Model Retraining** | `reports/08_feature_construction_and_retraining.md`, `notebooks/03_feature_engineering_and_leakage_audit.ipynb` *(executed)* | `src/feature_engineering.py`, `src/models.py`, `src/train_week3.py`, `artifacts/models/w3_gd_ridge_enriched_v1.json`, `artifacts/models/w3_huber_gd_enriched_v1.json`, `artifacts/models/w3_gbdt_regularized_v1.json` |
| **3. Reflect — Feature Importance & Leakage Check** | `reports/09_feature_importance_and_leakage_audit.md` *(with 4 figures under `reports/figures/`)* | `src/feature_audit.py`, `artifacts/models/week3_feature_audit.json`, `tests/test_unit_week3.py` |

### Week 4 — Advanced Modeling, Tuning & Model Selection

| Week 4 Task | Primary Submission Deliverable | Supporting Code & Artifacts |
|---|---|---|
| **1. Research — Advanced Architecture Scoping** | `reports/10_advanced_architecture_scoping.md` | `src/models.py`, `src/advanced_models.py` |
| **2. Build — Advanced Model Training & Tuning** | `reports/11_advanced_model_training_and_tuning.md`, `notebooks/04_advanced_modeling_and_selection.ipynb` *(executed)* | `src/advanced_models.py`, `src/train_week4.py`, `artifacts/models/w4_gbdt_tuned_v1.json`, `artifacts/models/w4_mlp_tuned_v1.json`, `artifacts/models/w4_ridge_gbdt_hybrid_v1.json`, `artifacts/models/w4_stacked_ensemble_v1.json`, `artifacts/models/week4_tuning_summary.json` |
| **3. Reflect — Model Selection Decision** | `reports/12_model_selection_decision.md` *(with 4 figures under `reports/figures/`)* | `src/evaluate_week4.py`, `artifacts/models/week4_selection_summary.json`, `tests/test_unit_week4.py` |

### Week 5 — Robustness, Uncertainty & Fairness (Corrected v2 Dataset)

| Week 5 Task | Primary Submission Deliverable | Supporting Code & Artifacts |
|---|---|---|
| **1. Research — Edge-Case & Sparse-Lane Scoping** | `reports/13_edge_case_and_sparse_lane_scoping.md` | `src/robustness.py`, `artifacts/models/week5/w4_rerun/week4_selection_summary.json` |
| **2. Build — Uncertainty Estimation & Robustness Testing** | `reports/14_uncertainty_and_robustness_report.md`, `notebooks/05_robustness_uncertainty_and_fairness.ipynb` *(executed)* | `src/uncertainty.py`, `src/robustness.py`, `src/evaluate_week5.py`, `artifacts/models/week5/w5_conformal_mlp_v1.json`, `artifacts/models/week5/w5_conformal_ridge_v1.json`, `artifacts/models/week5/w5_ridge_recalibrated_v1.json`, `tests/test_unit_week5.py` |
| **3. Reflect — Trust & Fairness Audit** | `reports/15_trust_and_fairness_audit.md` *(with 4 core figures under `reports/figures/`)* | `src/robustness.py`, `src/evaluate_week5.py`, `artifacts/models/week5/week5_comprehensive_summary.json` |
| **4. Follow-up — Latent Rate Model (lead candidate for Week 6)** | `reports/16_latent_rate_model.md` *(with `w5_05` figure under `reports/figures/`)* | `src/latent_rate.py`, `src/evaluate_week5_latent.py`, `artifacts/models/week5/w5_latent_rate_v1.json`, `artifacts/models/week5/week5_latent_summary.json`, `tests/test_unit_week5_latent.py` |

## Repository Layout

```text
reports/01_problem_framing_and_data_audit.md     Week 1 Task 1: Supervised regression framing & data quality report
notebooks/01_data_exploration.ipynb              Week 1 Task 2: Executed EDA notebook with figures & ranked features
reports/03_heuristic_baseline_scorecard.md       Week 1 Task 3: Heuristic baseline benchmark scorecard (validation split)
reports/04_modeling_approach_and_cv_design.md    Week 2 Task 1: Candidate models & dual-track time-aware CV design doc
reports/05_model_training_and_benchmark.md       Week 2 Task 2: Default GD Ridge & GBDT benchmark & artifact manifest
reports/06_error_analysis_initial_models.md      Week 2 Task 3: Lane, load-type & lead-time error breakdown + top 3 failure modes
reports/07_feature_engineering_scoping.md        Week 3 Task 1: Error-driven feature backlog & data availability audit
reports/08_feature_construction_and_retraining.md  Week 3 Task 2: Enriched feature pipeline, retrained models & W2 vs W3 benchmark
reports/09_feature_importance_and_leakage_audit.md  Week 3 Task 3: Triangulated feature importance & 7-gate automated leakage audit
reports/10_advanced_architecture_scoping.md      Week 4 Task 1: GBDT collapse post-mortem, residual audit & pre-registered experiment plan
reports/11_advanced_model_training_and_tuning.md Week 4 Task 2: 49-config train-only HP search across 4 pure-NumPy advanced families
reports/12_model_selection_decision.md           Week 4 Task 3: 10-model head-to-head selection memo, bootstrap MDE & Pareto audit
reports/13_edge_case_and_sparse_lane_scoping.md  Week 5 Task 1: v2 re-run reversal, lead-time verification & high-risk segment scoping
reports/14_uncertainty_and_robustness_report.md  Week 5 Task 2: Conformal intervals (80%/90%), 5 OOD/spike stress tests & Online ACI
reports/15_trust_and_fairness_audit.md           Week 5 Task 3: Segment fairness audit (Intermodal, regions, shipper tiers) & mitigations
reports/16_latent_rate_model.md                  Week 5 follow-up: latent rate model vs MLP and Ridge, quotes & intervals
reports/figures/w2_*.png                         Week 2 supporting CVD-safe error-analysis charts
reports/figures/w3_*.png                         Week 3 supporting CVD-safe ablation, importance & leakage-audit charts
reports/figures/w4_*.png                         Week 4 supporting CVD-safe collapse, MLP/stacking, bootstrap CI & Pareto charts
reports/figures/w5_*.png                         Week 5 supporting CVD-safe v2 re-run, conformal intervals, stress-test & fairness charts
notebooks/02_baseline_modeling_and_error_analysis.ipynb  Week 2 executed training, CV & error-analysis notebook
notebooks/03_feature_engineering_and_leakage_audit.ipynb  Week 3 executed feature engineering, retraining & leakage-audit notebook
notebooks/04_advanced_modeling_and_selection.ipynb        Week 4 executed advanced modeling, tuning & selection notebook
notebooks/05_robustness_uncertainty_and_fairness.ipynb    Week 5 executed robustness, uncertainty & fairness notebook
artifacts/models/gd_ridge_v1.json                Week 2 batch-GD Ridge model artifact (JSON, round-trip verified)
artifacts/models/gbdt_v1.json                    Week 2 functional-GD GBDT model artifact (100 CART trees, JSON)
artifacts/models/week2_benchmark_summary.json    Full Week 2 dual-track CV and validation metrics summary
artifacts/models/w3_gd_ridge_enriched_v1.json    Week 3/4 retained champion Enriched GD Ridge artifact (47 features, JSON)
artifacts/models/w3_huber_gd_enriched_v1.json    Week 3 Enriched Huber GD MAE-balanced challenger artifact (JSON)
artifacts/models/w3_gbdt_regularized_v1.json     Week 3 Regularized Shallow GBDT challenger artifact (JSON)
artifacts/models/week3_benchmark_summary.json    Full Week 3 Expanding-CV, ablation, bootstrap & validation summary
artifacts/models/week3_feature_audit.json        Week 3 triangulated importance & 7-gate automated leakage audit log
artifacts/models/w4_gbdt_tuned_v1.json           Week 4 Tuned Stochastic GBDT artifact (de-collapsed 8 split features, JSON)
artifacts/models/w4_mlp_tuned_v1.json            Week 4 Pure-NumPy AdamW Tabular MLP artifact (785 params, JSON)
artifacts/models/w4_ridge_gbdt_hybrid_v1.json    Week 4 Ridge+GBDT two-stage residual hybrid artifact (JSON)
artifacts/models/w4_stacked_ensemble_v1.json     Week 4 Zero-leakage simplex OOF stacked ensemble artifact (4 families, JSON)
artifacts/models/week4_tuning_summary.json       Full Week 4 49-config train-only HP tuning leaderboard & diagnostics
artifacts/models/week4_selection_summary.json    Full Week 4 10-model head-to-head benchmark, bootstrap MDE & 20-perm Gate 5 log
artifacts/models/week5/w4_rerun/week4_selection_summary.json  Unmodified Week 4 10-model re-run on corrected v2 data (isolated)
artifacts/models/week5/w5_ridge_recalibrated_v1.json          Week 5 v2-recalibrated 48-param Ridge challenger artifact (l2=0.10, JSON)
artifacts/models/week5/w5_conformal_mlp_v1.json               Week 5 Mondrian Adaptive Conformal calibrator for W4 MLP champion (JSON)
artifacts/models/week5/w5_conformal_ridge_v1.json             Week 5 Mondrian Adaptive Conformal calibrator for Recalibrated Ridge (JSON)
artifacts/models/week5/w5_latent_rate_v1.json                 Week 5 follow-up 5-parameter bounded logit-normal rate model (JSON)
artifacts/models/week5/week5_comprehensive_summary.json       Full Week 5 v2 re-run, conformal coverage, stress-test & fairness log
artifacts/models/week5/week5_latent_summary.json              Full Week 5 latent rate model CV, validation, interval & bootstrap log
src/data.py                                      Paths, column roles, loading, 80/20 split, Week 6 holdout seal
src/checks.py                                    Data-quality audit CLI and train-split permutation checks
src/eda.py                                       Pure numpy/pandas correlations, anomalies & deviation ranking
src/baseline.py                                  Reproducible quote-time heuristic baseline CLI and API
src/features.py                                  Leakage-enforced quote-time preprocessor (no zero-fill, unseen-safe)
src/feature_engineering.py                       Week 3 quote-time engineered feature pipeline (strictly fold-fit, JSON)
src/cv.py                                        Expanding-Window numeric load_id CV, Stratified CV, drift & bootstrap suite
src/models.py                                    Pure-NumPy Batch GD Ridge, Huber GD, Stochastic Regularized GBDT & TrainedModelBundle
src/advanced_models.py                           Week 4 Pure-NumPy MLPRegressor, LinearResidualGBDTRegressor & StackedEnsembleRegressor
src/train.py                                     Week 2 CV, default model training, benchmark & artifact export CLI
src/train_week3.py                               Week 3 ablation, enriched model retraining, bootstrap & artifact CLI
src/train_week4.py                               Week 4 49-config train-only HP tuning & frozen bundle export CLI
src/error_analysis.py                            Week 2 validation error slicing (lane, load type, lead time) & chart generator
src/feature_audit.py                             Week 3 importance triangulation, 7-gate leakage audit & chart generator
src/evaluate_week4.py                            Week 4 10-model head-to-head selection, power MDE, 20-perm Gate 5 & chart generator
src/uncertainty.py                               Week 5 pure-NumPy conformal intervals (Global, Adaptive, Mondrian), Online ACI & abstention
src/robustness.py                                Week 5 sparse-lane scoping, lead-time ablation, 5 OOD/spike stress tests & fairness audit
src/evaluate_week5.py                            Week 5 master CLI: v2 check, W4 re-run + baselines, conformal intervals, stress & figures
src/latent_rate.py                               Week 5 bounded logit-normal rate model: quotes, quantiles & calibrated intervals
src/evaluate_week5_latent.py                     Week 5 latent model CLI: form selection, MLP/Ridge comparison, bootstrap & figure
src/plotstyle.py                                 Shared CVD-safe matplotlib theme
tests/test_unit_repo.py                          Week 1 unit test suite for data, checks, EDA, and baseline modules
tests/test_unit_week2.py                         Week 2 unit test suite for features, CV, GD models, training & error analysis
tests/test_unit_week3.py                         Week 3 unit test suite for engineered features, numeric CV, Huber/GBDT & audit
tests/test_unit_week4.py                         Week 4 unit test suite for MLP gradcheck, stochastic GBDT, hybrid, stacker & audit
tests/test_unit_week5.py                         Week 5 unit test suite for v2 MD5, AST purity, conformal math, OOD monotonicity & ACI
tests/test_unit_week5_latent.py                  Week 5 unit test suite for the latent rate model
requirements.txt                                 Pinned Python dependencies
```

## Setup

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Dataset placement:** Unzip the programme's `dataset.zip` at the repository root so the training CSV sits at `freight_load_pricing/data/freight_load_pricing_train.csv`, or point `FREIGHT_DATA_DIR` at the folder holding the CSVs.

## Run & Reproduce

```bash
# Week 1 Task 1: Plain-text data-quality audit & train-split association tests
.venv/bin/python -m src.checks

# Week 1 Task 2: Execute the EDA notebook end-to-end in place
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb

# Week 1 Task 3: Run the deterministic heuristic pricing baseline benchmark (and JSON output)
.venv/bin/python -m src.baseline
.venv/bin/python -m src.baseline --json

# Week 2 Task 2: Run dual-track CV, train default GD Ridge & GBDT, and export JSON artifacts
.venv/bin/python -m src.train

# Week 2 Task 3: Run lane / load-type / lead-time error analysis and regenerate figures
.venv/bin/python -m src.error_analysis

# Week 2 Notebook: Execute modeling & error-analysis notebook end-to-end in place
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/02_baseline_modeling_and_error_analysis.ipynb

# Week 3 Task 2: Run Expanding-Window CV ablation, retrain enriched models & export JSON artifacts
.venv/bin/python -m src.train_week3

# Week 3 Task 3: Run triangulated feature importance, 7-gate leakage audit & regenerate Week 3 figures
.venv/bin/python -m src.feature_audit

# Week 3 Notebook: Execute feature-engineering & leakage-audit notebook end-to-end in place
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/03_feature_engineering_and_leakage_audit.ipynb

# Week 4 Task 2: Run 49-config train-only HP tuning & export frozen Week 4 model bundles
.venv/bin/python -m src.train_week4

# Week 4 Task 3: Run 10-model head-to-head selection, bootstrap MDE, 20-perm Gate 5 & figures
.venv/bin/python -m src.evaluate_week4

# Week 4 Notebook: Execute advanced modeling & selection notebook end-to-end in place
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/04_advanced_modeling_and_selection.ipynb

# Week 5 Full Pipeline: Verify v2 MD5, re-run W4 comparison + baselines, fit conformal intervals, run stress/fairness & figures
.venv/bin/python -m src.evaluate_week5

# Week 5 Latent Rate Model: Fit, calibrate & compare with the MLP and Ridge (run after src.evaluate_week5)
.venv/bin/python -m src.evaluate_week5_latent

# Week 5 Notebook: Execute robustness, uncertainty & fairness notebook end-to-end in place
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/05_robustness_uncertainty_and_fairness.ipynb

# Run all unit and end-to-end verification suites
.venv/bin/python -m unittest tests/test_unit_repo.py tests/test_unit_week2.py tests/test_unit_week3.py tests/test_unit_week4.py tests/test_unit_week5.py tests/test_unit_week5_latent.py
.venv/bin/python -m unittest discover -s tests/e2e -p "test_*.py"
```

Everything is deterministically seeded (`SEED = 42` in `src/data.py`), reproducing every committed number in the reports, artifacts, and notebooks.

## Rules Enforced by Code

- **The holdout remains sealed through Weeks 4–5 until Week 6 Final Evaluation.** `load_holdout()` raises `HoldoutSealedError`. Nothing in this repository opens, reads, or touches the holdout file.
- **Strict quote-time boundary (`QUOTE_TIME_FEATURES`).** `finance_settlement_code` is written after invoice settlement (`eta_squared = 0.5795` leak) and dropped by default in `load_train()`. `carrier_bids_received` arrives after posting (`TIMING_SUSPECT_COLUMNS`) and is excluded from `src/baseline.py`, `src/features.py`, and predictive feature rankings.
- **Single stratified 80/20 split.** `split_train_validation()` splits the `2,400`-load training CSV into `1,921` training loads and `479` validation loads (`SEED = 42`), stratified on `pickup_regime x target_quintile`.
- **Train-split-only exploration & fitting.** All target associations (`src/checks.py`), EDA feature rankings (`src/eda.py`), heuristic parameters (`src/baseline.py`), CV fold preprocessors (`src/cv.py`), and Week 2 models (`src/train.py`) are fit strictly on `train` (`n = 1,921`).

## Headline Week 1 Findings (`2,400` Loads, `12` Columns)

| # | Problem | Evidence | Consequence |
|---|---|---|---|
| 1 | Post-outcome leakage column | `finance_settlement_code` explains `57.95%` of train target variance (`p = 0.0005`) | Hard-dropped at load time; rejected by `src/baseline.py` & `src/features.py` |
| 2 | Timing-suspect bid count | `carrier_bids_received` counts post-posting bids; `33` settled loads have `0` bids | Excluded from `QUOTE_TIME_FEATURES` until confirmed |
| 3 | Pervasive MCAR missingness | `6.08%–8.04%` per feature; `41.2%` (`988`) miss `>=1` quote-time feature (`44.4%` across 9) | Explicit `<missing>` levels & fold-safe medians; never zero-fill |
| 4 | Target outside documented range | `24` loads (`1.0%`); observed `1.00–10.14` vs documented `1.05–9.80 USD/mile` | Retained unclipped |
| 5 | Extreme skew & sparse lanes | `Southeast` / `Monday` / `Enterprise` ~`78%` each; `25/36` market pairs `< 10` loads | Separate shrunk origin & destination main effects |
| 6 | Distance vs market mismatch | Same-market lanes reach `2,849` miles; dual routing engines differ by `15–20` miles | Coarse mileage bands; never join on exact distance |
| 7 | Rare urgent regime (`< 2.0h`) | Only `15` loads `< 2h` to pickup (`12` train / `3` validation; floor `$2.43/mile`) | Shrunk urgent uplift + desk-review escalation flag |
| 8 | Missing temporal & entity keys | No posting timestamp, shipper ID, or city-level lane key (`load_id` shows no drift) | Dual-track CV (Stratified + Expanding-Window `load_id`); request upstream keys |
| 9 | Modest pre-posting signal | Only `hours_to_pickup` (`spearman_rho = -0.0576`, `p = 0.0170`) clears univariate noise | Calibrate against heuristic baseline; audit large jumps for leakage |

## Baseline & Weeks 2–4 Benchmark Summary (`n = 479` Held-Out Validation/Test Split & Primary Expanding-Window CV)

Primary metrics: **RMSE (`USD/mile`)**, **MAE (`USD/mile`)**, **`R^2`**, **`P90 |Error|`**, **Mean Signed Bias**, and **Mispriced Share (`|y - y_hat| > 1.00 USD/mile`)**.

| Benchmark Model | Exp. CV RMSE (Primary) | Validation `n` | MAE (`USD/mile`) | RMSE (`USD/mile`) | `R^2` | P90 `\|Err\|` (`USD/mile`) | Mean Bias (`USD/mile`) | Mispriced `> 1.00 USD/mile` | Urgent (`<2h`, `n=3`) MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Shrunk Regime + Rate-Card Heuristic (`src/baseline.py`)** | 2.5187 | **479** | **2.1068** (`2.11`) | **2.5516** (`2.55`) | -0.0429 | 4.2340 | -0.5128 | **76.20%** | **3.1317** |
| Constant Train-Median Reference (`3.67 USD/mile`) | — | 479 | 2.1096 (`2.11`) | 2.5704 (`2.57`) | -0.0583 | 4.4720 | -0.6035 | 75.57% | 3.3400 |
| **W2 Batch GD Ridge — Raw 39 Features (`src/models.py`)** | 2.4542 | **479** | 2.1347 | **2.4938** | **+0.0038** | 3.7784 | -0.0023 | 75.99% | 3.0802 |
| **W2 Functional GD GBDT — Default 100 Trees (`src/models.py`)** | 2.5638 | **479** | 2.1311 | 2.5314 | -0.0264 | 3.9830 | -0.0079 | **75.16%** | **2.8669** |
| **W3 Enriched GD Ridge — 47 Features, RETAINED CHAMP (`src/train_week3.py`)** | 2.4518 | **479** | 2.1364 | 2.4952 | +0.0027 | 3.7703 | **-0.0022** | 76.20% | 3.0563 |
| **W3 Enriched Huber GD — 47 Features (`src/train_week3.py`)** | 2.5006 | **479** | 2.1071 | 2.5318 | -0.0268 | 4.2117 | -0.4341 | 75.99% | 3.1684 |
| **W3 Regularized GBDT — 47 Features (`src/train_week3.py`)** | 2.4533 | **479** | 2.1386 | 2.4980 | +0.0005 | 3.8238 | -0.0063 | 75.99% | 3.1030 |
| **W4 Tuned Stochastic GBDT — 47 Features (`src/train_week4.py`)** | 2.4527 | **479** | 2.1364 | 2.4967 | +0.0015 | 3.7861 | -0.0037 | 76.20% | 3.0866 |
| **W4 Regularized Tabular MLP — 785 Params (`src/advanced_models.py`)** | **2.4514** | **479** | 2.1444 | 2.4950 | +0.0029 | **3.7215** | +0.0549 | 77.24% | 3.0239 |
| **W4 Ridge+GBDT Residual Hybrid — 93 Params (`src/advanced_models.py`)** | 2.4522 | **479** | 2.1353 | 2.4950 | +0.0028 | 3.7818 | -0.0035 | 76.20% | 3.0438 |
| **W4 Zero-Leakage OOF Stacked Ensemble — 4 Families (`src/advanced_models.py`)** | 2.4527 | **479** | 2.1387 | 2.4953 | +0.0026 | 3.7628 | +0.0155 | 76.41% | 3.0554 |

Full Week 1 baseline scorecard is in `reports/03_heuristic_baseline_scorecard.md`. Week 2 modeling design, CV tables, and error breakdowns are in `reports/04_modeling_approach_and_cv_design.md`, `reports/05_model_training_and_benchmark.md`, and `reports/06_error_analysis_initial_models.md`. Week 3 feature backlog, retraining benchmark, triangulated feature importance, and 7-gate leakage audit log are in `reports/07_feature_engineering_scoping.md`, `reports/08_feature_construction_and_retraining.md`, and `reports/09_feature_importance_and_leakage_audit.md`. Week 4 architecture scoping, 49-config systematic tuning, and 10-model head-to-head selection decision are in `reports/10_advanced_architecture_scoping.md`, `reports/11_advanced_model_training_and_tuning.md`, and `reports/12_model_selection_decision.md`.

## Week 5 Summary on Corrected v2 Export (`n_train = 1,920`, `n_valid = 480`, Holdout Sealed)

On the corrected v2 rate export (`freight_load_pricing_train.csv` MD5 `7d75089eedfb8f2a0028dc20d4ea62e9`), re-running our unmodified Week 4 10-model pipeline overturns Week 4's null-signal conclusion: **`w4_mlp_tuned` wins promotion (`Valid RMSE = $1.6900/mi`, `R² = +0.5275`, `-31.3%` vs. Naive Mean `$2.4586/mi` and `-33.1%` vs. Naive Median `$2.5260/mi`, `P = 100.0%`)**, and the lead-time hypothesis holds strongly (`hours_to_pickup` Spearman `-0.6469, p = 0.0005`; engineered lead-time features beat raw features at `P = 99.9%` in Ridge and `P = 94.1%` in MLP). Wrapping `w4_mlp_tuned` in **`cv_mondrian_adaptive`** conformal intervals achieves **`83.5%` (80% target) / `92.1%` (90% target)** empirical coverage overall (`$5.45/mi` mean width, Winkler `6.35`), closes `Intermodal` under-coverage (`83.3% -> 90.0%` OOF; `80.0% -> 88.0%` Valid), sharpens advance-booked bands by `24.6%`, and pairs with Online ACI recovery (`90.0%–90.4%` under market shocks) and Tier 2 escalation (`6.5%` escalated, `$1.655/mi` auto-quoted RMSE). In a Week 5 follow-up, a 5-parameter bounded logit-normal model (**`w5_latent_rate`**, `src/latent_rate.py`) further improves quotes and intervals (`Exp-CV0 = 1.7072`, `Valid RMSE = $1.6687/mi`, `R² = +0.539`, `90% Winkler = 6.097` at `91.2%` coverage, bounded against negative OOD extrapolation by construction) and is promoted as the lead candidate for Week 6 holdout sign-off alongside `w4_mlp_tuned`, `w5_ridge_recalibrated`, and the Naive Mean/Median baselines. Full Week 5 deliverables are in `reports/13_edge_case_and_sparse_lane_scoping.md`, `reports/14_uncertainty_and_robustness_report.md`, `reports/15_trust_and_fairness_audit.md`, and `reports/16_latent_rate_model.md`.

## Open Questions for the Mentor

1. Is `carrier_bids_received` ever partially observable at quote time, or strictly accumulated post-posting?
2. Is the `1.05–9.80 USD/mile` range in `DATA_DICTIONARY.md` outdated, or are the `24` out-of-range loads data errors?
3. Are the `~78%` concentrations on `Southeast`, `Monday`, and `Enterprise` genuine business mix or upstream ETL defaults?
4. Can historical urgent (`hours_to_pickup < 2.0`) records be oversampled or backfilled from raw API logs?
5. Can upstream quoting logs expose a posting timestamp, 3-digit ZIP / city-pair key, and lane tender-rejection or spot-market tightness index to explain the unobserved `$7+` surge tail?
