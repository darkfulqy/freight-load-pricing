# Freight Load Pricing — Week 1 & Week 2 Deliverables

Predicting the final contracted rate per mile (`agreed_rate_per_mile`, in **USD per mile** net of platform fee) for a freight load *before* it is posted to the carrier marketplace, from historical load booking records.

**Status: Week 1 complete (Problem Framing & Data Audit, EDA, Heuristic Baseline) and Week 2 complete (Modeling Approach & Time-Aware CV Design, Gradient Descent Ridge & GBDT Training + Artifacts, Validation Error Analysis).**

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

## Repository Layout

```text
reports/01_problem_framing_and_data_audit.md     Week 1 Task 1: Supervised regression framing & data quality report
notebooks/01_data_exploration.ipynb              Week 1 Task 2: Executed EDA notebook with figures & ranked features
reports/03_heuristic_baseline_scorecard.md       Week 1 Task 3: Heuristic baseline benchmark scorecard (validation split)
reports/04_modeling_approach_and_cv_design.md    Week 2 Task 1: Candidate models & dual-track time-aware CV design doc
reports/05_model_training_and_benchmark.md       Week 2 Task 2: Default GD Ridge & GBDT benchmark & artifact manifest
reports/06_error_analysis_initial_models.md      Week 2 Task 3: Lane, load-type & lead-time error breakdown + top 3 failure modes
reports/figures/w2_*.png                         Week 2 supporting CVD-safe error-analysis charts
notebooks/02_baseline_modeling_and_error_analysis.ipynb  Week 2 executed training, CV & error-analysis notebook
artifacts/models/gd_ridge_v1.json                Trained batch-GD Ridge model artifact (JSON, round-trip verified)
artifacts/models/gbdt_v1.json                    Trained functional-GD GBDT model artifact (100 CART trees, JSON)
artifacts/models/week2_benchmark_summary.json    Full Week 2 dual-track CV and validation metrics summary
src/data.py                                      Paths, column roles, loading, 80/20 split, Week 4 holdout seal
src/checks.py                                    Data-quality audit CLI and train-split permutation checks
src/eda.py                                       Pure numpy/pandas correlations, anomalies & deviation ranking
src/baseline.py                                  Reproducible quote-time heuristic baseline CLI and API
src/features.py                                  Leakage-enforced quote-time preprocessor (no zero-fill, unseen-safe)
src/cv.py                                        5-fold Stratified CV, Expanding-Window load_id CV & metric suite
src/models.py                                    Pure-NumPy Batch GD Ridge, Functional GD GBDT & TrainedModelBundle
src/train.py                                     Week 2 CV, default model training, benchmark & artifact export CLI
src/error_analysis.py                            Validation error slicing (lane, load type, lead time) & chart generator
src/plotstyle.py                                 Shared CVD-safe matplotlib theme
tests/test_unit_repo.py                          Week 1 unit test suite for data, checks, EDA, and baseline modules
tests/test_unit_week2.py                         Week 2 unit test suite for features, CV, GD models, training & error analysis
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

# Run all unit and end-to-end verification suites
.venv/bin/python -m unittest tests/test_unit_repo.py tests/test_unit_week2.py
.venv/bin/python -m unittest discover -s tests/e2e -p "test_*.py"
```

Everything is deterministically seeded (`SEED = 42` in `src/data.py`), reproducing every committed number in the reports, artifacts, and notebooks.

## Rules Enforced by Code

- **The holdout is sealed until Week 4.** `load_holdout()` raises `HoldoutSealedError`. Nothing in this repository opens, reads, or touches the holdout file.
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

## Baseline & Week 2 Benchmark Summary (`n = 479` Validation Split)

Primary metrics: **MAE (`USD/mile`)**, **RMSE (`USD/mile`)**, **`R^2`**, **`P90 |Error|`**, **Mean Signed Bias**, and **Mispriced Share (`|y - y_hat| > 1.00 USD/mile`)**.

| Benchmark Model | Validation `n` | MAE (`USD/mile`) | RMSE (`USD/mile`) | `R^2` | P90 `\|Err\|` (`USD/mile`) | Mean Bias (`USD/mile`) | Mispriced `> 1.00 USD/mile` | Urgent (`<2h`, `n=3`) MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Shrunk Regime + Rate-Card Heuristic (`src/baseline.py`)** | **479** | **2.1068** (`2.11`) | **2.5516** (`2.55`) | -0.0429 | 4.2340 | -0.5128 | **76.20%** | **3.1317** |
| Constant Train-Median Reference (`3.67 USD/mile`) | 479 | 2.1096 (`2.11`) | 2.5704 (`2.57`) | -0.0583 | 4.4720 | -0.6035 | 75.57% | 3.3400 |
| **Batch GD Ridge — Default L2 (`src/models.py`)** | **479** | 2.1347 | **2.4938** | **+0.0038** | **3.7784** | **-0.0023** | 75.99% | 3.0802 |
| **Functional GD GBDT — Default 100 Trees (`src/models.py`)** | **479** | 2.1311 | 2.5314 | -0.0264 | 3.9830 | -0.0079 | **75.16%** | **2.8669** |

Full Week 1 baseline scorecard is in `reports/03_heuristic_baseline_scorecard.md`. Week 2 modeling design, dual-track CV tables, gradient-descent convergence proofs, and lane/load-type/lead-time error breakdowns are in `reports/04_modeling_approach_and_cv_design.md`, `reports/05_model_training_and_benchmark.md`, and `reports/06_error_analysis_initial_models.md`.

## Open Questions for the Mentor

1. Is `carrier_bids_received` ever partially observable at quote time, or strictly accumulated post-posting?
2. Is the `1.05–9.80 USD/mile` range in `DATA_DICTIONARY.md` outdated, or are the `24` out-of-range loads data errors?
3. Are the `~78%` concentrations on `Southeast`, `Monday`, and `Enterprise` genuine business mix or upstream ETL defaults?
4. Can historical urgent (`hours_to_pickup < 2.0`) records be oversampled or backfilled from raw API logs?
5. Can upstream quoting logs expose a posting timestamp, 3-digit ZIP / city-pair key, and lane tender-rejection or spot-market tightness index to explain the unobserved `$7+` surge tail?
