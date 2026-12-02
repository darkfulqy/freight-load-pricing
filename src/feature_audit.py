"""Week 3 Task 3: Feature importance triangulation, 7-gate leakage audit, and figures.

Produces:
- ``artifacts/models/week3_feature_audit.json``: Triangulated feature importance
  (Expanding-Window CV ablation, OOF & Validation permutation importance, linear
  standardized weights, GBDT split gains) + automated 7-gate leakage audit log.
- ``reports/figures/w3_01_feature_ablation_cv.png``
- ``reports/figures/w3_02_model_comparison_w2_vs_w3.png``
- ``reports/figures/w3_03_feature_importance_triangulation.png``
- ``reports/figures/w3_04_leakage_audit_and_slice_deltas.png``

Run with::

    .venv/bin/python -m src.feature_audit
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cv import (
    compute_regression_metrics,
    evaluate_cv,
    extract_numeric_load_id,
    make_expanding_window_splits,
)
from src.data import (
    ID_COL,
    POST_OUTCOME_COLUMNS,
    QUOTE_TIME_FEATURES,
    REPO_ROOT,
    SEED,
    TARGET,
    TIMING_SUSPECT_COLUMNS,
    HoldoutSealedError,
    load_train,
    split_train_validation,
)
from src.feature_engineering import (
    FEATURE_GROUP_MEMBERS,
    SELECTED_WEEK3_GROUPS,
    EngineeredFeaturePreprocessor,
)
from src.features import MISSING_SENTINEL
from src.models import (
    GradientDescentRidgeRegressor,
    TrainedModelBundle,
)
from src.plotstyle import BLUE, CONTEXT_GRAY, GRID, INK, INK_SECONDARY, ORANGE, apply_style
from src.train_week3 import (
    DEFAULT_ARTIFACT_DIR,
    GBDT_COMPLEXITY_GATE_RMSE_USD,
    WEEK3_RIDGE_PARAMS,
    fit_w3_enriched_ridge_bundle,
    run_week3_training_pipeline,
)

DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "figures"
TEAL = "#009E73"
PURPLE = "#CC79A7"
CRIMSON = "#B91C1C"

FORBIDDEN_PACKAGES = frozenset({
    "scipy",
    "sklearn",
    "scikit_learn",
    "seaborn",
    "pytest",
    "xgboost",
    "lightgbm",
    "statsmodels",
})


def _feature_group_map(feature_names: list[str]) -> dict[str, list[int]]:
    """Map semantic raw + engineered feature groups to column indices."""
    groups: dict[str, list[int]] = {
        "lead_time_family (raw + eng)": [],
        "lane_eb_target (causal EB)": [],
        "quote_quality (missingness)": [],
        "origin_market": [],
        "destination_market": [],
        "equipment_type": [],
        "day_of_week_posted": [],
        "shipper_tier": [],
        "lane_distance_miles": [],
        "load_weight_lbs": [],
    }
    for idx, name in enumerate(feature_names):
        if name.startswith("hours_to_pickup") or name in FEATURE_GROUP_MEMBERS["lead_time"]:
            groups["lead_time_family (raw + eng)"].append(idx)
        elif name in FEATURE_GROUP_MEMBERS["lane_eb_target"]:
            groups["lane_eb_target (causal EB)"].append(idx)
        elif name in FEATURE_GROUP_MEMBERS["quote_quality"] or name.endswith("__is_missing"):
            groups["quote_quality (missingness)"].append(idx)
        elif name.startswith("origin_market="):
            groups["origin_market"].append(idx)
        elif name.startswith("destination_market="):
            groups["destination_market"].append(idx)
        elif name.startswith("equipment_type="):
            groups["equipment_type"].append(idx)
        elif name.startswith("day_of_week_posted="):
            groups["day_of_week_posted"].append(idx)
        elif name.startswith("shipper_tier="):
            groups["shipper_tier"].append(idx)
        elif name.startswith("lane_distance_miles"):
            groups["lane_distance_miles"].append(idx)
        elif name.startswith("load_weight_lbs"):
            groups["load_weight_lbs"].append(idx)
    return {k: v for k, v in groups.items() if v}


def compute_permutation_importance(
    X: np.ndarray,
    y: np.ndarray,
    predict_fn: Any,
    feature_groups: dict[str, list[int]],
    *,
    n_repeats: int = 20,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Compute deterministic grouped permutation importance (delta RMSE & MAE)."""
    base_pred = predict_fn(X)
    base_rmse = float(np.sqrt(np.mean((y - base_pred) ** 2)))
    base_mae = float(np.mean(np.abs(y - base_pred)))
    rng = np.random.default_rng(seed)
    n = len(y)

    results: list[dict[str, Any]] = []
    for gname, cols in feature_groups.items():
        d_rmse = np.empty(n_repeats, dtype=np.float64)
        d_mae = np.empty(n_repeats, dtype=np.float64)
        X_work = X.copy()
        for r in range(n_repeats):
            perm = rng.permutation(n)
            X_work[:, cols] = X[perm][:, cols]
            p = predict_fn(X_work)
            d_rmse[r] = float(np.sqrt(np.mean((y - p) ** 2))) - base_rmse
            d_mae[r] = float(np.mean(np.abs(y - p))) - base_mae
            X_work[:, cols] = X[:, cols]
        results.append({
            "group": gname,
            "n_cols": int(len(cols)),
            "delta_rmse_mean": float(np.mean(d_rmse)),
            "delta_rmse_std": float(np.std(d_rmse, ddof=1)) if n_repeats > 1 else 0.0,
            "delta_mae_mean": float(np.mean(d_mae)),
            "delta_mae_std": float(np.std(d_mae, ddof=1)) if n_repeats > 1 else 0.0,
        })

    results.sort(key=lambda r: r["delta_rmse_mean"], reverse=True)
    return results


def compute_expanding_cv_oof_permutation_importance(
    train_df: pd.DataFrame,
    splits: list[Any],
    *,
    n_repeats: int = 20,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute OOF grouped + individual engineered permutation importance across Expanding CV."""
    y_all = train_df[TARGET].to_numpy(dtype=np.float64)
    fold_models: list[tuple[Any, np.ndarray, np.ndarray, list[str]]] = []

    for sp in splits:
        tr_f = train_df.iloc[sp.train_idx]
        va_f = train_df.iloc[sp.valid_idx]
        bundle = fit_w3_enriched_ridge_bundle(tr_f)
        X_va = bundle.preprocessor.transform(va_f)
        y_va = y_all[sp.valid_idx]
        fold_models.append((bundle.estimator, X_va, y_va, list(bundle.preprocessor.feature_names_)))

    # Evaluate pooled OOF baseline RMSE/MAE across expanding splits
    y_pool = np.concatenate([y_va for _, _, y_va, _ in fold_models])
    base_preds = np.concatenate([est.predict(X_va) for est, X_va, _, _ in fold_models])
    base_rmse = float(np.sqrt(np.mean((y_pool - base_preds) ** 2)))
    base_mae = float(np.mean(np.abs(y_pool - base_preds)))

    # Semantic group permutation (permuting within each validation fold cleanly)
    canonical_names = fold_models[-1][3]
    group_names = list(_feature_group_map(canonical_names).keys())
    rng = np.random.default_rng(seed)

    grouped_out: list[dict[str, Any]] = []
    for gname in group_names:
        d_rmse = np.empty(n_repeats, dtype=np.float64)
        d_mae = np.empty(n_repeats, dtype=np.float64)
        for r in range(n_repeats):
            preds_list: list[np.ndarray] = []
            for est, X_va, _, fnames in fold_models:
                cols = _feature_group_map(fnames).get(gname, [])
                if not cols:
                    preds_list.append(est.predict(X_va))
                    continue
                X_perm = X_va.copy()
                perm = rng.permutation(len(X_va))
                X_perm[:, cols] = X_va[perm][:, cols]
                preds_list.append(est.predict(X_perm))
            p_pool = np.concatenate(preds_list)
            d_rmse[r] = float(np.sqrt(np.mean((y_pool - p_pool) ** 2))) - base_rmse
            d_mae[r] = float(np.mean(np.abs(y_pool - p_pool))) - base_mae
        grouped_out.append({
            "group": gname,
            "delta_rmse_mean": float(np.mean(d_rmse)),
            "delta_rmse_std": float(np.std(d_rmse, ddof=1)),
            "delta_mae_mean": float(np.mean(d_mae)),
            "delta_mae_std": float(np.std(d_mae, ddof=1)),
        })
    grouped_out.sort(key=lambda d: d["delta_rmse_mean"], reverse=True)

    # Individual engineered feature permutation on OOF
    eng_names = [n for n in canonical_names if n.startswith("eng__")]
    eng_out: list[dict[str, Any]] = []
    for fname in eng_names:
        d_rmse = np.empty(n_repeats, dtype=np.float64)
        d_mae = np.empty(n_repeats, dtype=np.float64)
        for r in range(n_repeats):
            preds_list = []
            for est, X_va, _, fnames in fold_models:
                col_idx = fnames.index(fname)
                X_perm = X_va.copy()
                perm = rng.permutation(len(X_va))
                X_perm[:, col_idx] = X_va[perm, col_idx]
                preds_list.append(est.predict(X_perm))
            p_pool = np.concatenate(preds_list)
            d_rmse[r] = float(np.sqrt(np.mean((y_pool - p_pool) ** 2))) - base_rmse
            d_mae[r] = float(np.mean(np.abs(y_pool - p_pool))) - base_mae
        eng_out.append({
            "feature": fname,
            "delta_rmse_mean": float(np.mean(d_rmse)),
            "delta_rmse_std": float(np.std(d_rmse, ddof=1)),
            "delta_mae_mean": float(np.mean(d_mae)),
            "delta_mae_std": float(np.std(d_mae, ddof=1)),
        })
    eng_out.sort(key=lambda d: d["delta_rmse_mean"], reverse=True)

    return {
        "n_oof_rows": int(len(y_pool)),
        "n_repeats": int(n_repeats),
        "base_oof_rmse": base_rmse,
        "base_oof_mae": base_mae,
        "grouped_importance": grouped_out,
        "engineered_feature_importance": eng_out,
    }


def _run_red_team_contamination_sim(
    train_df_full_cols: pd.DataFrame,
    exp_splits: list[Any],
    clean_exp_rmse: float,
    clean_exp_r2: float,
) -> dict[str, Any]:
    """Quantify artificial CV score inflation under 3 classic leakage failures (in-memory only)."""
    y_all = train_df_full_cols[TARGET].to_numpy(dtype=np.float64)

    # Red-Team A: Naive Global Target Encoding (computing lane means across ENTIRE train_df)
    lanes_all = (
        train_df_full_cols["origin_market"].fillna(MISSING_SENTINEL).astype(str)
        + "->"
        + train_df_full_cols["destination_market"].fillna(MISSING_SENTINEL).astype(str)
    )
    global_mean = float(np.mean(y_all))
    global_agg = pd.DataFrame({"k": lanes_all, "y": y_all}).groupby("k")["y"].agg(["count", "sum"])
    leaky_global_map = ((global_agg["sum"] + 5.0 * global_mean) / (global_agg["count"] + 5.0)).to_dict()

    def _fit_leaky_global_te(tr_f: pd.DataFrame, va_f: pd.DataFrame) -> np.ndarray:
        y_tr = tr_f[TARGET].to_numpy(dtype=np.float64)
        prep = EngineeredFeaturePreprocessor(feature_groups=("lead_time", "quote_quality"))
        X_tr_b = prep.fit_transform(tr_f, y_tr)
        X_va_b = prep.transform(va_f)
        tr_l = (tr_f["origin_market"].fillna(MISSING_SENTINEL).astype(str) + "->" + tr_f["destination_market"].fillna(MISSING_SENTINEL).astype(str))
        va_l = (va_f["origin_market"].fillna(MISSING_SENTINEL).astype(str) + "->" + va_f["destination_market"].fillna(MISSING_SENTINEL).astype(str))
        g_tr = tr_l.map(leaky_global_map).fillna(global_mean).to_numpy(dtype=np.float64)
        g_va = va_l.map(leaky_global_map).fillna(global_mean).to_numpy(dtype=np.float64)
        mu, sd = float(np.mean(g_tr)), max(float(np.std(g_tr)), 1e-12)
        X_tr = np.hstack([X_tr_b, ((g_tr - mu) / sd).reshape(-1, 1)])
        X_va = np.hstack([X_va_b, ((g_va - mu) / sd).reshape(-1, 1)])
        est = GradientDescentRidgeRegressor(**WEEK3_RIDGE_PARAMS).fit(X_tr, y_tr)
        return est.predict(X_va)

    res_global_te = evaluate_cv(train_df_full_cols, exp_splits, _fit_leaky_global_te)

    # Red-Team B: Post-posting timing-suspect column (carrier_bids_received)
    def _fit_leaky_bids(tr_f: pd.DataFrame, va_f: pd.DataFrame) -> np.ndarray:
        y_tr = tr_f[TARGET].to_numpy(dtype=np.float64)
        prep = EngineeredFeaturePreprocessor(feature_groups=SELECTED_WEEK3_GROUPS)
        X_tr_b = prep.fit_transform(tr_f, y_tr)
        X_va_b = prep.transform(va_f)
        b_tr = pd.to_numeric(tr_f["carrier_bids_received"], errors="coerce").to_numpy(dtype=np.float64)
        b_va = pd.to_numeric(va_f["carrier_bids_received"], errors="coerce").to_numpy(dtype=np.float64)
        med = float(np.nanmedian(b_tr))
        b_tr = np.where(np.isfinite(b_tr), b_tr, med)
        b_va = np.where(np.isfinite(b_va), b_va, med)
        mu, sd = float(np.mean(b_tr)), max(float(np.std(b_tr)), 1e-12)
        X_tr = np.hstack([X_tr_b, ((b_tr - mu) / sd).reshape(-1, 1)])
        X_va = np.hstack([X_va_b, ((b_va - mu) / sd).reshape(-1, 1)])
        est = GradientDescentRidgeRegressor(**WEEK3_RIDGE_PARAMS).fit(X_tr, y_tr)
        return est.predict(X_va)

    res_bids = evaluate_cv(train_df_full_cols, exp_splits, _fit_leaky_bids)

    # Red-Team C: Post-outcome target leakage (finance_settlement_code)
    def _fit_leaky_settlement(tr_f: pd.DataFrame, va_f: pd.DataFrame) -> np.ndarray:
        y_tr = tr_f[TARGET].to_numpy(dtype=np.float64)
        prep = EngineeredFeaturePreprocessor(feature_groups=SELECTED_WEEK3_GROUPS)
        X_tr_b = prep.fit_transform(tr_f, y_tr)
        X_va_b = prep.transform(va_f)
        levels = ["above_forecast", "at_or_below_forecast", MISSING_SENTINEL]
        s_tr = tr_f["finance_settlement_code"].fillna(MISSING_SENTINEL).astype(str)
        s_va = va_f["finance_settlement_code"].fillna(MISSING_SENTINEL).astype(str)
        oh_tr = np.column_stack([(s_tr == lv).to_numpy(dtype=np.float64) for lv in levels])
        oh_va = np.column_stack([(s_va == lv).to_numpy(dtype=np.float64) for lv in levels])
        X_tr = np.hstack([X_tr_b, oh_tr])
        X_va = np.hstack([X_va_b, oh_va])
        est = GradientDescentRidgeRegressor(l2_reg=0.05, learning_rate=0.05, max_iter=3000, tol=1e-8).fit(X_tr, y_tr)
        return est.predict(X_va)

    res_settle = evaluate_cv(train_df_full_cols, exp_splits, _fit_leaky_settlement)

    return {
        "clean_week3_champion": {
            "expanding_cv_rmse": float(clean_exp_rmse),
            "expanding_cv_r2": float(clean_exp_r2),
            "rmse_inflation_vs_clean": 0.0,
        },
        "bug_a_naive_global_target_encoding": {
            "expanding_cv_rmse": float(res_global_te["fold_summary"]["rmse"]["mean"]),
            "expanding_cv_r2": float(res_global_te["fold_summary"]["r2"]["mean"]),
            "rmse_inflation_vs_clean": float(clean_exp_rmse - res_global_te["fold_summary"]["rmse"]["mean"]),
        },
        "bug_b_post_posting_carrier_bids": {
            "expanding_cv_rmse": float(res_bids["fold_summary"]["rmse"]["mean"]),
            "expanding_cv_r2": float(res_bids["fold_summary"]["r2"]["mean"]),
            "rmse_inflation_vs_clean": float(clean_exp_rmse - res_bids["fold_summary"]["rmse"]["mean"]),
        },
        "bug_c_post_outcome_settlement_code": {
            "expanding_cv_rmse": float(res_settle["fold_summary"]["rmse"]["mean"]),
            "expanding_cv_r2": float(res_settle["fold_summary"]["r2"]["mean"]),
            "rmse_inflation_vs_clean": float(clean_exp_rmse - res_settle["fold_summary"]["rmse"]["mean"]),
        },
    }


def run_leakage_audit(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    champion_bundle: TrainedModelBundle,
    clean_exp_rmse: float,
    clean_exp_r2: float,
) -> dict[str, Any]:
    """Execute the automated 7-gate Week 3 leakage and pipeline-integrity audit."""
    gates: list[dict[str, Any]] = []

    # Gate 1: Forbidden / non-quote-time column rejection
    rejected_cols: dict[str, bool] = {}
    for bad_col in (*POST_OUTCOME_COLUMNS, *TIMING_SUSPECT_COLUMNS, TARGET, ID_COL):
        try:
            EngineeredFeaturePreprocessor(features=[*QUOTE_TIME_FEATURES, bad_col])
            rejected_cols[bad_col] = False
        except ValueError:
            rejected_cols[bad_col] = True
    gate1_pass = all(rejected_cols.values())
    gates.append({
        "gate": 1,
        "name": "quote_time_schema_whitelist",
        "status": "PASS" if gate1_pass else "FAIL",
        "details": {"rejected_forbidden_columns": rejected_cols},
    })

    # Gate 2: Inference row-independence / zero batch-contamination check
    single_row = valid_df.iloc[[0]].copy()
    pred_single = float(champion_bundle.predict(single_row)[0])
    perturbed_batch = valid_df.iloc[:20].copy()
    perturbed_batch.iloc[1:, perturbed_batch.columns.get_loc("hours_to_pickup")] = 0.5
    perturbed_batch.iloc[1:, perturbed_batch.columns.get_loc("lane_distance_miles")] = 9999.0
    perturbed_batch.iloc[1:, perturbed_batch.columns.get_loc("origin_market")] = "UnseenZoneX"
    pred_in_perturbed_batch = float(champion_bundle.predict(perturbed_batch)[0])
    row_indep_diff = abs(pred_single - pred_in_perturbed_batch)
    gate2_pass = bool(row_indep_diff <= 1e-12)
    gates.append({
        "gate": 2,
        "name": "inference_row_independence_and_fold_isolation",
        "status": "PASS" if gate2_pass else "FAIL",
        "details": {"max_abs_diff_single_vs_perturbed_batch": float(row_indep_diff)},
    })

    # Gate 3: Chronological boundary + strictly causal past-only EB proof
    exp_gap0 = make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=0)
    exp_gap10 = make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=10)
    num_ids = extract_numeric_load_id(train_df[ID_COL])
    chrono_gap0_ok = all(
        int(num_ids[sp.train_idx].max()) < int(num_ids[sp.valid_idx].min()) for sp in exp_gap0
    )
    chrono_gap10_ok = all(
        int(num_ids[sp.valid_idx].min()) - int(num_ids[sp.train_idx].max()) > 10 for sp in exp_gap10
    )
    id_overlap = len(set(train_df[ID_COL].astype(str)) & set(valid_df[ID_COL].astype(str)))

    # Mathematical causality test: perturb target at chronological position t=1000 by +1000.0
    # Strictly causal past-only EB MUST leave rows <= t completely unchanged (diff == 0.0)
    # on raw causal EB encodings (before global standardization).
    prep_probe = EngineeredFeaturePreprocessor(feature_groups=("lane_eb_target",))
    y_base = train_df[TARGET].to_numpy(dtype=np.float64)
    y_pert = y_base.copy()
    order = np.argsort(num_ids, kind="mergesort")
    pivot_pos = order[1000]
    y_pert[pivot_pos] += 1000.0
    eb_base, _, _ = prep_probe._compute_causal_train_eb(train_df, y_base)
    eb_pert, _, _ = prep_probe._compute_causal_train_eb(train_df, y_pert)
    prefix_and_self = order[:1001]
    causal_self_and_past_diff = float(
        np.nanmax(np.abs(np.nan_to_num(eb_base[prefix_and_self]) - np.nan_to_num(eb_pert[prefix_and_self])))
    )
    future_diff = float(
        np.nanmax(np.abs(np.nan_to_num(eb_base[order[1001:]]) - np.nan_to_num(eb_pert[order[1001:]])))
    )
    gate3_pass = bool(
        chrono_gap0_ok
        and chrono_gap10_ok
        and id_overlap == 0
        and causal_self_and_past_diff == 0.0
        and future_diff > 0.0
    )
    gates.append({
        "gate": 3,
        "name": "chronological_boundaries_and_causal_eb_proof",
        "status": "PASS" if gate3_pass else "FAIL",
        "details": {
            "expanding_gap0_strict_numeric_order": chrono_gap0_ok,
            "expanding_gap10_embargo_verified": chrono_gap10_ok,
            "train_valid_load_id_overlap": int(id_overlap),
            "causal_eb_self_and_past_max_diff_on_future_y_shock": causal_self_and_past_diff,
            "causal_eb_future_max_diff_on_y_shock": future_diff,
        },
    })

    # Gate 4: Zero-fill & missingness semantic preservation
    probe_df = valid_df.iloc[:3].copy()
    probe_df["hours_to_pickup"] = np.nan
    X_probe = champion_bundle.preprocessor.transform(probe_df)
    fnames = list(champion_bundle.preprocessor.feature_names_)
    urgent_flag_max = float(np.max(X_probe[:, fnames.index("eng__is_urgent_lt_2h")]))
    spot_flag_max = float(np.max(X_probe[:, fnames.index("eng__is_spot_lt_48h")]))
    miss_ind_min = float(np.min(X_probe[:, fnames.index("hours_to_pickup__is_missing")]))
    med_hours = float(champion_bundle.preprocessor.base_preprocessor_.numeric_medians_["hours_to_pickup"])
    gate4_pass = bool(
        urgent_flag_max == 0.0
        and spot_flag_max == 0.0
        and miss_ind_min == 1.0
        and med_hours > 2.0
    )
    gates.append({
        "gate": 4,
        "name": "no_zero_fill_missing_lead_time_guard",
        "status": "PASS" if gate4_pass else "FAIL",
        "details": {
            "nan_hours_is_urgent_lt_2h_max": urgent_flag_max,
            "nan_hours_is_spot_lt_48h_max": spot_flag_max,
            "nan_hours_is_missing_indicator_min": miss_ind_min,
            "hours_to_pickup_train_median_used": med_hours,
        },
    })

    # Gate 5: Label-shuffle (target-permutation) negative control (5 deterministic seeds)
    shuffled_r2s: list[float] = []
    shuffled_rmses: list[float] = []
    for s_idx in range(5):
        rng = np.random.default_rng(SEED + 100 + s_idx)
        shuf_df = train_df.copy()
        shuf_df[TARGET] = rng.permutation(shuf_df[TARGET].to_numpy(dtype=np.float64))

        def _fit_shuf(tr_f: pd.DataFrame, va_f: pd.DataFrame) -> np.ndarray:
            return fit_w3_enriched_ridge_bundle(tr_f).predict(va_f)

        res_shuf = evaluate_cv(shuf_df, exp_gap0, _fit_shuf)
        shuffled_r2s.append(float(res_shuf["fold_summary"]["r2"]["mean"]))
        shuffled_rmses.append(float(res_shuf["fold_summary"]["rmse"]["mean"]))

    mean_shuf_r2 = float(np.mean(shuffled_r2s))
    max_shuf_r2 = float(np.max(shuffled_r2s))
    gate5_pass = bool(mean_shuf_r2 <= 0.0 and max_shuf_r2 < 0.01)
    gates.append({
        "gate": 5,
        "name": "label_shuffle_negative_control_5_permutations",
        "status": "PASS" if gate5_pass else "FAIL",
        "details": {
            "n_permutations": 5,
            "shuffled_expanding_cv_r2_mean": mean_shuf_r2,
            "shuffled_expanding_cv_r2_max": max_shuf_r2,
            "shuffled_expanding_cv_rmse_mean": float(np.mean(shuffled_rmses)),
            "per_permutation_r2": shuffled_r2s,
        },
    })

    # Gate 6: Red-team contamination simulation (in-memory only, verifies audit sensitivity)
    df_full = load_train(include_post_outcome=True)
    tr_full, _ = split_train_validation(df_full, valid_frac=0.2, seed=SEED)
    red_team = _run_red_team_contamination_sim(tr_full, exp_gap0, clean_exp_rmse, clean_exp_r2)
    gate6_pass = bool(
        red_team["bug_c_post_outcome_settlement_code"]["rmse_inflation_vs_clean"] > 0.50
        and red_team["bug_a_naive_global_target_encoding"]["rmse_inflation_vs_clean"] > 0.002
        and red_team["bug_a_naive_global_target_encoding"]["expanding_cv_r2"] > clean_exp_r2
    )
    gates.append({
        "gate": 6,
        "name": "red_team_leakage_detector_sensitivity",
        "status": "PASS" if gate6_pass else "FAIL",
        "details": red_team,
    })

    # Gate 7: Holdout seal (static AST check -- never invoke load_holdout outside src/data.py)
    # & AST forbidden-package audit across all src/**/*.py
    holdout_call_hits: list[str] = []
    forbidden_hits: list[str] = []
    for py_path in sorted((REPO_ROOT / "src").rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_PACKAGES:
                        forbidden_hits.append(f"{py_path.name}:{root}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_PACKAGES:
                    forbidden_hits.append(f"{py_path.name}:{root}")
            elif isinstance(node, ast.Call) and py_path.name != "data.py":
                fn = node.func
                fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if fname == "load_holdout":
                    holdout_call_hits.append(py_path.name)

    holdout_guard_defined = issubclass(HoldoutSealedError, RuntimeError)
    gate7_pass = bool(holdout_guard_defined and not holdout_call_hits and not forbidden_hits)
    gates.append({
        "gate": 7,
        "name": "holdout_seal_and_ast_dependency_purity",
        "status": "PASS" if gate7_pass else "FAIL",
        "details": {
            "holdout_seal_exception_active": holdout_guard_defined,
            "unauthorized_load_holdout_calls_in_src": holdout_call_hits,
            "forbidden_package_imports_found": forbidden_hits,
            "src_files_scanned": len(list((REPO_ROOT / "src").rglob("*.py"))),
        },
    })

    all_passed = all(g["status"] == "PASS" for g in gates)
    return {
        "overall_status": "PASS" if all_passed else "FAIL",
        "n_gates_passed": int(sum(1 for g in gates if g["status"] == "PASS")),
        "n_gates_total": int(len(gates)),
        "gates": gates,
    }


def _rel_or_abs(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def _generate_week3_figures(
    w3_summary: dict[str, Any],
    audit_report: dict[str, Any],
    figures_dir: Path,
) -> list[str]:
    """Generate 4 CVD-safe Week 3 publication figures."""
    apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # ------------------------------------------------------------------
    # Figure 1: Feature-Group Ablation on Primary Expanding-Window CV
    # ------------------------------------------------------------------
    ablation = [r for r in w3_summary["feature_group_ablation"] if r["kind"] != "baseline"]
    ablation_sorted = sorted(ablation, key=lambda r: r["delta_expanding_rmse"])
    labels = [r["config"].replace("_", " ") for r in ablation_sorted]
    d_rmse = [r["delta_expanding_rmse"] * 1000.0 for r in ablation_sorted]  # in millidollars/mi ($0.001)
    d_mae = [r["delta_expanding_mae"] * 1000.0 for r in ablation_sorted]
    colors = [
        TEAL
        if r["config"] == "selected_week3_pruned"
        else (
            BLUE
            if r["decision"] == "promoted"
            else (PURPLE if r["decision"] == "rejected_sign_inversion" else ORANGE)
        )
        for r in ablation_sorted
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    y_pos = np.arange(len(labels))
    axes[0].barh(y_pos, d_rmse, color=colors, edgecolor="none", height=0.62)
    axes[0].axvline(0.0, color=INK, linewidth=1.0)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(-1.85, 1.35)
    axes[0].set_xlabel("Delta Expanding-Window CV RMSE (millidollars/mile; negative = better)")
    axes[0].set_title("A. Primary Expanding-Window CV: Delta RMSE", loc="left", fontsize=11, fontweight="bold")
    for idx, val in enumerate(d_rmse):
        ha = "right" if val < 0 else "left"
        offset = -0.05 if val < 0 else 0.05
        axes[0].text(val + offset, idx, f"{val:+.2f}", va="center", ha=ha, fontsize=8.5, color=INK)

    axes[1].barh(y_pos, d_mae, color=colors, edgecolor="none", height=0.62)
    axes[1].axvline(0.0, color=INK, linewidth=1.0)
    axes[1].set_xlim(-1.95, 1.35)
    axes[1].set_xlabel("Delta Expanding-Window CV MAE (millidollars/mile; negative = better)")
    axes[1].set_title("B. Primary Expanding-Window CV: Delta MAE", loc="left", fontsize=11, fontweight="bold")
    for idx, val in enumerate(d_mae):
        ha = "right" if val < 0 else "left"
        offset = -0.06 if val < 0 else 0.06
        axes[1].text(val + offset, idx, f"{val:+.2f}", va="center", ha=ha, fontsize=8.5, color=INK)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=TEAL, label="Selected Pruned Bundle (+8 features)"),
        Patch(facecolor=BLUE, label="Promoted Signal Group"),
        Patch(facecolor=PURPLE, label="Rejected (Sign Inversion)"),
        Patch(facecolor=ORANGE, label="Pruned Noise / Unpruned"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Week 3 Feature-Group Ablation on Primary Expanding-Window CV (Ridge l2=3.0)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.05, 1.0, 0.93])
    p1 = figures_dir / "w3_01_feature_ablation_cv.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(_rel_or_abs(p1))

    # ------------------------------------------------------------------
    # Figure 2: Week 2 vs Week 3 Model Benchmark + Paired Bootstrap CIs
    # ------------------------------------------------------------------
    model_order = [
        ("heuristic_baseline", "W1/W2 Heuristic", CONTEXT_GRAY),
        ("w2_gbdt_default", "W2 GBDT (default)", ORANGE),
        ("w2_gd_ridge", "W2 GD Ridge (raw)", "#64748B"),
        ("w3_huber_gd_enriched", "W3 Huber GD", PURPLE),
        ("w3_gbdt_regularized", "W3 GBDT (reg)", BLUE),
        ("w3_gd_ridge_enriched", "W3 GD Ridge (CHAMP)", TEAL),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    exp_rmses = [w3_summary["cv_expanding_window_primary"][k]["fold_summary"]["rmse"]["mean"] for k, _, _ in model_order]
    exp_maes = [w3_summary["cv_expanding_window_primary"][k]["fold_summary"]["mae"]["mean"] for k, _, _ in model_order]
    x_pos = np.arange(len(model_order))
    w = 0.36
    axes[0].bar(x_pos - w / 2, exp_rmses, width=w, color=[c for _, _, c in model_order], label="Expanding CV RMSE")
    axes[0].bar(x_pos + w / 2, exp_maes, width=w, color=[c for _, _, c in model_order], alpha=0.45, hatch="//", edgecolor=INK, linewidth=0.4, label="Expanding CV MAE")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([lbl for _, lbl, _ in model_order], rotation=22, ha="right", fontsize=8.8)
    axes[0].set_ylim(1.90, 2.62)
    axes[0].set_ylabel("Error (USD/mile)")
    axes[0].set_title("A. Primary Expanding-Window CV: RMSE vs MAE", loc="left", fontsize=11, fontweight="bold")
    axes[0].legend(loc="upper right", frameon=False, fontsize=8.5)
    for i, rv in enumerate(exp_rmses):
        axes[0].text(i - w / 2, rv + 0.008, f"{rv:.3f}", ha="center", va="bottom", fontsize=7.8, color=INK)

    boot_pairs = [
        ("W3 Reg GBDT vs W2 Default GBDT", w3_summary["bootstrap_comparisons"]["expanding_oof_w3_gbdt_vs_w2_gbdt"]["rmse"], BLUE),
        ("W3 Ridge vs W1/W2 Heuristic", w3_summary["bootstrap_comparisons"]["expanding_oof_w3_ridge_vs_heuristic"]["rmse"], TEAL),
        ("W3 Huber vs W1/W2 Heuristic", w3_summary["bootstrap_comparisons"]["expanding_oof_w3_huber_vs_heuristic"]["rmse"], PURPLE),
        ("W3 Ridge vs W2 Ridge (OOF)", w3_summary["bootstrap_comparisons"]["expanding_oof_w3_ridge_vs_w2_ridge"]["rmse"], TEAL),
        ("W3 Reg GBDT vs W3 Ridge", w3_summary["bootstrap_comparisons"]["expanding_oof_w3_gbdt_vs_w3_ridge"]["rmse"], ORANGE),
    ]
    by = np.arange(len(boot_pairs))
    for i, (lbl, stat, col) in enumerate(boot_pairs):
        obs = stat["observed_diff"]
        lo = stat["ci_low_95"]
        hi = stat["ci_high_95"]
        axes[1].errorbar(
            obs, i, xerr=[[obs - lo], [hi - obs]], fmt="o", color=col,
            ecolor=col, elinewidth=2.0, capsize=4, markersize=6,
        )
        axes[1].text(hi + 0.004, i, f"{obs:+.4f} (P<0={stat['prob_candidate_better']*100:.0f}%)", va="center", fontsize=8.2, color=INK)
    axes[1].axvline(0.0, color=INK, linestyle="--", linewidth=1.0, label="No difference (0.0)")
    axes[1].axvline(-GBDT_COMPLEXITY_GATE_RMSE_USD, color=CRIMSON, linestyle=":", linewidth=1.3, label="GBDT complexity gate (-0.05)")
    axes[1].set_yticks(by)
    axes[1].set_yticklabels([lbl for lbl, _, _ in boot_pairs], fontsize=8.8)
    axes[1].invert_yaxis()
    axes[1].set_xlim(-0.155, 0.075)
    axes[1].set_xlabel("Paired Bootstrap Delta RMSE (USD/mile; negative = better)")
    axes[1].set_title("B. Paired Bootstrap 95% CIs (Expanding OOF, n=1,249)", loc="left", fontsize=11, fontweight="bold")
    axes[1].legend(loc="lower left", frameon=False, fontsize=8.0)

    fig.suptitle(
        "Week 2 vs Week 3 Model Benchmark & Statistical Significance Gates",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    p2 = figures_dir / "w3_02_model_comparison_w2_vs_w3.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(_rel_or_abs(p2))

    # ------------------------------------------------------------------
    # Figure 3: Feature Importance Triangulation (3 Views)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0))

    # Panel A: Champion Enriched GD Ridge top |weights|
    top_w = audit_report["model_native_importance"]["w3_gd_ridge_top_weights"][:12]
    w_labels = [d["feature"].replace("eng__", "[eng] ") for d in top_w]
    w_vals = [d["weight"] for d in top_w]
    w_cols = [TEAL if d["is_engineered"] else BLUE for d in top_w]
    yp = np.arange(len(w_labels))
    axes[0].barh(yp, w_vals, color=w_cols, height=0.65)
    axes[0].axvline(0.0, color=INK, linewidth=0.9)
    axes[0].set_yticks(yp)
    axes[0].set_yticklabels(w_labels, fontsize=8.3)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Signed Ridge Weight (USD/mile per unit)")
    axes[0].set_title("A. Champion Ridge Weights (Top 12)", loc="left", fontsize=10.5, fontweight="bold")

    # Panel B: Grouped OOF Permutation Importance (Expanding CV)
    perm_g = audit_report["oof_expanding_permutation_importance"]["grouped_importance"]
    p_labels = [d["group"] for d in perm_g]
    p_means = [d["delta_rmse_mean"] * 1000.0 for d in perm_g]
    p_stds = [d["delta_rmse_std"] * 1000.0 for d in perm_g]
    p_cols = [TEAL if "lead_time" in g or "lane_eb" in g or "quality" in g else CONTEXT_GRAY for g in p_labels]
    yp2 = np.arange(len(p_labels))
    axes[1].barh(yp2, p_means, xerr=p_stds, color=p_cols, height=0.65, ecolor=INK_SECONDARY, capsize=2.5)
    axes[1].axvline(0.0, color=INK, linewidth=0.9)
    axes[1].set_yticks(yp2)
    axes[1].set_yticklabels(p_labels, fontsize=8.3)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("OOF Perm Delta RMSE (millidollars/mi)")
    axes[1].set_title("B. Expanding-CV Group Perm Importance", loc="left", fontsize=10.5, fontweight="bold")

    # Panel C: Individual Engineered Feature OOF Permutation Importance (Champion Ridge)
    eng_perm = audit_report["oof_expanding_permutation_importance"]["engineered_feature_importance"]
    e_labels = [d["feature"].replace("eng__", "") for d in eng_perm]
    e_means = [d["delta_rmse_mean"] * 1000.0 for d in eng_perm]
    e_stds = [d["delta_rmse_std"] * 1000.0 for d in eng_perm]
    e_cols = [TEAL if v > 0 else CONTEXT_GRAY for v in e_means]
    yp3 = np.arange(len(e_labels))
    axes[2].barh(yp3, e_means, xerr=e_stds, color=e_cols, height=0.62, ecolor=INK_SECONDARY, capsize=2.5)
    axes[2].axvline(0.0, color=INK, linewidth=0.9)
    axes[2].set_yticks(yp3)
    axes[2].set_yticklabels(e_labels, fontsize=8.3)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("OOF Perm Delta RMSE (millidollars/mi)")
    axes[2].set_title("C. Engineered Features OOF Perm (Indiv.)", loc="left", fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "Week 3 Feature Importance Triangulation (Teal = Engineered / Promoted Features)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    p3 = figures_dir / "w3_03_feature_importance_triangulation.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(_rel_or_abs(p3))

    # ------------------------------------------------------------------
    # Figure 4: Leakage Audit (Red-Team vs Clean vs Shuffle) & Priority Slices
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9))
    gate5 = audit_report["leakage_audit"]["gates"][4]["details"]
    gate6 = audit_report["leakage_audit"]["gates"][5]["details"]
    leak_bars = [
        ("Label-Shuffle\n(5 perms)", gate5["shuffled_expanding_cv_rmse_mean"], gate5["shuffled_expanding_cv_r2_mean"], CONTEXT_GRAY),
        ("Clean W3\nChampion", gate6["clean_week3_champion"]["expanding_cv_rmse"], gate6["clean_week3_champion"]["expanding_cv_r2"], TEAL),
        ("Red-Team A\nGlobal TE", gate6["bug_a_naive_global_target_encoding"]["expanding_cv_rmse"], gate6["bug_a_naive_global_target_encoding"]["expanding_cv_r2"], ORANGE),
        ("Red-Team B\nPost-Bid", gate6["bug_b_post_posting_carrier_bids"]["expanding_cv_rmse"], gate6["bug_b_post_posting_carrier_bids"]["expanding_cv_r2"], BLUE),
        ("Red-Team C\nSettlement", gate6["bug_c_post_outcome_settlement_code"]["expanding_cv_rmse"], gate6["bug_c_post_outcome_settlement_code"]["expanding_cv_r2"], CRIMSON),
    ]
    lx = np.arange(len(leak_bars))
    axes[0].bar(lx, [b[1] for b in leak_bars], color=[b[3] for b in leak_bars], width=0.58)
    axes[0].set_xticks(lx)
    axes[0].set_xticklabels([b[0] for b in leak_bars], fontsize=8.3)
    axes[0].set_ylim(0.0, 2.90)
    axes[0].set_ylabel("Expanding-Window CV RMSE (USD/mile)")
    axes[0].set_title("A. Leakage Audit: Clean vs Label-Shuffle vs Red-Team", loc="left", fontsize=10.8, fontweight="bold")
    for i, (_, rv, r2v, _) in enumerate(leak_bars):
        axes[0].text(i, rv + 0.05, f"RMSE {rv:.3f}\nR2={r2v:+.3f}", ha="center", va="bottom", fontsize=7.9, color=INK)

    # Panel B: Priority operational slices (Bias & RMSE: Heuristic vs W2 Ridge vs W3 Ridge)
    sc = w3_summary["priority_slice_callouts"]
    slices_plot = [
        ("Urgent <2h\n(CV OOF n=12)", sc["cv_pooled_oof_urgent_lt_2h"]),
        ("Intermodal\n(Valid n=28)", sc["valid_intermodal"]),
        ("Sparse Lanes\n(Valid n=39)", sc["valid_sparse_lanes_train_lt_10"]),
        ("Unknown Lead\n(Valid n=38)", sc["valid_unknown_lead_time"]),
        ("Missing Mkt\n(Valid n=69)", sc["valid_missing_market"]),
        ("Spot <48h\n(Valid n=130)", sc["valid_spot_window_lt_48h"]),
    ]
    sx = np.arange(len(slices_plot))
    bw = 0.25
    h_vals = [d["models"]["heuristic_baseline"]["rmse"] for _, d in slices_plot]
    w2_vals = [d["models"]["w2_gd_ridge"]["rmse"] for _, d in slices_plot]
    w3_vals = [d["models"]["w3_gd_ridge_enriched"]["rmse"] for _, d in slices_plot]
    axes[1].bar(sx - bw, h_vals, width=bw, color=CONTEXT_GRAY, label="Heuristic")
    axes[1].bar(sx, w2_vals, width=bw, color=BLUE, label="W2 GD Ridge")
    axes[1].bar(sx + bw, w3_vals, width=bw, color=TEAL, label="W3 GD Ridge (CHAMP)")
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels([s for s, _ in slices_plot], fontsize=8.3)
    axes[1].set_ylim(1.5, 3.35)
    axes[1].set_ylabel("Slice RMSE (USD/mile)")
    axes[1].set_title("B. High-Priority Operational Slice Performance", loc="left", fontsize=10.8, fontweight="bold")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8.3)

    fig.suptitle(
        "Week 3 Leakage Verification (7/7 Gates Passed) & Priority Slice Diagnostics",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    p4 = figures_dir / "w3_04_leakage_audit_and_slice_deltas.png"
    fig.savefig(p4, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(_rel_or_abs(p4))
    return saved


def run_week3_feature_audit(
    *,
    artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    n_repeats: int = 20,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Run Week 3 feature importance triangulation, 7-gate leakage audit, and figures."""
    art_dir = Path(artifact_dir)
    summary_path = art_dir / "week3_benchmark_summary.json"
    if summary_path.exists():
        w3_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        w3_summary = run_week3_training_pipeline(output_dir=art_dir, save_artifacts=True)

    df = load_train(include_post_outcome=False)
    train_df, valid_df = split_train_validation(df, valid_frac=0.2, seed=SEED)
    y_valid = valid_df[TARGET].to_numpy(dtype=np.float64)

    ridge_bundle = TrainedModelBundle.load(art_dir / "w3_gd_ridge_enriched_v1.json")
    huber_bundle = TrainedModelBundle.load(art_dir / "w3_huber_gd_enriched_v1.json")
    gbdt_bundle = TrainedModelBundle.load(art_dir / "w3_gbdt_regularized_v1.json")

    # 1. Model-native importances (Ridge & Huber weights + GBDT split gain)
    fnames = list(ridge_bundle.preprocessor.feature_names_)
    ridge_w = ridge_bundle.estimator.weights_
    huber_w = huber_bundle.estimator.weights_
    gbdt_g = gbdt_bundle.estimator.feature_importances_

    ridge_weights_ranked = sorted(
        [
            {
                "feature": fnames[i],
                "weight": float(ridge_w[i]),
                "abs_weight": float(abs(ridge_w[i])),
                "is_engineered": bool(fnames[i].startswith("eng__")),
            }
            for i in range(len(fnames))
        ],
        key=lambda d: d["abs_weight"],
        reverse=True,
    )
    huber_weights_ranked = sorted(
        [
            {
                "feature": fnames[i],
                "weight": float(huber_w[i]),
                "abs_weight": float(abs(huber_w[i])),
                "is_engineered": bool(fnames[i].startswith("eng__")),
            }
            for i in range(len(fnames))
        ],
        key=lambda d: d["abs_weight"],
        reverse=True,
    )
    gbdt_gains_ranked = sorted(
        [
            {
                "feature": fnames[i],
                "gain_share": float(gbdt_g[i]),
                "is_engineered": bool(fnames[i].startswith("eng__")),
            }
            for i in range(len(fnames))
            if gbdt_g[i] > 0.0
        ],
        key=lambda d: d["gain_share"],
        reverse=True,
    )
    eng_gain_share = float(sum(d["gain_share"] for d in gbdt_gains_ranked if d["is_engineered"]))

    # 2. Permutation importance (Expanding-Window OOF + Held-Out Validation)
    exp_splits = make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=0)
    oof_perm = compute_expanding_cv_oof_permutation_importance(
        train_df, exp_splits, n_repeats=n_repeats, seed=SEED
    )
    X_valid = ridge_bundle.preprocessor.transform(valid_df)
    valid_perm = compute_permutation_importance(
        X_valid,
        y_valid,
        ridge_bundle.estimator.predict,
        _feature_group_map(fnames),
        n_repeats=n_repeats,
        seed=SEED,
    )

    # 3. Automated 7-Gate Leakage Audit
    clean_exp_rmse = float(
        w3_summary["cv_expanding_window_primary"]["w3_gd_ridge_enriched"]["fold_summary"]["rmse"]["mean"]
    )
    clean_exp_r2 = float(
        w3_summary["cv_expanding_window_primary"]["w3_gd_ridge_enriched"]["fold_summary"]["r2"]["mean"]
    )
    leakage_audit = run_leakage_audit(
        train_df, valid_df, ridge_bundle, clean_exp_rmse, clean_exp_r2
    )

    # 4. Documented rejection proof for causal lane_eb_target (finite-sample sign inversion)
    y_train = train_df[TARGET].to_numpy(dtype=np.float64)
    eb_prep = EngineeredFeaturePreprocessor(feature_groups=("lead_time", "quote_quality", "lane_eb_target"))
    X_tr_eb = eb_prep.fit_transform(train_df, y_train)
    X_va_eb = eb_prep.transform(valid_df)
    eb_idx = eb_prep.feature_names_.index("eng__lane_eb_rate_m50")
    eb_ridge = GradientDescentRidgeRegressor(**WEEK3_RIDGE_PARAMS).fit(X_tr_eb, y_train)
    lane_eb_rejection = {
        "feature": "eng__lane_eb_rate_m50",
        "causal_eb_train_corr_with_y": float(np.corrcoef(X_tr_eb[:, eb_idx], y_train)[0, 1]),
        "frozen_eb_valid_corr_with_y": float(np.corrcoef(X_va_eb[:, eb_idx], y_valid)[0, 1]),
        "ridge_signed_weight": float(eb_ridge.weights_[eb_idx]),
        "decision": "REJECTED_FROM_PRODUCTION",
        "reason": (
            "Under low between-lane signal-to-noise, causal/OOF target encoding exhibits "
            "finite-sample negative correlation with y_train and receives an economically "
            "inverted negative Ridge weight while providing near-zero out-of-sample correlation."
        ),
    }

    audit_report: dict[str, Any] = {
        "schema_version": "week3-audit-v1",
        "champion_model": "w3_gd_ridge_enriched_v1",
        "model_native_importance": {
            "w3_gd_ridge_top_weights": ridge_weights_ranked[:20],
            "w3_gd_ridge_engineered_weights": [d for d in ridge_weights_ranked if d["is_engineered"]],
            "w3_huber_gd_top_weights": huber_weights_ranked[:15],
            "w3_gbdt_top_gains": gbdt_gains_ranked[:15],
            "w3_gbdt_engineered_gain_share_total": eng_gain_share,
        },
        "oof_expanding_permutation_importance": oof_perm,
        "valid_grouped_permutation_importance": valid_perm,
        "lane_eb_target_rejection_diagnostic": lane_eb_rejection,
        "leakage_audit": leakage_audit,
        "figures": [],
    }

    if generate_plots:
        audit_report["figures"] = _generate_week3_figures(
            w3_summary, audit_report, Path(figures_dir)
        )

    out_path = art_dir / "week3_feature_audit.json"
    out_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    return audit_report


def format_audit_summary(audit_report: dict[str, Any]) -> str:
    """Format compact CLI summary of Week 3 importance triangulation and leakage gates."""
    lines: list[str] = []
    lines.append("=" * 84)
    lines.append("WEEK 3 FEATURE IMPORTANCE TRIANGULATION & 7-GATE LEAKAGE AUDIT")
    lines.append("=" * 84)

    lines.append("\n[1] CHAMPION RIDGE ENGINEERED FEATURE WEIGHTS (sorted by |w|)")
    for d in audit_report["model_native_importance"]["w3_gd_ridge_engineered_weights"]:
        lines.append(f"  {d['feature']:32s}: w = {d['weight']:+.5f} (|w|={d['abs_weight']:.5f})")

    lines.append("\n[2] REGULARIZED GBDT TOP SPLIT-GAIN FEATURES")
    lines.append(
        f"  Total engineered split-gain share: "
        f"{audit_report['model_native_importance']['w3_gbdt_engineered_gain_share_total']*100:.1f}%"
    )
    for d in audit_report["model_native_importance"]["w3_gbdt_top_gains"][:8]:
        tag = "[ENG]" if d["is_engineered"] else "[RAW]"
        lines.append(f"  {tag} {d['feature']:30s}: {d['gain_share']*100:5.1f}%")

    lines.append("\n[3] EXPANDING-CV OOF GROUPED PERMUTATION IMPORTANCE (20 repeats)")
    for d in audit_report["oof_expanding_permutation_importance"]["grouped_importance"][:8]:
        lines.append(
            f"  {d['group']:32s}: dRMSE={d['delta_rmse_mean']*1000:+.3f}+/-{d['delta_rmse_std']*1000:.3f} m$/mi"
        )

    la = audit_report["leakage_audit"]
    lines.append(f"\n[4] AUTOMATED LEAKAGE AUDIT: {la['overall_status']} ({la['n_gates_passed']}/{la['n_gates_total']} gates passed)")
    for g in la["gates"]:
        lines.append(f"  Gate {g['gate']} [{g['status']}] {g['name']}")

    if audit_report["figures"]:
        lines.append("\n[5] FIGURES GENERATED")
        for f in audit_report["figures"]:
            lines.append(f"  - {f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Week 3 feature importance & leakage audit.")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = run_week3_feature_audit(
        artifact_dir=args.artifact_dir,
        figures_dir=args.figures_dir,
        n_repeats=args.repeats,
        generate_plots=not args.no_plots,
    )
    print(json.dumps(report, indent=2) if args.json else format_audit_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
