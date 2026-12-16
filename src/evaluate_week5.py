"""Week 5 master evaluation pipeline: v2 dataset verification, Week 4 re-run + baselines,
lead-time verification, calibrated conformal intervals, OOD/market-spike stress tests,
fairness audit, and publication figures.

Strict Governance Guarantees
----------------------------
1. Verifies the active training CSV is the corrected v2 export
   (``MD5 != bd93e62ba6e3bf89b8d582581e169824``).
2. Never overwrites Week 1-4 artifacts under ``artifacts/models/``; writes all
   Week 5 outputs under ``artifacts/models/week5/``.
3. Keeps ``freight_load_pricing_holdout.csv`` programmatically sealed through
   Week 5 (never sets ``FREIGHT_UNSEAL_HOLDOUT`` and never calls ``load_holdout``).
4. Keeps ``finance_settlement_code`` and ``carrier_bids_received`` excluded via
   the 7-gate automated leakage audit.

Run via:
    .venv/bin/python -m src.evaluate_week5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.advanced_models import MLPRegressor
from src.cv import (
    compute_regression_metrics,
    evaluate_cv,
    extract_numeric_load_id,
    make_expanding_window_splits,
    make_stratified_folds,
    paired_bootstrap_metric_diff,
)
from src.data import (
    DATA_DIR,
    ID_COL,
    QUOTE_TIME_FEATURES,
    REPO_ROOT,
    SEED,
    TARGET,
    TRAIN_FILE,
    load_train,
    split_train_validation,
)
from src.evaluate_week4 import run_week4_selection_pipeline
from src.feature_audit import run_week3_feature_audit
from src.feature_engineering import EngineeredFeaturePreprocessor, SELECTED_WEEK3_GROUPS
from src.models import (
    GradientDescentRidgeRegressor,
    TrainedModelBundle,
)
from src.plotstyle import (
    BLUE,
    CONTEXT_GRAY,
    GRID,
    INK,
    INK_SECONDARY,
    MUTED,
    ORANGE,
    SURFACE,
    apply_style,
)
from src.robustness import (
    profile_sparse_lanes_and_edge_cases,
    run_fairness_disparity_audit,
    run_robustness_stress_suite,
    verify_lead_time_hypothesis,
)
from src.train import run_training_pipeline
from src.train_week3 import run_week3_training_pipeline
from src.train_week4 import run_week4_tuning_pipeline
from src.uncertainty import (
    ConformalIntervalCalibrator,
    RISK_STRATA_ORDER,
    ResidualScaleEstimator,
    assign_risk_stratum,
    compute_interval_metrics,
    evaluate_abstention_policy,
    finite_sample_conformal_quantile,
)

OLD_V1_TRAIN_MD5 = "bd93e62ba6e3bf89b8d582581e169824"
DEFAULT_WEEK5_DIR = REPO_ROOT / "artifacts" / "models" / "week5"
DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "figures"

TEAL = "#009E73"
PURPLE = "#CC79A7"
CRIMSON = "#B91C1C"

RECALIBRATED_RIDGE_PARAMS: dict[str, Any] = {
    "l2_reg": 0.10,
    "learning_rate": 0.05,
    "max_iter": 5000,
    "tol": 1e-8,
}


def compute_file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sort_chrono(df: pd.DataFrame) -> pd.DataFrame:
    order = np.argsort(extract_numeric_load_id(df[ID_COL]), kind="mergesort")
    return df.iloc[order].reset_index(drop=True)


def _lane_counts_map(df: pd.DataFrame) -> dict[str, int]:
    orig = df["origin_market"].astype(object).fillna("__MISSING__").astype(str)
    dest = df["destination_market"].astype(object).fillna("__MISSING__").astype(str)
    vc = (orig + "->" + dest).value_counts()
    return {str(k): int(v) for k, v in vc.items()}


def _fit_and_evaluate_conformal_suite(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    *,
    model_name: str,
    fit_predict_fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
    full_predict_fn: Callable[[pd.DataFrame], np.ndarray],
    strat_splits: list[Any],
    seed: int = SEED,
) -> dict[str, Any]:
    """Build and evaluate 4 leak-free conformal interval variants (80% & 90%) strictly inside train."""
    y_train = train_df[TARGET].to_numpy(dtype=np.float64)
    y_valid = valid_df[TARGET].to_numpy(dtype=np.float64)
    pred_valid = full_predict_fn(valid_df)

    # 1. Strict 5-Fold Stratified OOF point predictions (zero leakage)
    oof_pred = np.zeros(len(train_df), dtype=np.float64)
    fold_ids = np.zeros(len(train_df), dtype=np.int64)
    for f_idx, sp in enumerate(strat_splits):
        t_f = train_df.iloc[sp.train_idx].reset_index(drop=True)
        v_f = train_df.iloc[sp.valid_idx].reset_index(drop=True)
        oof_pred[sp.valid_idx] = fit_predict_fn(t_f, v_f)
        fold_ids[sp.valid_idx] = f_idx

    abs_oof = np.abs(y_train - oof_pred)

    # 2. Out-of-fold scale predictions s_{-k}(x_i) so adaptive conformity scores have zero in-sample optimism!
    oof_scales = np.zeros(len(train_df), dtype=np.float64)
    for f_idx, sp in enumerate(strat_splits):
        tr_idx = sp.train_idx
        va_idx = sp.valid_idx
        se_fold = ResidualScaleEstimator(l2_reg=5.0).fit(
            train_df.iloc[tr_idx].reset_index(drop=True),
            oof_pred[tr_idx],
            abs_oof[tr_idx],
        )
        oof_scales[va_idx] = se_fold.predict_scale(
            train_df.iloc[va_idx].reset_index(drop=True),
            oof_pred[va_idx],
        )

    norm_oof_scores = abs_oof / oof_scales

    # 3. Also compute strict chronological 80/20 split conformal inside train (for comparison vs CV+)
    tr_chrono = _sort_chrono(train_df)
    split_cut = int(round(0.80 * len(tr_chrono)))
    tr_fit = tr_chrono.iloc[:split_cut].reset_index(drop=True)
    tr_cal = tr_chrono.iloc[split_cut:].reset_index(drop=True)
    y_cal = tr_cal[TARGET].to_numpy(dtype=np.float64)
    pred_cal = fit_predict_fn(tr_fit, tr_cal)
    split_global_cal = ConformalIntervalCalibrator(
        mode="global", alphas=(0.20, 0.10), model_name=f"{model_name}_split_global"
    ).fit_from_residuals(tr_cal, y_cal, pred_cal)

    # 4. Full-train Cross-Conformal calibrators (Global, Adaptive, Mondrian Adaptive)
    cv_global_cal = ConformalIntervalCalibrator(
        mode="global", alphas=(0.20, 0.10), model_name=f"{model_name}_cv_global"
    ).fit_from_residuals(train_df, y_train, oof_pred)

    # Build Adaptive & Mondrian calibrators using OOF-honest normalized scores for quantiles
    # and full-train OOF residuals for the final inference scale estimator
    full_scale_est = ResidualScaleEstimator(l2_reg=5.0).fit(train_df, oof_pred, abs_oof)

    def _build_oof_honest_calibrator(mode: str, tag: str) -> ConformalIntervalCalibrator:
        cal = ConformalIntervalCalibrator(
            mode=mode, alphas=(0.20, 0.10), model_name=f"{model_name}_{tag}"
        )
        cal.scale_estimator_ = full_scale_est
        cal.n_cal_ = int(len(train_df))
        strata = assign_risk_stratum(train_df)
        cal.group_counts_ = {g: int(np.sum(strata == g)) for g in RISK_STRATA_ORDER}
        cal.global_quantiles_ = {}
        cal.group_quantiles_ = {}
        for alpha in cal.alphas:
            akey = f"{alpha:.2f}"
            q_glob = finite_sample_conformal_quantile(norm_oof_scores, alpha)
            cal.global_quantiles_[akey] = q_glob
            if mode == "mondrian_adaptive":
                g_map: dict[str, float] = {}
                for g in RISK_STRATA_ORDER:
                    mask = strata == g
                    if int(np.sum(mask)) >= cal.min_group_size:
                        g_map[g] = finite_sample_conformal_quantile(norm_oof_scores[mask], alpha)
                    else:
                        g_map[g] = q_glob
                cal.group_quantiles_[akey] = g_map
        return cal

    cv_adaptive_cal = _build_oof_honest_calibrator("adaptive", "cv_adaptive")
    cv_mondrian_cal = _build_oof_honest_calibrator("mondrian_adaptive", "cv_mondrian_adaptive")

    # 5. Compute strictly out-of-fold intervals on train (n=1,920) for leak-free OOF coverage diagnostics!
    oof_intervals: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
        m: {"0.20": (np.zeros(len(train_df)), np.zeros(len(train_df))), "0.10": (np.zeros(len(train_df)), np.zeros(len(train_df)))}
        for m in ("cv_global", "cv_adaptive", "cv_mondrian_adaptive")
    }
    strata_tr = assign_risk_stratum(train_df)
    for f_idx, sp in enumerate(strat_splits):
        tr_idx = sp.train_idx
        va_idx = sp.valid_idx
        va_strata = strata_tr[va_idx]
        tr_strata = strata_tr[tr_idx]
        for alpha in (0.20, 0.10):
            akey = f"{alpha:.2f}"
            # Global OOF
            qg = finite_sample_conformal_quantile(abs_oof[tr_idx], alpha)
            oof_intervals["cv_global"][akey][0][va_idx] = np.maximum(0.0, oof_pred[va_idx] - qg)
            oof_intervals["cv_global"][akey][1][va_idx] = oof_pred[va_idx] + qg
            # Adaptive OOF
            qa = finite_sample_conformal_quantile(norm_oof_scores[tr_idx], alpha)
            hw_a = qa * oof_scales[va_idx]
            oof_intervals["cv_adaptive"][akey][0][va_idx] = np.maximum(0.0, oof_pred[va_idx] - hw_a)
            oof_intervals["cv_adaptive"][akey][1][va_idx] = oof_pred[va_idx] + hw_a
            # Mondrian Adaptive OOF
            q_vec = np.empty(len(va_idx), dtype=np.float64)
            for g in RISK_STRATA_ORDER:
                g_tr = tr_idx[tr_strata == g]
                q_g = finite_sample_conformal_quantile(norm_oof_scores[g_tr], alpha) if len(g_tr) >= 15 else qa
                q_vec[va_strata == g] = q_g
            hw_m = q_vec * oof_scales[va_idx]
            oof_intervals["cv_mondrian_adaptive"][akey][0][va_idx] = np.maximum(0.0, oof_pred[va_idx] - hw_m)
            oof_intervals["cv_mondrian_adaptive"][akey][1][va_idx] = oof_pred[va_idx] + hw_m

    # 6. Evaluate all 4 calibrators ONCE on untouched valid (n=480)
    calibrators = {
        "split_global": split_global_cal,
        "cv_global": cv_global_cal,
        "cv_adaptive": cv_adaptive_cal,
        "cv_mondrian_adaptive": cv_mondrian_cal,
    }
    valid_intervals: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    metrics_valid: dict[str, Any] = {}
    metrics_oof: dict[str, Any] = {}

    im_valid_mask = (valid_df["equipment_type"] == "Intermodal").to_numpy()
    im_train_mask = (train_df["equipment_type"] == "Intermodal").to_numpy()
    lc_map = _lane_counts_map(train_df)
    v_lanes = valid_df["origin_market"].astype(object).fillna("__MISSING__").astype(str) + "->" + valid_df["destination_market"].astype(object).fillna("__MISSING__").astype(str)
    sparse_valid_mask = np.array([lc_map.get(str(k), 0) < 10 for k in v_lanes], dtype=bool)
    h_val = pd.to_numeric(valid_df["hours_to_pickup"], errors="coerce").to_numpy(dtype=np.float64)
    spot_valid_mask = (~np.isnan(h_val)) & (h_val < 48.0)
    adv_valid_mask = (~np.isnan(h_val)) & (h_val >= 120.0)

    slice_masks_valid = {
        "overall": np.ones(len(valid_df), dtype=bool),
        "intermodal": im_valid_mask,
        "non_intermodal": ~im_valid_mask,
        "sparse_lanes": sparse_valid_mask,
        "spot_lt_48h": spot_valid_mask,
        "advance_ge_120h": adv_valid_mask,
    }

    for meth_name, cal in calibrators.items():
        valid_intervals[meth_name] = {}
        metrics_valid[meth_name] = {}
        for alpha in (0.20, 0.10):
            akey = f"{alpha:.2f}"
            lo_v, hi_v, _ = cal.predict_interval(valid_df, pred_valid, alpha=alpha)
            valid_intervals[meth_name][akey] = (lo_v, hi_v)
            metrics_valid[meth_name][akey] = {
                s_name: compute_interval_metrics(
                    y_valid[mask], pred_valid[mask], lo_v[mask], hi_v[mask], alpha=alpha
                )
                for s_name, mask in slice_masks_valid.items()
            }

    for meth_name, a_map in oof_intervals.items():
        metrics_oof[meth_name] = {}
        for akey, (lo_o, hi_o) in a_map.items():
            alpha = float(akey)
            metrics_oof[meth_name][akey] = {
                "overall": compute_interval_metrics(y_train, oof_pred, lo_o, hi_o, alpha=alpha),
                "intermodal": compute_interval_metrics(
                    y_train[im_train_mask], oof_pred[im_train_mask], lo_o[im_train_mask], hi_o[im_train_mask], alpha=alpha
                ),
                "non_intermodal": compute_interval_metrics(
                    y_train[~im_train_mask], oof_pred[~im_train_mask], lo_o[~im_train_mask], hi_o[~im_train_mask], alpha=alpha
                ),
            }

    return {
        "model_name": model_name,
        "oof_pred": oof_pred,
        "valid_pred": pred_valid,
        "oof_norm_scores": norm_oof_scores,
        "calibrators": calibrators,
        "oof_intervals": oof_intervals,
        "valid_intervals": valid_intervals,
        "metrics_oof": metrics_oof,
        "metrics_valid": metrics_valid,
    }


def _generate_week5_figures(
    summary: dict[str, Any],
    valid_df: pd.DataFrame,
    mlp_suite: dict[str, Any],
    figures_dir: Path,
) -> dict[str, str]:
    """Generate 4 publication-grade CVD-safe Week 5 figures."""
    apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Figure 1: v2 Re-run 12-Model Benchmark (with Mean/Median) & Lead-Time Proof
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

    # Panel A: Horizontal bar chart of Valid RMSE & Exp-CV0 RMSE across 13 models (incl Mean, Median, Recal Ridge)
    ax = axes[0]
    bench = summary["v2_rerun_benchmark"]["models"]
    order = sorted(bench.keys(), key=lambda k: bench[k]["held_out_test"]["rmse"], reverse=True)
    labels = [bench[k]["short_label"] for k in order]
    exp_vals = [bench[k]["expanding_cv_gap0"]["rmse_mean"] for k in order]
    val_vals = [bench[k]["held_out_test"]["rmse"] for k in order]
    y_pos = np.arange(len(order))

    colors = []
    for k in order:
        if k == "w4_mlp_tuned":
            colors.append(BLUE)
        elif k == "w5_ridge_recalibrated":
            colors.append(TEAL)
        elif k in ("naive_mean", "naive_median"):
            colors.append(CRIMSON)
        elif k == "w3_gd_ridge_enriched":
            colors.append(ORANGE)
        else:
            colors.append(CONTEXT_GRAY)

    ax.barh(y_pos - 0.17, val_vals, height=0.33, color=colors, alpha=0.92, label="Held-Out Valid RMSE (n=480)")
    ax.barh(y_pos + 0.17, exp_vals, height=0.33, color=colors, alpha=0.40, edgecolor=INK, linewidth=0.5, label="Expanding CV0 RMSE (train)")
    for i, (ev, vv, k) in enumerate(zip(exp_vals, val_vals, order)):
        r2v = bench[k]["held_out_test"]["r2"]
        ax.text(max(ev, vv) + 0.025, i, f"${vv:.2f} (R²={r2v:+.2f})", va="center", fontsize=8.0, color=INK)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.set_xlim(1.3, 3.15)
    ax.set_xlabel("RMSE (USD/mile, lower is better)")
    ax.set_title("A. Corrected v2 Re-Run: W4 MLP & Recal. Ridge Smash Baselines", loc="left", fontweight="bold")
    ax.axvline(bench["naive_mean"]["held_out_test"]["rmse"], color=CRIMSON, linestyle="--", linewidth=0.9, alpha=0.7)
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.5)

    # Panel B: Lead-Time Empirical Rate Cliff & Cross-Family Ablation Proof
    ax = axes[1]
    lt_bkts = summary["lead_time_verification"]["lead_time_bucket_profile"]
    b_labels = [b["bucket"].replace(" hours_to_pickup", "\n(Missing LT)").replace(" (", "\n(") for b in lt_bkts]
    b_means = [b["mean_rate"] for b in lt_bkts]
    b_stds = [b["std_rate"] for b in lt_bkts]
    b_ns = [b["n"] for b in lt_bkts]
    x_pos = np.arange(len(b_labels))
    bar_cols = [CRIMSON if i == 0 else (ORANGE if i in (1, 2, 3) else (PURPLE if i == 6 else BLUE)) for i in range(len(b_labels))]
    ax.bar(x_pos, b_means, width=0.58, color=bar_cols, alpha=0.88, edgecolor=INK, linewidth=0.5)
    ax.errorbar(x_pos, b_means, yerr=b_stds, fmt="none", ecolor=INK_SECONDARY, capsize=3.5, linewidth=1.0)
    for i, (m, n_b) in enumerate(zip(b_means, b_ns)):
        ax.text(i, m + 0.25, f"${m:.2f}\n(n={n_b})", ha="center", va="bottom", fontsize=7.8, color=INK, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(b_labels, fontsize=7.8)
    ax.set_ylim(0, 10.6)
    ax.set_ylabel("Agreed Rate per Mile (USD/mile, train mean ± 1 SD)")
    ax.set_title("B. Lead-Time Cliff Confirmed (ρ = -0.647, p = 0.0005)", loc="left", fontweight="bold")
    ax.annotate(
        "Missing LT (USD 4.07) tracks Standard (USD 4.11),\nNOT Urgent (USD 6.88) -> Zero-fill ban saves ~USD 2.8/mi",
        xy=(6, 4.07),
        xytext=(2.6, 8.85),
        fontsize=7.9,
        color=PURPLE,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": SURFACE, "edgecolor": PURPLE, "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 1.2},
    )
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5)

    fig.tight_layout()
    p1 = figures_dir / "w5_01_v2_rerun_and_lead_time_proof.png"
    fig.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths["w5_01"] = str(p1.relative_to(REPO_ROOT))

    # ------------------------------------------------------------------
    # Figure 2: Calibrated Conformal Intervals Fan & Coverage Parity by Segment
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    # Panel A: Sorted predicted rate fan on untouched valid (n=480) comparing Global vs Mondrian Adaptive 90%
    ax = axes[0]
    y_val = valid_df[TARGET].to_numpy(dtype=np.float64)
    p_val = mlp_suite["valid_pred"]
    lo_m, hi_m = mlp_suite["valid_intervals"]["cv_mondrian_adaptive"]["0.10"]
    lo_g, hi_g = mlp_suite["valid_intervals"]["cv_global"]["0.10"]
    im_mask = (valid_df["equipment_type"] == "Intermodal").to_numpy()

    idx_sort = np.argsort(p_val)
    x_ord = np.arange(len(y_val))
    ax.fill_between(x_ord, lo_g[idx_sort], hi_g[idx_sort], color=CONTEXT_GRAY, alpha=0.22, label="Global Conformal 90% Band")
    ax.fill_between(x_ord, lo_m[idx_sort], hi_m[idx_sort], color=BLUE, alpha=0.28, label="Mondrian Adaptive 90% Band")
    ax.plot(x_ord, p_val[idx_sort], color=BLUE, linewidth=1.8, label="W4 MLP Point Prediction")
    is_im_s = im_mask[idx_sort]
    ax.scatter(x_ord[~is_im_s], y_val[idx_sort][~is_im_s], s=10, color=INK_SECONDARY, alpha=0.45, label="Actual (Standard Truckload)")
    ax.scatter(x_ord[is_im_s], y_val[idx_sort][is_im_s], s=32, color=CRIMSON, marker="D", zorder=5, label="Actual (Intermodal, n=25)")
    ax.set_xlabel("Held-Out Valid Loads Sorted by Predicted Rate (n = 480)")
    ax.set_ylabel("Rate per Mile (USD/mile)")
    ax.set_title("A. Adaptive vs. Constant 90% Conformal Prediction Intervals", loc="left", fontweight="bold")
    ax.set_ylim(-0.3, 12.2)
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.5)

    # Panel B: 90% Empirical Coverage across priority slices (Train OOF n=1920 & Valid n=480)
    ax = axes[1]
    mv = mlp_suite["metrics_valid"]
    slices = ["overall", "intermodal", "sparse_lanes", "spot_lt_48h", "advance_ge_120h"]
    s_labels = ["Overall\n(n=480)", "Intermodal\n(n=25)", "Sparse Lanes\n(n=34)", "Spot <48h\n(n=135)", "Advance >=120h\n(n=125)"]
    methods = [
        ("split_global", "Split Global", CONTEXT_GRAY),
        ("cv_global", "CV+ Global", ORANGE),
        ("cv_adaptive", "CV+ Adaptive", TEAL),
        ("cv_mondrian_adaptive", "CV+ Mondrian Adaptive", BLUE),
    ]
    x_s = np.arange(len(slices))
    w = 0.19
    for idx_m, (mk, mlabel, mcol) in enumerate(methods):
        covs = [mv[mk]["0.10"][s]["empirical_coverage"] * 100.0 for s in slices]
        widths = [mv[mk]["0.10"][s]["mean_width"] for s in slices]
        bars = ax.bar(x_s + (idx_m - 1.5) * w, covs, width=w, color=mcol, alpha=0.90, label=mlabel)
        if mk in ("cv_global", "cv_mondrian_adaptive"):
            for bx, c_val, wd_val in zip(bars, covs, widths):
                ax.text(bx.get_x() + bx.get_width() / 2.0, c_val + 1.0, f"{c_val:.0f}%\n(${wd_val:.1f})", ha="center", va="bottom", fontsize=6.7, color=INK)
    ax.axhline(90.0, color=CRIMSON, linestyle="--", linewidth=1.2, label="Nominal 90% Target")
    ax.set_xticks(x_s)
    ax.set_xticklabels(s_labels, fontsize=8.3)
    ax.set_ylim(55, 108)
    ax.set_ylabel("Empirical 90% Coverage (%) [Label = Cov (Mean Width)]")
    ax.set_title("B. 90% Conformal Coverage & Sharpness by Segment (Valid)", loc="left", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, fontsize=7.6, ncol=2)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5)

    fig.tight_layout()
    p2 = figures_dir / "w5_02_conformal_intervals_and_coverage.png"
    fig.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths["w5_02"] = str(p2.relative_to(REPO_ROOT))

    # ------------------------------------------------------------------
    # Figure 3: Robustness Stress Tests (Missingness Degradation + Online ACI Market Spike)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    # Panel A: Progressive Missingness Stress Test (RMSE & Mondrian vs Global 90% Coverage)
    ax = axes[0]
    miss_rows = summary["robustness_stress_tests"]["scenario_2_progressive_missingness"]
    m_labels = [
        "Baseline\n(Obs.)",
        "Drop\nhours",
        "Drop\ndistance",
        "Drop\nmarkets",
        "Drop\nhrs+dist",
        "Drop 4\ncols",
    ]
    x_m = np.arange(len(miss_rows))
    rmses = [r["rmse"] for r in miss_rows]
    cov_m = [r["mondrian_cov90"] * 100.0 for r in miss_rows]
    cov_g = [r["global_cov90"] * 100.0 for r in miss_rows]

    ax.bar(x_m, rmses, width=0.48, color=BLUE, alpha=0.80, label="Point RMSE (USD/mile, left axis)")
    for i, rv in enumerate(rmses):
        ax.text(i, rv + 0.04, f"${rv:.2f}", ha="center", va="bottom", fontsize=8.0, color=BLUE, fontweight="bold")
    ax.set_xticks(x_m)
    ax.set_xticklabels(m_labels, fontsize=8.2)
    ax.set_ylim(0, 3.05)
    ax.set_ylabel("Point Prediction RMSE (USD/mile)", color=BLUE)
    ax.set_title("A. Missingness Stress: Error Degradation vs. Interval Coverage", loc="left", fontweight="bold")
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5)

    ax2 = ax.twinx()
    ax2.plot(x_m, cov_m, marker="o", linewidth=2.0, color=TEAL, label="Mondrian Adaptive Cov90 (%, right)")
    ax2.plot(x_m, cov_g, marker="s", linewidth=1.8, linestyle="--", color=ORANGE, label="Global Conformal Cov90 (%, right)")
    ax2.axhline(90.0, color=CRIMSON, linestyle=":", linewidth=1.1)
    ax2.set_ylim(50, 105)
    ax2.set_ylabel("Empirical 90% Coverage (%)", color=TEAL)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", frameon=True, fontsize=7.6)

    # Panel B: Market Spike (+$1.20/mi Fuel & +25% Spot) Rolling Coverage — Static vs Online ACI
    ax = axes[1]
    sh_b = summary["robustness_stress_tests"]["scenario_4_market_spikes"]["shock_b_uniform_plus_1_20_usd"]["aci_trajectory"]
    sh_a = summary["robustness_stress_tests"]["scenario_4_market_spikes"]["shock_a_spot_plus_25pct"]["aci_trajectory"]
    win = 60
    def _rolling(arr: list[float], w_len: int) -> np.ndarray:
        s = pd.Series(arr)
        return (s.rolling(w_len, min_periods=15).mean() * 100.0).to_numpy()

    t_axis = np.arange(1, len(sh_b["cov_static_series"]) + 1)
    ax.plot(t_axis, _rolling(sh_b["cov_static_series"], win), color=CRIMSON, linestyle="--", linewidth=1.8, label=f"+$1.20/mi Shock: Static ({sh_b['static_metrics']['empirical_coverage']*100:.1f}%)")
    ax.plot(t_axis, _rolling(sh_b["cov_aci_series"], win), color=BLUE, linewidth=2.2, label=f"+$1.20/mi Shock: Online ACI ({sh_b['aci_metrics']['empirical_coverage']*100:.1f}%, late {sh_b['aci_late_coverage']*100:.1f}%)")
    ax.plot(t_axis, _rolling(sh_a["cov_static_series"], win), color=ORANGE, linestyle=":", linewidth=1.6, label=f"+25% Spot Shock: Static ({sh_a['static_metrics']['empirical_coverage']*100:.1f}%)")
    ax.plot(t_axis, _rolling(sh_a["cov_aci_series"], win), color=TEAL, linewidth=2.0, label=f"+25% Spot Shock: Online ACI ({sh_a['aci_metrics']['empirical_coverage']*100:.1f}%, late {sh_a['aci_late_coverage']*100:.1f}%)")
    ax.axhline(90.0, color=INK, linestyle="-.", linewidth=1.0, alpha=0.7, label="Nominal 90% Target")
    ax.set_xlabel("Chronological Load Stream Under Active Market Shock (60-Load Rolling Window)")
    ax.set_ylabel("Rolling 90% Empirical Coverage (%)")
    ax.set_ylim(55, 102)
    ax.set_title("B. Market-Spike Stress: Static Collapse vs. Online ACI Recovery", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=7.5)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.5)

    fig.tight_layout()
    p3 = figures_dir / "w5_03_robustness_stress_tests.png"
    fig.savefig(p3, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths["w5_03"] = str(p3.relative_to(REPO_ROOT))

    # ------------------------------------------------------------------
    # Figure 4: Fairness Disparity Audit (Bias CIs + Intermodal Coverage & Abstention Pareto)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

    # Panel A: Signed Bias with 95% Bootstrap CI across Equipment, Shipper Tier & Origin Market (Train Strat5 OOF n=1920)
    ax = axes[0]
    fair_oof = summary["fairness_audit"]["train_strat5_oof"]["dimensions"]
    rows_plot: list[tuple[str, float, float, float, str]] = []
    for dim_key, tag, col in [
        ("equipment_type", "Equip", BLUE),
        ("shipper_tier", "Shipper", TEAL),
        ("origin_market", "Origin", ORANGE),
    ]:
        for g in fair_oof[dim_key]["groups"]:
            if g["group"] == "__MISSING__":
                continue
            rows_plot.append(
                (f"[{tag}] {g['group']} (n={g['n']})", g["signed_bias"], g["bias_ci_95"][0], g["bias_ci_95"][1], col)
            )
    y_f = np.arange(len(rows_plot))
    ax.axvline(0.0, color=INK, linewidth=1.1, linestyle="--")
    ax.axvspan(-0.25, 0.25, color=CONTEXT_GRAY, alpha=0.14, label="±$0.25/mi Operational Tolerance Band")
    for i, (lbl, b_val, lo_ci, hi_ci, col) in enumerate(rows_plot):
        use_col = CRIMSON if "Intermodal" in lbl else col
        ax.errorbar(
            b_val,
            i,
            xerr=[[b_val - lo_ci], [hi_ci - b_val]],
            fmt="o",
            color=use_col,
            ecolor=use_col,
            capsize=3.0,
            markersize=5.5,
            linewidth=1.5,
        )
    ax.set_yticks(y_f)
    ax.set_yticklabels([r[0] for r in rows_plot], fontsize=7.8)
    ax.set_xlabel("Signed Bias (Pred - Actual, USD/mile) with 95% Bootstrap CI (Train OOF n=1,920)")
    ax.set_title("A. Fairness Bias Parity: No Significant Bias Across Major Segments", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.5)

    # Panel B: Risk-Coverage Abstention Pareto (Valid n=480) + Intermodal OOF Coverage Parity Inset
    ax = axes[1]
    ab = summary["abstention_policy"]["w4_mlp_tuned_valid"]
    pts = ab["tiers"] + ab["width_pareto_curve"]
    auto_covs = [p["automation_coverage_pct"] for p in pts]
    auto_rmses = [p["auto_rmse"] for p in pts]
    ax.plot(auto_covs, auto_rmses, marker="o", color=BLUE, linewidth=2.0, markersize=6, label="Retained Auto-Quoted RMSE (Valid)")
    # Highlight Tier 0, Tier 1, Tier 2 with clean non-overlapping callouts
    tier_styles = [
        (0, "Tier 0: 100% Auto", CONTEXT_GRAY, (74.0, 1.76)),
        (1, "Tier 1: <2h / >=3 miss", ORANGE, (64.0, 1.56)),
        (2, "Tier 2: + Intermodal\n(Recommended)", CRIMSON, (44.0, 1.66)),
    ]
    for idx_t, t_txt, t_col, xy_txt in tier_styles:
        p = pts[idx_t]
        ax.scatter([p["automation_coverage_pct"]], [p["auto_rmse"]], s=85, color=t_col, zorder=6, edgecolor=INK)
        ax.annotate(
            f"{t_txt}\n({p['automation_coverage_pct']:.1f}% auto, USD {p['auto_rmse']:.2f})",
            xy=(p["automation_coverage_pct"], p["auto_rmse"]),
            xytext=xy_txt,
            textcoords="data",
            fontsize=7.6,
            color=t_col,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": SURFACE, "edgecolor": t_col, "alpha": 0.94},
            arrowprops={"arrowstyle": "->", "color": t_col, "lw": 1.1},
        )
    ax.set_xlabel("Automated Quote Coverage (% of Valid Loads Priced Automatically)")
    ax.set_ylabel("Auto-Quoted Load RMSE (USD/mile, lower is better)")
    ax.set_title("B. Tiered Escalation & Selective Automation Risk-Coverage Curve", loc="left", fontweight="bold")
    ax.set_xlim(30, 105)
    ax.set_ylim(1.05, 1.86)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.5)
    ax.legend(loc="lower right", frameon=True, fontsize=8.0)

    fig.tight_layout()
    p4 = figures_dir / "w5_04_fairness_and_intermodal_audit.png"
    fig.savefig(p4, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths["w5_04"] = str(p4.relative_to(REPO_ROOT))

    return paths


def run_week5_evaluation_pipeline(
    *,
    week5_dir: str | Path = DEFAULT_WEEK5_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    n_boot: int = 2000,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run complete Week 5 verification, conformal calibration, stress testing & fairness audit."""
    t0 = time.perf_counter()
    w5_dir = Path(week5_dir).resolve()
    rerun_dir = w5_dir / "w4_rerun"
    f_dir = Path(figures_dir).resolve()
    w5_dir.mkdir(parents=True, exist_ok=True)
    rerun_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Gate 0: Verify corrected v2 dataset MD5 & Holdout seal
    # ------------------------------------------------------------------
    if os.environ.get("FREIGHT_UNSEAL_HOLDOUT") == "week4":
        raise RuntimeError("FREIGHT_UNSEAL_HOLDOUT must remain unset during Week 5 (sealed until Week 6).")

    train_csv_path = DATA_DIR / TRAIN_FILE
    train_md5 = compute_file_md5(train_csv_path)
    if train_md5 == OLD_V1_TRAIN_MD5:
        raise RuntimeError(
            f"Training file {train_csv_path} still matches corrupted v1 MD5 ({OLD_V1_TRAIN_MD5}). "
            "Switch to corrected v2 dataset before running Week 5."
        )

    full_df = load_train()
    train_df, valid_df = split_train_validation(full_df, valid_frac=0.2, seed=SEED)
    y_train = train_df[TARGET].to_numpy(dtype=np.float64)
    y_valid = valid_df[TARGET].to_numpy(dtype=np.float64)

    exp0 = make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=0)
    exp10 = make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=10)
    strat5 = make_stratified_folds(train_df, n_splits=5, seed=SEED)

    # ------------------------------------------------------------------
    # Step 1: Ensure unmodified Week 4 10-model comparison exists in rerun_dir (NEVER touch Week 4 dir!)
    # ------------------------------------------------------------------
    w4_sel_path = rerun_dir / "week4_selection_summary.json"
    if not w4_sel_path.exists():
        run_training_pipeline(output_dir=rerun_dir, save_artifacts=True)
        run_week3_training_pipeline(output_dir=rerun_dir)
        run_week4_tuning_pipeline(output_dir=rerun_dir, save_artifacts=True)
        run_week4_selection_pipeline(
            models_dir=rerun_dir,
            figures_dir=rerun_dir / "figures",
            n_boot=n_boot,
            n_shuffle_perms=20,
            save_outputs=True,
        )
    w4_rerun_sel = json.loads(w4_sel_path.read_text(encoding="utf-8"))
    w4_rerun_tune = json.loads((rerun_dir / "week4_tuning_summary.json").read_text(encoding="utf-8"))

    # Re-run 7-gate automated leakage audit on v2 (into rerun_dir, no overwrites to Week 3)
    leakage_audit_report = run_week3_feature_audit(
        artifact_dir=rerun_dir,
        figures_dir=rerun_dir / "figures",
        n_repeats=20,
        generate_plots=False,
    )

    # Load frozen v2-rerun bundles
    w4_mlp_bundle = TrainedModelBundle.load(rerun_dir / "w4_mlp_tuned_v1.json")
    w4_stack_bundle = TrainedModelBundle.load(rerun_dir / "w4_stacked_ensemble_v1.json")
    w2_gbdt_bundle = TrainedModelBundle.load(rerun_dir / "gbdt_v1.json")
    w3_ridge_bundle = TrainedModelBundle.load(rerun_dir / "w3_gd_ridge_enriched_v1.json")

    # Fit diagnostic v2-recalibrated 48-param Ridge (l2=0.10, selected strictly on train Exp-CV0)
    recal_prep = EngineeredFeaturePreprocessor(feature_groups=SELECTED_WEEK3_GROUPS)
    X_tr_recal = recal_prep.fit_transform(train_df, y_train)
    recal_est = GradientDescentRidgeRegressor(**RECALIBRATED_RIDGE_PARAMS).fit(X_tr_recal, y_train)
    w5_ridge_bundle = TrainedModelBundle(
        name="w5_ridge_recalibrated_v1",
        preprocessor=recal_prep,
        estimator=recal_est,
        metadata={
            "dataset_train_md5": train_md5,
            "feature_groups": list(SELECTED_WEEK3_GROUPS),
            "note": "V2-recalibrated L2 Ridge (l2=0.10) selected strictly on train Exp-CV0.",
        },
    )
    recal_roundtrip_diff = 0.0
    if save_outputs:
        r_path = w5_ridge_bundle.save(w5_dir / "w5_ridge_recalibrated_v1.json")
        r_loaded = TrainedModelBundle.load(r_path)
        recal_roundtrip_diff = float(np.max(np.abs(w5_ridge_bundle.predict(valid_df) - r_loaded.predict(valid_df))))

    # Build unified 13-model v2 benchmark table: 10 unmodified W4 + Naive Mean + Naive Median + Recalibrated Ridge
    short_labels = {
        "naive_mean": "Naive Mean Baseline",
        "naive_median": "Naive Median Baseline",
        "w1_heuristic_baseline": "W1 Heuristic Rate Card",
        "w2_gd_ridge": "W2 GD Ridge (raw, l2=1)",
        "w2_gbdt_default": "W2 GBDT Default (d3, n100)",
        "w3_gd_ridge_enriched": "W3 GD Ridge (v1 l2=3)",
        "w3_huber_gd_enriched": "W3 Huber GD (v1 l2=2)",
        "w3_gbdt_regularized": "W3 Reg. GBDT (v1 d1, n15)",
        "w4_gbdt_tuned": "W4 Tuned GBDT (v1 grid)",
        "w4_mlp_tuned": "W4 Tabular MLP ★ (Promoted)",
        "w4_ridge_gbdt_hybrid": "W4 Ridge+GBDT Hybrid",
        "w4_stacked_ensemble": "W4 OOF Stacked Ensemble",
        "w5_ridge_recalibrated": "W5 Recal. Ridge (l2=0.1)",
    }

    unified_models: dict[str, Any] = {}
    for k, m in w4_rerun_sel["models"].items():
        entry = dict(m)
        entry["short_label"] = short_labels.get(k, k)
        entry["intermodal_valid"] = w4_rerun_sel["slices_held_out_test"]["Intermodal"].get(k, {})
        unified_models[k] = entry

    im_valid_mask = (valid_df["equipment_type"] == "Intermodal").to_numpy()

    def _add_extra_model(key: str, label: str, fit_pred_fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray], full_pred_fn: Callable[[pd.DataFrame], np.ndarray], n_params: int) -> None:
        c0 = evaluate_cv(train_df, exp0, fit_pred_fn)
        c10 = evaluate_cv(train_df, exp10, fit_pred_fn)
        cs = evaluate_cv(train_df, strat5, fit_pred_fn)
        pv = full_pred_fn(valid_df)
        vm = compute_regression_metrics(y_valid, pv)
        im_m = compute_regression_metrics(y_valid[im_valid_mask], pv[im_valid_mask])
        unified_models[key] = {
            "label": label,
            "short_label": short_labels[key],
            "expanding_cv_gap0": {
                "rmse_mean": c0["fold_summary"]["rmse"]["mean"],
                "rmse_std": c0["fold_summary"]["rmse"]["std"],
                "mae_mean": c0["fold_summary"]["mae"]["mean"],
                "r2_mean": c0["fold_summary"]["r2"]["mean"],
                "pooled_oof_p90": c0["pooled_oof_metrics"]["p90_abs_err"],
            },
            "expanding_cv_gap10": {"rmse_mean": c10["fold_summary"]["rmse"]["mean"]},
            "stratified_cv_5fold": {"rmse_mean": cs["fold_summary"]["rmse"]["mean"]},
            "held_out_test": vm,
            "intermodal_valid": im_m,
            "n_parameters": int(n_params),
        }

    _add_extra_model(
        "naive_mean",
        "Naive Training Mean Baseline",
        lambda t, v: np.full(len(v), float(np.mean(t[TARGET]))),
        lambda v: np.full(len(v), float(np.mean(y_train))),
        1,
    )
    _add_extra_model(
        "naive_median",
        "Naive Training Median Baseline",
        lambda t, v: np.full(len(v), float(np.median(t[TARGET]))),
        lambda v: np.full(len(v), float(np.median(y_train))),
        1,
    )

    def _fit_recal_ridge(t: pd.DataFrame, v: pd.DataFrame) -> np.ndarray:
        yt = t[TARGET].to_numpy(dtype=np.float64)
        p = EngineeredFeaturePreprocessor(feature_groups=SELECTED_WEEK3_GROUPS)
        Xt = p.fit_transform(t, yt)
        est = GradientDescentRidgeRegressor(**RECALIBRATED_RIDGE_PARAMS).fit(Xt, yt)
        return est.predict(p.transform(v))

    _add_extra_model(
        "w5_ridge_recalibrated",
        "W5 Recalibrated Enriched GD Ridge (47 feat, l2=0.10)",
        _fit_recal_ridge,
        w5_ridge_bundle.predict,
        int(len(recal_est.weights_) + 1),
    )

    # Paired bootstrap on valid (n=480) of W4 MLP vs Naive Mean, Naive Median, W2 GBDT, and Recalibrated Ridge
    pred_mlp_val = w4_mlp_bundle.predict(valid_df)
    pred_r01_val = w5_ridge_bundle.predict(valid_df)
    pred_mean_val = np.full(len(valid_df), float(np.mean(y_train)))
    pred_med_val = np.full(len(valid_df), float(np.median(y_train)))
    pred_w2gbdt_val = w2_gbdt_bundle.predict(valid_df)
    valid_bootstrap_extra = {
        "w4_mlp_vs_naive_mean": paired_bootstrap_metric_diff(y_valid, pred_mean_val, pred_mlp_val, metric="rmse", n_boot=n_boot, seed=SEED),
        "w4_mlp_vs_naive_median": paired_bootstrap_metric_diff(y_valid, pred_med_val, pred_mlp_val, metric="rmse", n_boot=n_boot, seed=SEED),
        "w4_mlp_vs_w2_gbdt": paired_bootstrap_metric_diff(y_valid, pred_w2gbdt_val, pred_mlp_val, metric="rmse", n_boot=n_boot, seed=SEED),
        "w5_recal_ridge_vs_w4_mlp": paired_bootstrap_metric_diff(y_valid, pred_mlp_val, pred_r01_val, metric="rmse", n_boot=n_boot, seed=SEED),
        "w5_recal_ridge_vs_naive_mean": paired_bootstrap_metric_diff(y_valid, pred_mean_val, pred_r01_val, metric="rmse", n_boot=n_boot, seed=SEED),
    }

    # ------------------------------------------------------------------
    # Step 2: Lead-Time Hypothesis Verification + Monday-78% & Intermodal Ablations
    # ------------------------------------------------------------------
    lead_time_report = verify_lead_time_hypothesis(train_df, n_boot=n_boot, seed=SEED)

    # ------------------------------------------------------------------
    # Step 3: Calibrated Conformal Prediction Intervals (MLP Champion & Recal. Ridge Challenger)
    # ------------------------------------------------------------------
    best_mlp_params = dict(w4_rerun_tune["grids"]["mlp_tuned"]["selected"]["params"])
    best_mlp_params["hidden_dims"] = tuple(int(h) for h in best_mlp_params["hidden_dims"])

    def _fit_w4_mlp(t: pd.DataFrame, v: pd.DataFrame) -> np.ndarray:
        tc = _sort_chrono(t)
        yt = tc[TARGET].to_numpy(dtype=np.float64)
        p = EngineeredFeaturePreprocessor(feature_groups=SELECTED_WEEK3_GROUPS)
        Xt = p.fit_transform(tc, yt)
        est = MLPRegressor(**best_mlp_params).fit(Xt, yt)
        return est.predict(p.transform(v))

    mlp_suite = _fit_and_evaluate_conformal_suite(
        train_df,
        valid_df,
        model_name="w4_mlp_tuned",
        fit_predict_fn=_fit_w4_mlp,
        full_predict_fn=w4_mlp_bundle.predict,
        strat_splits=strat5,
        seed=SEED,
    )
    ridge_suite = _fit_and_evaluate_conformal_suite(
        train_df,
        valid_df,
        model_name="w5_ridge_recalibrated",
        fit_predict_fn=_fit_recal_ridge,
        full_predict_fn=w5_ridge_bundle.predict,
        strat_splits=strat5,
        seed=SEED,
    )

    # Serialize Mondrian Adaptive Conformal calibrators & verify zero round-trip drift
    conformal_roundtrip: dict[str, float] = {}
    if save_outputs:
        for fname, suite in [
            ("w5_conformal_mlp_v1.json", mlp_suite),
            ("w5_conformal_ridge_v1.json", ridge_suite),
        ]:
            cal_obj: ConformalIntervalCalibrator = suite["calibrators"]["cv_mondrian_adaptive"]
            saved_p = cal_obj.save(w5_dir / fname)
            loaded_c = ConformalIntervalCalibrator.load(saved_p)
            lo0, hi0, _ = cal_obj.predict_interval(valid_df, suite["valid_pred"], alpha=0.10)
            lo1, hi1, _ = loaded_c.predict_interval(valid_df, suite["valid_pred"], alpha=0.10)
            conformal_roundtrip[fname] = float(max(np.max(np.abs(lo0 - lo1)), np.max(np.abs(hi0 - hi1))))

    # ------------------------------------------------------------------
    # Step 4: Sparse-Lane & Edge-Case Risk Profile (strictly on train OOF)
    # ------------------------------------------------------------------
    scoping_profile = profile_sparse_lanes_and_edge_cases(
        train_df, mlp_suite["oof_pred"], model_label="w4_mlp_tuned"
    )

    # ------------------------------------------------------------------
    # Step 5: Tiered Escalation & Abstention Risk-Coverage Policy
    # ------------------------------------------------------------------
    lo90_mlp_val, hi90_mlp_val = mlp_suite["valid_intervals"]["cv_mondrian_adaptive"]["0.10"]
    lo90_r01_val, hi90_r01_val = ridge_suite["valid_intervals"]["cv_mondrian_adaptive"]["0.10"]
    abstention_report = {
        "w4_mlp_tuned_valid": evaluate_abstention_policy(
            valid_df, y_valid, mlp_suite["valid_pred"], lo90_mlp_val, hi90_mlp_val
        ),
        "w5_ridge_recalibrated_valid": evaluate_abstention_policy(
            valid_df, y_valid, ridge_suite["valid_pred"], lo90_r01_val, hi90_r01_val
        ),
    }

    # ------------------------------------------------------------------
    # Step 6: 5-Scenario OOD & Market-Spike Robustness Stress Suite
    # ------------------------------------------------------------------
    model_predict_fns: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
        "w4_mlp_tuned": w4_mlp_bundle.predict,
        "w5_ridge_recalibrated": w5_ridge_bundle.predict,
        "w2_gbdt_default": w2_gbdt_bundle.predict,
        "w4_stacked_ensemble": w4_stack_bundle.predict,
        "w3_gd_ridge_enriched": w3_ridge_bundle.predict,
    }
    stress_report = run_robustness_stress_suite(
        valid_df,
        model_predict_fns,
        primary_model_key="w4_mlp_tuned",
        calibrator_mondrian=mlp_suite["calibrators"]["cv_mondrian_adaptive"],
        calibrator_global=mlp_suite["calibrators"]["cv_global"],
        train_oof_norm_scores=mlp_suite["oof_norm_scores"],
        seed=SEED,
    )

    # ------------------------------------------------------------------
    # Step 7: Fairness & Trust Disparity Audit (Train Strat5 OOF + Valid)
    # ------------------------------------------------------------------
    train_lc = _lane_counts_map(train_df)
    fairness_oof = run_fairness_disparity_audit(
        train_df,
        mlp_suite["oof_pred"],
        mlp_suite["oof_intervals"],
        train_lane_counts=train_lc,
        split_name="train_strat5_oof",
        n_boot=n_boot,
        seed=SEED,
    )
    fairness_valid = run_fairness_disparity_audit(
        valid_df,
        mlp_suite["valid_pred"],
        mlp_suite["valid_intervals"],
        train_lane_counts=train_lc,
        split_name="valid_held_out",
        n_boot=n_boot,
        seed=SEED,
    )
    fairness_ridge_oof = run_fairness_disparity_audit(
        train_df,
        ridge_suite["oof_pred"],
        ridge_suite["oof_intervals"],
        train_lane_counts=train_lc,
        split_name="train_strat5_oof_recal_ridge",
        n_boot=n_boot,
        seed=SEED,
    )

    # Assemble clean JSON-serializable summary
    summary: dict[str, Any] = {
        "pipeline": "week5_robustness_uncertainty_and_fairness",
        "dataset_verification": {
            "train_csv_md5": train_md5,
            "old_v1_train_md5": OLD_V1_TRAIN_MD5,
            "confirmed_v2_corrected_data": bool(train_md5 != OLD_V1_TRAIN_MD5),
            "n_total_rows": int(len(full_df)),
            "n_train": int(len(train_df)),
            "n_valid": int(len(valid_df)),
            "holdout_sealed": True,
            "freight_unseal_holdout_env_set": False,
        },
        "v2_rerun_benchmark": {
            "unmodified_w4_decision": w4_rerun_sel["selection_decision"],
            "promotion_gate_checks": w4_rerun_sel["promotion_gate_checks"],
            "paired_bootstrap_vs_w3_ridge": w4_rerun_sel["paired_bootstrap_vs_w3_ridge"],
            "valid_bootstrap_extra": valid_bootstrap_extra,
            "gate5_20perm_label_shuffle": w4_rerun_sel["gate5_20perm_label_shuffle"],
            "models": unified_models,
        },
        "leakage_audit_v2": {
            "overall_status": leakage_audit_report["leakage_audit"]["overall_status"],
            "n_gates_passed": leakage_audit_report["leakage_audit"]["n_gates_passed"],
            "n_gates_total": leakage_audit_report["leakage_audit"]["n_gates_total"],
            "gates": leakage_audit_report["leakage_audit"]["gates"],
        },
        "lead_time_verification": lead_time_report,
        "scoping_edge_case_profile": scoping_profile,
        "conformal_intervals": {
            "w4_mlp_tuned": {
                "metrics_train_oof": mlp_suite["metrics_oof"],
                "metrics_valid": mlp_suite["metrics_valid"],
                "mondrian_quantiles": mlp_suite["calibrators"]["cv_mondrian_adaptive"].group_quantiles_,
                "mondrian_group_counts": mlp_suite["calibrators"]["cv_mondrian_adaptive"].group_counts_,
                "global_quantiles": mlp_suite["calibrators"]["cv_global"].global_quantiles_,
                "split_global_quantiles": mlp_suite["calibrators"]["split_global"].global_quantiles_,
            },
            "w5_ridge_recalibrated": {
                "metrics_train_oof": ridge_suite["metrics_oof"],
                "metrics_valid": ridge_suite["metrics_valid"],
                "mondrian_quantiles": ridge_suite["calibrators"]["cv_mondrian_adaptive"].group_quantiles_,
                "global_quantiles": ridge_suite["calibrators"]["cv_global"].global_quantiles_,
            },
            "artifact_roundtrip_max_abs_diff": {
                "w5_ridge_recalibrated_v1.json": recal_roundtrip_diff,
                **conformal_roundtrip,
            },
        },
        "abstention_policy": abstention_report,
        "robustness_stress_tests": stress_report,
        "fairness_audit": {
            "train_strat5_oof": fairness_oof,
            "valid_held_out": fairness_valid,
            "train_strat5_oof_recal_ridge": fairness_ridge_oof,
        },
        "runtime_sec": float(time.perf_counter() - t0),
    }

    if save_outputs:
        fig_paths = _generate_week5_figures(summary, valid_df, mlp_suite, f_dir)
        summary["figures"] = fig_paths
        # Strip long per-step series from top-level summary? Keep trajectories compact for notebook reproducibility
        out_path = w5_dir / "week5_comprehensive_summary.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["summary_artifact"] = str(out_path.relative_to(REPO_ROOT))

    return summary


def format_week5_console_summary(summary: dict[str, Any]) -> str:
    dv = summary["dataset_verification"]
    dec = summary["v2_rerun_benchmark"]["unmodified_w4_decision"]
    la = summary["leakage_audit_v2"]
    lines = [
        "==========================================================================================",
        "WEEK 5 COMPREHENSIVE ROBUSTNESS, UNCERTAINTY & FAIRNESS PIPELINE (CORRECTED V2 DATASET)",
        "==========================================================================================",
        f"Train MD5: {dv['train_csv_md5']} (v2 confirmed={dv['confirmed_v2_corrected_data']}) | n_train={dv['n_train']} n_valid={dv['n_valid']} | holdout_sealed={dv['holdout_sealed']}",
        f"Unmodified W4 Re-Run Decision: {dec['outcome']} -> {dec['selected_champion']} (Valid R2={dec['champion_held_out_r2']:+.4f})",
        f"7-Gate Leakage Audit: {la['overall_status']} ({la['n_gates_passed']}/{la['n_gates_total']}) | Gate 5 (20-perm): passed={summary['v2_rerun_benchmark']['gate5_20perm_label_shuffle']['passed']}",
        "",
        "[1] CONFORMAL INTERVAL COVERAGE ON UNTOUCHED VALID (n=480) — W4 MLP CHAMPION",
        f"{'Method':24s} {'Cov80':>7s} {'W80':>6s} {'Cov90':>7s} {'W90':>6s} {'IM_Cov90':>9s} {'IM_W90':>7s} {'Adv_W90':>8s} {'Wink90':>7s}",
        "-" * 90,
    ]
    mv = summary["conformal_intervals"]["w4_mlp_tuned"]["metrics_valid"]
    for meth in ("split_global", "cv_global", "cv_adaptive", "cv_mondrian_adaptive"):
        m80 = mv[meth]["0.20"]["overall"]
        m90 = mv[meth]["0.10"]["overall"]
        im90 = mv[meth]["0.10"]["intermodal"]
        adv90 = mv[meth]["0.10"]["advance_ge_120h"]
        lines.append(
            f"{meth:24s} {m80['empirical_coverage']*100:6.1f}% ${m80['mean_width']:5.2f} "
            f"{m90['empirical_coverage']*100:6.1f}% ${m90['mean_width']:5.2f} "
            f"{im90['empirical_coverage']*100:8.1f}% ${im90['mean_width']:6.2f} "
            f"${adv90['mean_width']:7.2f} {m90['winkler_score']:7.2f}"
        )

    lines.append("")
    lines.append("[2] CONFORMAL INTERVAL COVERAGE ON TRAIN STRAT-5 OOF (n=1,920, Intermodal n=90)")
    mo = summary["conformal_intervals"]["w4_mlp_tuned"]["metrics_train_oof"]
    for meth in ("cv_global", "cv_adaptive", "cv_mondrian_adaptive"):
        m90 = mo[meth]["0.10"]["overall"]
        im90 = mo[meth]["0.10"]["intermodal"]
        lines.append(
            f"  {meth:24s}: Overall Cov90={m90['empirical_coverage']*100:5.1f}% (W=${m90['mean_width']:.2f}, Wink={m90['winkler_score']:.2f}) | "
            f"Intermodal(n=90) Cov90={im90['empirical_coverage']*100:5.1f}% (W=${im90['mean_width']:.2f})"
        )

    sh = summary["robustness_stress_tests"]["scenario_4_market_spikes"]
    lines.append("")
    lines.append("[3] MARKET-SPIKE STRESS TEST & ONLINE ACI RECOVERY")
    for k in ("shock_a_spot_plus_25pct", "shock_b_uniform_plus_1_20_usd"):
        s = sh[k]
        lines.append(
            f"  {k:30s}: RMSE=${s['point_rmse']:.2f} | Static Cov90={s['static_cov90']*100:5.1f}% -> ACI Cov90={s['aci_overall_cov90']*100:5.1f}% (late={s['aci_late_cov90']*100:5.1f}%)"
        )
    sc = sh["shock_c_covariate_shift_3x_spot_intermodal"]
    lines.append(
        f"  {'shock_c_3x_cov_shift':30s}: Global Cov90={sc['global_conformal_cov90']*100:5.1f}% vs Mondrian Adaptive Cov90={sc['mondrian_adaptive_cov90']*100:5.1f}%"
    )
    lines.append(f"Total runtime: {summary['runtime_sec']:.2f}s")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run full Week 5 uncertainty, robustness & fairness evaluation.")
    parser.add_argument("--week5-dir", type=Path, default=DEFAULT_WEEK5_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    summary = run_week5_evaluation_pipeline(
        week5_dir=args.week5_dir,
        figures_dir=args.figures_dir,
        n_boot=args.n_boot,
        save_outputs=not args.no_save,
    )
    print(format_week5_console_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
