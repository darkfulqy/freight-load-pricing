"""Week 4 head-to-head model selection, statistical power audit, and publication figures.

Evaluates all 10 candidate models across Weeks 1-4 on:
  1. Primary 5-Window Expanding-Window CV (``gap = 0``, numeric ``load_id``, ``n_oof = 1,249``)
  2. Expanding-Window CV sensitivity (``gap = 10``)
  3. 5-Fold Stratified CV (``SEED = 42``, ``n_oof = 1,921``)
  4. Untouched Held-Out Model-Selection Test Set (``valid``, ``n = 479``) — evaluated ONCE
     without any hyperparameter or threshold fitting on ``valid``.

The final Week 6 capstone holdout (``freight_load_pricing_holdout.csv``) remains
strictly sealed and untouched.

Run via:
    .venv/bin/python -m src.evaluate_week4
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.advanced_models import (
    LinearResidualGBDTRegressor,
    MLPRegressor,
    StackedEnsembleRegressor,
)
from src.baseline import fit_baseline, predict_baseline
from src.cv import (
    MISPRICING_THRESHOLD_USD_PER_MILE,
    compute_regression_metrics,
    evaluate_cv,
    extract_numeric_load_id,
    make_expanding_window_splits,
    make_stratified_folds,
    paired_bootstrap_metric_diff,
)
from src.data import ID_COL, QUOTE_TIME_FEATURES, REPO_ROOT, SEED, TARGET, load_train, split_train_validation
from src.feature_engineering import SELECTED_WEEK3_GROUPS, EngineeredFeaturePreprocessor
from src.features import QuoteFeaturePreprocessor
from src.models import (
    DEFAULT_GBDT_PARAMS,
    DEFAULT_RIDGE_PARAMS,
    GradientBoostedTreesRegressor,
    GradientDescentRidgeRegressor,
    HuberGradientDescentRegressor,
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
from src.train_week3 import (
    PRODUCTION_MIN_R2_THRESHOLD,
    WEEK3_GBDT_PARAMS,
    WEEK3_HUBER_PARAMS,
    WEEK3_RIDGE_PARAMS,
)

DEFAULT_MODELS_DIR = REPO_ROOT / "artifacts" / "models"
DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "figures"

# Pre-registered Week 4 complexity-adjusted promotion gates (from reports/10_advanced_architecture_scoping.md)
SINGLE_TREE_PROMOTION_GATE_USD = 0.015
HIGH_COMPLEXITY_PROMOTION_GATE_USD = 0.030
PROMOTION_MIN_BOOT_PROB = 0.90
MAX_P90_REGRESSION_USD = 0.020


def _sort_chrono(df: pd.DataFrame) -> pd.DataFrame:
    order = np.argsort(extract_numeric_load_id(df[ID_COL]), kind="mergesort")
    return df.iloc[order].reset_index(drop=True)


def _count_tree_nodes(node: dict[str, Any]) -> int:
    if node.get("leaf", True):
        return 1
    return 1 + _count_tree_nodes(node["left"]) + _count_tree_nodes(node["right"])


def _count_model_parameters(model_obj: Any) -> int:
    """Return interpretable parameter/node count for complexity-vs-accuracy Pareto."""
    if isinstance(model_obj, dict) and "rate_card_offsets" in model_obj:
        return int(3 + sum(len(v) for v in model_obj["rate_card_offsets"].values()))
    est = model_obj.estimator if isinstance(model_obj, TrainedModelBundle) else model_obj
    if isinstance(est, (GradientDescentRidgeRegressor, HuberGradientDescentRegressor)):
        return int(len(est.weights_) + 1)
    if isinstance(est, GradientBoostedTreesRegressor):
        return int(sum(_count_tree_nodes(t) for t in est.trees_))
    if isinstance(est, MLPRegressor):
        return int(est.n_params_)
    if isinstance(est, LinearResidualGBDTRegressor):
        r_cnt = len(est.ridge_.weights_) + 1 if est.ridge_ is not None else 0
        g_cnt = sum(_count_tree_nodes(t) for t in est.gbdt_.trees_) if est.gbdt_ is not None else 0
        return int(r_cnt + g_cnt)
    if isinstance(est, StackedEnsembleRegressor):
        return int(len(est.meta_weights_) + 1 + sum(_count_model_parameters(b) for b in est.base_estimators_))
    return 0


def _measure_inference_latency_ms_per_1k(predict_fn: Any, df: pd.DataFrame, repeats: int = 15) -> float:
    """Measure median wall-clock inference latency normalized to ms per 1,000 rows."""
    _ = predict_fn(df)  # warmup
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = predict_fn(df)
        times.append(time.perf_counter() - t0)
    med_sec = float(np.median(times))
    return float(med_sec * 1000.0 * (1000.0 / max(1, len(df))))


def _paired_bootstrap_with_power(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    *,
    metric: str = "rmse",
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict[str, float]:
    """Compute paired bootstrap 95% CI, P(cand < base), SE, and 80%-power MDE."""
    res = paired_bootstrap_metric_diff(
        y_true, pred_base, pred_cand, metric=metric, n_boot=n_boot, seed=seed
    )
    ci_width = float(res["ci_high_95"] - res["ci_low_95"])
    se_est = ci_width / (2.0 * 1.959964)
    # Two-sided alpha=0.05, power=0.80 => (z_0.975 + z_0.80) = 1.96 + 0.8416 = 2.8016
    mde_80 = float(2.8016 * se_est)
    return {
        **res,
        "ci_width_95": ci_width,
        "boot_se": float(se_est),
        "mde_80_power": mde_80,
    }


def _flatten_fold_summary(fs: dict[str, dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, stats in fs.items():
        out[f"{k}_mean"] = float(stats["mean"])
        out[f"{k}_std"] = float(stats["std"])
    return out


def _eval_splits_with_oof(
    train_df: pd.DataFrame,
    splits: list[Any],
    fit_predict_fn: Any,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass CV evaluation returning summary dict plus aligned OOF arrays."""
    idxs, ys, preds = _collect_oof_predictions(train_df, splits, fit_predict_fn)
    # Recompute fold metrics without refitting
    fold_metrics: list[dict[str, float]] = []
    offset = 0
    for sp in splits:
        n_v = len(sp.valid_idx)
        fold_metrics.append(
            compute_regression_metrics(
                ys[offset : offset + n_v],
                preds[offset : offset + n_v],
                threshold=MISPRICING_THRESHOLD_USD_PER_MILE,
            )
        )
        offset += n_v
    metric_keys = ("mae", "rmse", "r2", "medae", "p90_abs_err", "bias", "mispriced_pct")
    flat_summary: dict[str, float] = {}
    for k in metric_keys:
        vals = np.array([fm[k] for fm in fold_metrics], dtype=np.float64)
        flat_summary[f"{k}_mean"] = float(np.mean(vals))
        flat_summary[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    pooled = compute_regression_metrics(ys, preds, threshold=MISPRICING_THRESHOLD_USD_PER_MILE)
    return {"flat_summary": flat_summary, "pooled": pooled}, idxs, ys, preds


def _collect_oof_predictions(
    train_df: pd.DataFrame,
    splits: list[Any],
    fit_predict_fn: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (oof_indices, y_oof, pred_oof) aligned to train_df integer positions."""
    idxs, ys, preds = [], [], []
    for sp in splits:
        tr = train_df.iloc[sp.train_idx]
        va = train_df.iloc[sp.valid_idx]
        p = np.asarray(fit_predict_fn(tr, va), dtype=np.float64)
        idxs.append(sp.valid_idx)
        ys.append(va[TARGET].to_numpy(dtype=np.float64))
        preds.append(p)
    return np.concatenate(idxs), np.concatenate(ys), np.concatenate(preds)


def _compute_slice_masks(df: pd.DataFrame, train_lane_counts: pd.Series) -> dict[str, np.ndarray]:
    lanes = df["origin_market"].fillna("MISSING").astype(str) + " -> " + df["destination_market"].fillna("MISSING").astype(str)
    lane_freq = lanes.map(train_lane_counts).fillna(0).to_numpy(dtype=int)
    miss_cnt = df[QUOTE_TIME_FEATURES].isna().sum(axis=1).to_numpy(dtype=int)
    hrs = df["hours_to_pickup"].to_numpy(dtype=np.float64)
    return {
        "Intermodal": (df["equipment_type"] == "Intermodal").to_numpy(dtype=bool),
        "Spot <48h": (~np.isnan(hrs)) & (hrs < 48.0),
        "Urgent <2h": (~np.isnan(hrs)) & (hrs < 2.0),
        "Sparse lanes (<10 train)": lane_freq < 10,
        "Missing >=2 quote cols": miss_cnt >= 2,
    }


def _run_20perm_label_shuffle_gate(
    train_df: pd.DataFrame,
    splits: list[Any],
    fit_predict_fn: Any,
    *,
    n_perms: int = 20,
    seed: int = SEED,
) -> dict[str, Any]:
    """Gate 5 upgrade (Week 3 reviewer request): 20-permutation label-shuffle negative control."""
    rng = np.random.default_rng(seed + 404)
    r2_vals: list[float] = []
    rmse_vals: list[float] = []
    y_orig = train_df[TARGET].to_numpy(dtype=np.float64)

    for _ in range(n_perms):
        shuffled_df = train_df.copy()
        shuffled_df[TARGET] = rng.permutation(y_orig)
        ev = evaluate_cv(shuffled_df, splits, fit_predict_fn)
        r2_vals.append(float(ev["pooled_oof_metrics"]["r2"]))
        rmse_vals.append(float(ev["pooled_oof_metrics"]["rmse"]))

    mean_r2 = float(np.mean(r2_vals))
    std_r2 = float(np.std(r2_vals, ddof=1))
    max_r2 = float(np.max(r2_vals))
    se_r2 = std_r2 / float(np.sqrt(n_perms))
    return {
        "n_permutations": int(n_perms),
        "mean_oof_r2": mean_r2,
        "std_oof_r2": std_r2,
        "ci95_mean_r2": [mean_r2 - 1.96 * se_r2, mean_r2 + 1.96 * se_r2],
        "max_oof_r2": max_r2,
        "mean_oof_rmse": float(np.mean(rmse_vals)),
        "passed": bool(mean_r2 <= 0.0 and max_r2 < 0.01),
    }


def _generate_week4_figures(
    tuning_summary: dict[str, Any],
    selection_summary: dict[str, Any],
    figures_dir: Path,
) -> dict[str, str]:
    """Generate 4 CVD-safe publication figures under ``reports/figures/``."""
    apply_style()
    figures_dir = figures_dir.resolve()
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Figure 1: GBDT Collapse Remediation & Hyperparameter Search Curves
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=160)

    # Panel A: Feature split diversity W3 GBDT vs W4 Tuned GBDT vs W4 Hybrid Stage-2
    ax = axes[0]
    ca = tuning_summary["diagnostics"]["gbdt_collapse_audit"]
    labels = ["W3 Reg.\nGBDT", "W4 Tuned\nStoch. GBDT", "W4 Hybrid\nStage-2 GBDT"]
    keys = ["w3_gbdt_regularized", "w4_gbdt_tuned", "w4_ridge_gbdt_hybrid_stage2"]
    distinct_vals = [ca[k]["distinct_split_features"] for k in keys]
    top1_pcts = [ca[k]["top1_split_share"] * 100.0 for k in keys]

    x = np.arange(len(labels))
    w = 0.36
    bars1 = ax.bar(x - w / 2, distinct_vals, width=w, color=BLUE, label="Distinct split features (#)")
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + w / 2, top1_pcts, width=w, color=ORANGE, alpha=0.88, label="Top-1 feature share (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Distinct split features (count)", color=BLUE)
    ax2.set_ylabel("Top-1 feature split share (%)", color=ORANGE)
    ax2.set_ylim(0, 118)
    ax.set_ylim(0, max(distinct_vals) * 1.32 + 2)
    ax.set_title("A. Breaking W3 GBDT feature_idx=4 Collapse", loc="left", fontweight="bold")
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.6)
    ax2.grid(False)
    for b in bars1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=BLUE)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=ORANGE)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor=SURFACE, fontsize=8.5)

    # Panel B: Systematic HP search distribution across all 48 tuned configs (Expanding CV RMSE)
    ax = axes[1]
    families = [
        ("Tuned GBDT\n(18 cfgs)", [r["exp_cv_rmse"] for r in tuning_summary["grids"]["gbdt_tuned"]["leaderboard"]], BLUE),
        ("Tabular MLP\n(16 cfgs)", [r["exp_cv_rmse"] for r in tuning_summary["grids"]["mlp_tuned"]["leaderboard"]], ORANGE),
        ("Ridge+GBDT\n(8 cfgs)", [r["exp_cv_rmse"] for r in tuning_summary["grids"]["ridge_gbdt_hybrid"]["leaderboard"]], "#2b8a6e"),
        ("OOF Stacker\n(7 cfgs)", [r["exp_cv_rmse"] for r in tuning_summary["grids"]["stacked_ensemble"]["leaderboard"]], "#6e55b5"),
    ]
    w3_ridge_rmse = tuning_summary["references"]["w3_gd_ridge_enriched"]["exp_cv_rmse"]
    w3_gbdt_rmse = tuning_summary["references"]["w3_gbdt_regularized"]["exp_cv_rmse"]
    rng_jit = np.random.default_rng(SEED)
    for idx, (fname, vals, col) in enumerate(families):
        jit = rng_jit.uniform(-0.16, 0.16, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jit, vals, color=col, alpha=0.65, s=36, zorder=3)
        best_v = min(vals)
        ax.scatter([idx], [best_v], color=INK, marker="D", s=52, zorder=5)
        ax.annotate(f"{best_v:.4f}", (idx, best_v), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color=INK)
    ax.axhline(w3_ridge_rmse, color=BLUE, linestyle="--", linewidth=1.3, label=f"W3 GD Ridge ({w3_ridge_rmse:.4f})")
    ax.axhline(w3_gbdt_rmse, color=MUTED, linestyle=":", linewidth=1.3, label=f"W3 Reg. GBDT ({w3_gbdt_rmse:.4f})")
    ax.set_xticks(range(len(families)))
    ax.set_xticklabels([f[0] for f in families])
    ax.set_ylim(2.448, max(max(f[1]) for f in families) + 0.004)
    ax.set_ylabel("Expanding-Window CV RMSE (USD/mile)")
    ax.set_title("B. 49-Config Systematic HP Search (Train-Only CV)", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor=SURFACE, fontsize=8.5)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.6)

    fig.tight_layout()
    p1 = figures_dir / "w4_01_gbdt_collapse_and_hp_search.png"
    fig.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths["w4_01"] = str(p1.relative_to(REPO_ROOT))

    # ------------------------------------------------------------------
    # Figure 2: MLP AdamW Dynamics & Stacked Ensemble Diversity/Weights
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=160)

    # Panel A: MLP train vs chronological inner-val RMSE curve
    ax = axes[0]
    mlp_curve = tuning_summary["diagnostics"]["mlp_full_train_curve"]
    epochs = np.arange(1, len(mlp_curve["train_loss_history"]) + 1)
    # Convert 0.5*MSE loss -> RMSE if MSE, else plot loss directly
    mlp_loss_type = tuning_summary["grids"]["mlp_tuned"]["selected"]["params"]["loss"]
    if mlp_loss_type == "mse":
        tr_y = np.sqrt(2.0 * np.asarray(mlp_curve["train_loss_history"]))
        va_y = np.sqrt(2.0 * np.asarray(mlp_curve["val_loss_history"]))
        ylab = "RMSE (USD/mile)"
    else:
        tr_y = np.asarray(mlp_curve["train_loss_history"])
        va_y = np.asarray(mlp_curve["val_loss_history"])
        ylab = "Huber Loss (USD/mile)"
    ax.plot(epochs, tr_y, color=BLUE, linewidth=2.0, label="Inner Train (first 85%)")
    if len(va_y) == len(epochs):
        ax.plot(epochs, va_y, color=ORANGE, linewidth=2.0, label="Inner Chronological Val (tail 15%)")
    be = mlp_curve["best_epoch"]
    if 1 <= be <= len(epochs):
        ax.axvline(be, color=INK, linestyle="--", linewidth=1.2, label=f"Best Early-Stop Epoch ({be})")
    ax.set_xlabel("AdamW Epoch")
    ax.set_ylabel(ylab)
    ax.set_title(f"A. W4 Tuned MLP Convergence ({mlp_curve['n_params']} params)", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor=SURFACE, fontsize=8.5)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.6)

    # Panel B: Stacked Ensemble base prediction correlation heatmap + learned meta-weights
    ax = axes[1]
    st = tuning_summary["diagnostics"]["stacked_ensemble_full_train"]
    short_names = ["W3 Ridge", "W3 Huber", "W4 GBDT", "W4 MLP"]
    corr_mat = np.asarray(st["oof_pred_corr"], dtype=np.float64)
    im = ax.imshow(corr_mat, cmap="Blues", vmin=-0.2, vmax=1.0, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(short_names)))
    ax.set_yticks(range(len(short_names)))
    ax.set_xticklabels(short_names, rotation=20, ha="right")
    ax.set_yticklabels([f"{s}\n(w={st['meta_weights'][bn]:.2f})" for s, bn in zip(short_names, st["base_names"])])
    for i in range(len(short_names)):
        for j in range(len(short_names)):
            val = corr_mat[i, j]
            txt_col = "white" if val > 0.65 else INK
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontweight="bold", fontsize=9.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("OOF Prediction Correlation (r)", fontsize=9)
    ax.set_title(f"B. Stacker Base Diversity & {st['meta_mode']} Weights", loc="left", fontweight="bold")

    fig.tight_layout()
    p2 = figures_dir / "w4_02_mlp_dynamics_and_stacking.png"
    fig.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths["w4_02"] = str(p2.relative_to(REPO_ROOT))

    # ------------------------------------------------------------------
    # Figure 3: Head-to-Head 10-Model Selection Benchmark & Bootstrap CIs
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=160)
    models_table = selection_summary["models"]
    order_keys = [
        "w1_heuristic_baseline",
        "w2_gbdt_default",
        "w3_huber_gd_enriched",
        "w2_gd_ridge",
        "w3_gbdt_regularized",
        "w3_gd_ridge_enriched",
        "w4_gbdt_tuned",
        "w4_mlp_tuned",
        "w4_ridge_gbdt_hybrid",
        "w4_stacked_ensemble",
    ]
    display_map = {
        "w1_heuristic_baseline": "W1 Heuristic",
        "w2_gd_ridge": "W2 GD Ridge",
        "w2_gbdt_default": "W2 GBDT Default",
        "w3_gd_ridge_enriched": "W3 GD Ridge ★",
        "w3_huber_gd_enriched": "W3 Huber GD",
        "w3_gbdt_regularized": "W3 Reg. GBDT",
        "w4_gbdt_tuned": "W4 Tuned GBDT",
        "w4_mlp_tuned": "W4 Tabular MLP",
        "w4_ridge_gbdt_hybrid": "W4 Ridge+GBDT",
        "w4_stacked_ensemble": "W4 OOF Stacker",
    }

    # Panel A: Expanding-Window CV RMSE vs Untouched Held-Out Test RMSE
    ax = axes[0]
    y_pos = np.arange(len(order_keys))
    exp_vals = [models_table[k]["expanding_cv_gap0"]["rmse_mean"] for k in order_keys]
    val_vals = [models_table[k]["held_out_test"]["rmse"] for k in order_keys]
    h = 0.36
    ax.barh(y_pos - h / 2, exp_vals, height=h, color=BLUE, label="Expanding CV RMSE (n_oof=1,249)")
    ax.barh(y_pos + h / 2, val_vals, height=h, color=ORANGE, alpha=0.88, label="Held-Out Test RMSE (valid, n=479)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([display_map[k] for k in order_keys], fontsize=9)
    ax.invert_yaxis()
    min_x = min(min(exp_vals), min(val_vals)) - 0.03
    max_x = max(max(exp_vals), max(val_vals)) + 0.05
    ax.set_xlim(min_x, max_x)
    ax.set_xlabel("RMSE (USD/mile — lower is better)")
    ax.set_title("A. 10-Model Head-to-Head RMSE (CV vs. Held-Out Test)", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor=SURFACE, fontsize=8.2)
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.6)

    # Panel B: Paired Bootstrap 95% CI vs W3 GD Ridge Champion (Expanding OOF & Held-Out Test)
    ax = axes[1]
    w4_keys = ["w4_gbdt_tuned", "w4_mlp_tuned", "w4_ridge_gbdt_hybrid", "w4_stacked_ensemble", "w3_gbdt_regularized"]
    w4_labels = [display_map[k] for k in w4_keys]
    y2 = np.arange(len(w4_keys))
    boot_vs_ridge = selection_summary["paired_bootstrap_vs_w3_ridge"]
    for i, k in enumerate(w4_keys):
        b_oof = boot_vs_ridge["expanding_oof"][k]
        b_val = boot_vs_ridge["held_out_test"][k]
        ax.errorbar(
            b_oof["observed_diff"], i - 0.14,
            xerr=[[b_oof["observed_diff"] - b_oof["ci_low_95"]], [b_oof["ci_high_95"] - b_oof["observed_diff"]]],
            fmt="o", color=BLUE, capsize=4, markersize=6, label="Expanding OOF (n=1,249)" if i == 0 else None,
        )
        ax.errorbar(
            b_val["observed_diff"], i + 0.14,
            xerr=[[b_val["observed_diff"] - b_val["ci_low_95"]], [b_val["ci_high_95"] - b_val["observed_diff"]]],
            fmt="s", color=ORANGE, capsize=4, markersize=6, label="Held-Out Test (n=479)" if i == 0 else None,
        )
    ax.axvline(0.0, color=INK, linestyle="-", linewidth=1.1)
    ax.axvline(-SINGLE_TREE_PROMOTION_GATE_USD, color="#2b8a6e", linestyle="--", linewidth=1.1, label=f"Single-Tree Gate (-{SINGLE_TREE_PROMOTION_GATE_USD:.3f})")
    ax.axvline(-HIGH_COMPLEXITY_PROMOTION_GATE_USD, color="#b23a48", linestyle=":", linewidth=1.3, label=f"NN/Ensemble Gate (-{HIGH_COMPLEXITY_PROMOTION_GATE_USD:.3f})")
    ax.set_yticks(y2)
    ax.set_yticklabels(w4_labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE Delta vs. W3 GD Ridge (USD/mile; negative = better)")
    ax.set_title("B. Paired Bootstrap 95% CIs vs. Pre-Registered Gates", loc="left", fontweight="bold")
    ax.legend(loc="center left", bbox_to_anchor=(0.03, 0.50), frameon=True, facecolor=SURFACE, fontsize=8.0)
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.6)

    fig.tight_layout()
    p3 = figures_dir / "w4_03_head_to_head_selection.png"
    fig.savefig(p3, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths["w4_03"] = str(p3.relative_to(REPO_ROOT))

    # ------------------------------------------------------------------
    # Figure 4: Operational Slice Performance & Complexity-Accuracy Pareto
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=160)

    # Panel A: Slice RMSE on Held-Out Test (n=479) across key candidates
    ax = axes[0]
    slice_names = ["Intermodal", "Spot <48h", "Sparse lanes (<10 train)", "Missing >=2 quote cols"]
    short_slices = ["Intermodal\n(n=28)", "Spot <48h\n(n=130)", "Sparse Lanes\n(<10 train)", "Missing >=2\nQuote Cols"]
    comp_models = [
        ("w3_gd_ridge_enriched", "W3 GD Ridge", BLUE),
        ("w4_gbdt_tuned", "W4 Tuned GBDT", "#2b8a6e"),
        ("w4_mlp_tuned", "W4 Tabular MLP", ORANGE),
        ("w4_stacked_ensemble", "W4 OOF Stacker", "#6e55b5"),
    ]
    xs = np.arange(len(slice_names))
    bw = 0.19
    for m_idx, (mkey, mlabel, mcol) in enumerate(comp_models):
        vals = [selection_summary["slices_held_out_test"][s][mkey]["rmse"] for s in slice_names]
        ax.bar(xs + (m_idx - 1.5) * bw, vals, width=bw, color=mcol, label=mlabel)
    ax.set_xticks(xs)
    ax.set_xticklabels(short_slices, fontsize=8.8)
    ax.set_ylabel("Held-Out Test Slice RMSE (USD/mile)")
    ax.set_ylim(2.0, max(3.25, ax.get_ylim()[1] * 1.06))
    ax.set_title("A. Priority Operational Slices (Held-Out Test, n=479)", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor=SURFACE, fontsize=8.2)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.6)

    # Panel B: Accuracy vs. Complexity Pareto (log10 parameter/node count vs Expanding CV RMSE)
    ax = axes[1]
    pareto_keys = [
        "w2_gd_ridge",
        "w3_gd_ridge_enriched",
        "w3_huber_gd_enriched",
        "w3_gbdt_regularized",
        "w2_gbdt_default",
        "w4_gbdt_tuned",
        "w4_mlp_tuned",
        "w4_ridge_gbdt_hybrid",
        "w4_stacked_ensemble",
    ]
    label_offsets = {
        "w2_gd_ridge": (-6, 46),
        "w3_gd_ridge_enriched": (-12, -26),
        "w3_huber_gd_enriched": (14, 8),
        "w3_gbdt_regularized": (72, 46),
        "w2_gbdt_default": (-115, -14),
        "w4_gbdt_tuned": (18, 28),
        "w4_mlp_tuned": (-48, -26),
        "w4_ridge_gbdt_hybrid": (-4, -26),
        "w4_stacked_ensemble": (-82, 54),
    }
    for k in pareto_keys:
        md = models_table[k]
        p_cnt = max(1, md["n_parameters"])
        rmse_v = md["expanding_cv_gap0"]["rmse_mean"]
        lat_v = md["latency_ms_per_1k"]
        is_win = k == selection_summary["selection_decision"]["selected_champion"]
        col = BLUE if is_win else (ORANGE if k.startswith("w4_") else CONTEXT_GRAY)
        marker = "*" if is_win else ("D" if k.startswith("w4_") else "o")
        size = 220 if is_win else 75
        ax.scatter(p_cnt, rmse_v, color=col, marker=marker, s=size, edgecolor=INK, linewidth=0.8, zorder=5 if is_win else 3)
        dx, dy = label_offsets[k]
        ax.annotate(
            f"{display_map[k].replace(' ★','')}\n({p_cnt}p, {lat_v:.1f}ms)",
            (p_cnt, rmse_v),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if is_win else "normal",
            color=BLUE if is_win else INK_SECONDARY,
            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.7, "shrinkA": 2, "shrinkB": 4},
        )
    ax.set_xscale("log")
    ax.set_xlim(28, 2600)
    ax.set_ylim(2.438, 2.575)
    ax.set_xlabel("Model Complexity: Parameters / Tree Nodes (log scale)")
    ax.set_ylabel("Expanding-Window CV RMSE (USD/mile)")
    ax.set_title("B. Accuracy-vs-Complexity Pareto Frontier", loc="left", fontweight="bold")
    ax.grid(True, which="both", color=GRID, linestyle="--", linewidth=0.5)

    fig.tight_layout()
    p4 = figures_dir / "w4_04_slice_calibration_and_pareto.png"
    fig.savefig(p4, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths["w4_04"] = str(p4.relative_to(REPO_ROOT))

    return paths


def run_week4_selection_pipeline(
    *,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    n_boot: int = 2000,
    n_shuffle_perms: int = 20,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run full 10-model Week 4 head-to-head evaluation, power audit, and figure export."""
    t0 = time.perf_counter()
    m_dir = Path(models_dir)
    f_dir = Path(figures_dir)

    tuning_path = m_dir / "week4_tuning_summary.json"
    if not tuning_path.exists():
        raise FileNotFoundError(
            f"Missing {tuning_path}. Run `.venv/bin/python -m src.train_week4` first."
        )
    tuning_summary = json.loads(tuning_path.read_text(encoding="utf-8"))

    full_df = load_train()
    train_df, valid_df = split_train_validation(full_df, valid_frac=0.2, seed=SEED)
    train_chrono = _sort_chrono(train_df)
    y_valid = valid_df[TARGET].to_numpy(dtype=np.float64)

    # Confirm Week 6 final holdout remains programmatically sealed (never touched here!)
    holdout_env_unsealed = os.environ.get("FREIGHT_UNSEAL_HOLDOUT") == "week4"
    if holdout_env_unsealed:
        raise RuntimeError("FREIGHT_UNSEAL_HOLDOUT must remain unset during Week 4 selection.")

    # Load frozen Week 4 bundles from disk (and refit Week 1/2/3 baselines deterministically or load bundles)
    w2_ridge_bundle = TrainedModelBundle.load(m_dir / "gd_ridge_v1.json")
    w2_gbdt_bundle = TrainedModelBundle.load(m_dir / "gbdt_v1.json")
    w3_ridge_bundle = TrainedModelBundle.load(m_dir / "w3_gd_ridge_enriched_v1.json")
    w3_huber_bundle = TrainedModelBundle.load(m_dir / "w3_huber_gd_enriched_v1.json")
    w3_gbdt_bundle = TrainedModelBundle.load(m_dir / "w3_gbdt_regularized_v1.json")
    w4_gbdt_bundle = TrainedModelBundle.load(m_dir / "w4_gbdt_tuned_v1.json")
    w4_mlp_bundle = TrainedModelBundle.load(m_dir / "w4_mlp_tuned_v1.json")
    w4_hybrid_bundle = TrainedModelBundle.load(m_dir / "w4_ridge_gbdt_hybrid_v1.json")
    w4_stack_bundle = TrainedModelBundle.load(m_dir / "w4_stacked_ensemble_v1.json")
    w1_heuristic = fit_baseline(train_df)

    # Extract frozen tuned params for leak-free CV re-evaluation across all 3 CV schemes
    best_gbdt_params = dict(tuning_summary["grids"]["gbdt_tuned"]["selected"]["params"])
    best_mlp_params = dict(tuning_summary["grids"]["mlp_tuned"]["selected"]["params"])
    best_mlp_params["hidden_dims"] = tuple(int(h) for h in best_mlp_params["hidden_dims"])
    best_hybrid_params = dict(tuning_summary["grids"]["ridge_gbdt_hybrid"]["selected"]["params"])
    best_stack_params = dict(tuning_summary["grids"]["stacked_ensemble"]["selected"]["params"])
    stack_base_specs = list(w4_stack_bundle.estimator.base_specs)

    # CV splits strictly inside train_df (n = 1,921)
    exp_gap0 = make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=0)
    exp_gap10 = make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=10)
    strat_5f = make_stratified_folds(train_df, n_splits=5, seed=SEED)

    def _make_prep_fit_predict(prep_cls: Any, prep_kwargs: dict[str, Any], est_factory: Any, chrono_sort: bool = False):
        def _fn(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
            tr_use = _sort_chrono(tr) if chrono_sort else tr
            prep = prep_cls(**prep_kwargs)
            y_tr = tr_use[TARGET].to_numpy(dtype=np.float64)
            X_tr = prep.fit_transform(tr_use, y_tr) if prep_cls is EngineeredFeaturePreprocessor else prep.fit_transform(tr_use)
            X_va = prep.transform(va)
            est = est_factory().fit(X_tr, y_tr)
            return est.predict(X_va)
        return _fn

    candidates: list[dict[str, Any]] = [
        {
            "key": "w1_heuristic_baseline",
            "label": "W1/W2 Hierarchical Rate-Card Heuristic",
            "complexity_tier": "baseline",
            "artifact_file": None,
            "model": w1_heuristic,
            "predict_fn": lambda df_in, m=w1_heuristic: predict_baseline(m, df_in),
            "fit_predict": lambda tr, va: predict_baseline(fit_baseline(tr), va),
        },
        {
            "key": "w2_gd_ridge",
            "label": "W2 GD Ridge (39 raw features, l2=1.0)",
            "complexity_tier": "linear",
            "artifact_file": "gd_ridge_v1.json",
            "model": w2_ridge_bundle,
            "fit_predict": _make_prep_fit_predict(QuoteFeaturePreprocessor, {}, lambda: GradientDescentRidgeRegressor(**DEFAULT_RIDGE_PARAMS)),
        },
        {
            "key": "w2_gbdt_default",
            "label": "W2 GBDT Default (39 raw, d=3, n=100)",
            "complexity_tier": "tree",
            "artifact_file": "gbdt_v1.json",
            "model": w2_gbdt_bundle,
            "fit_predict": _make_prep_fit_predict(QuoteFeaturePreprocessor, {}, lambda: GradientBoostedTreesRegressor(**DEFAULT_GBDT_PARAMS)),
        },
        {
            "key": "w3_gd_ridge_enriched",
            "label": "W3 GD Ridge Enriched (47 feat, l2=3.0)",
            "complexity_tier": "linear",
            "artifact_file": "w3_gd_ridge_enriched_v1.json",
            "model": w3_ridge_bundle,
            "fit_predict": _make_prep_fit_predict(EngineeredFeaturePreprocessor, {"feature_groups": SELECTED_WEEK3_GROUPS}, lambda: GradientDescentRidgeRegressor(**WEEK3_RIDGE_PARAMS)),
        },
        {
            "key": "w3_huber_gd_enriched",
            "label": "W3 Huber GD Enriched (47 feat, d=2.0, l2=2.0)",
            "complexity_tier": "linear",
            "artifact_file": "w3_huber_gd_enriched_v1.json",
            "model": w3_huber_bundle,
            "fit_predict": _make_prep_fit_predict(EngineeredFeaturePreprocessor, {"feature_groups": SELECTED_WEEK3_GROUPS}, lambda: HuberGradientDescentRegressor(**WEEK3_HUBER_PARAMS)),
        },
        {
            "key": "w3_gbdt_regularized",
            "label": "W3 Regularized GBDT (47 feat, d=1, n=15)",
            "complexity_tier": "tree",
            "artifact_file": "w3_gbdt_regularized_v1.json",
            "model": w3_gbdt_bundle,
            "fit_predict": _make_prep_fit_predict(EngineeredFeaturePreprocessor, {"feature_groups": SELECTED_WEEK3_GROUPS}, lambda: GradientBoostedTreesRegressor(**WEEK3_GBDT_PARAMS)),
        },
        {
            "key": "w4_gbdt_tuned",
            "label": "W4 Tuned Stochastic GBDT (47 feat)",
            "complexity_tier": "tree",
            "artifact_file": "w4_gbdt_tuned_v1.json",
            "model": w4_gbdt_bundle,
            "fit_predict": _make_prep_fit_predict(EngineeredFeaturePreprocessor, {"feature_groups": SELECTED_WEEK3_GROUPS}, lambda: GradientBoostedTreesRegressor(**best_gbdt_params)),
        },
        {
            "key": "w4_mlp_tuned",
            "label": "W4 Regularized Tabular MLP (47 feat)",
            "complexity_tier": "high",
            "artifact_file": "w4_mlp_tuned_v1.json",
            "model": w4_mlp_bundle,
            "fit_predict": _make_prep_fit_predict(EngineeredFeaturePreprocessor, {"feature_groups": SELECTED_WEEK3_GROUPS}, lambda: MLPRegressor(**best_mlp_params), chrono_sort=True),
        },
        {
            "key": "w4_ridge_gbdt_hybrid",
            "label": "W4 Ridge+GBDT Residual Hybrid (47 feat)",
            "complexity_tier": "high",
            "artifact_file": "w4_ridge_gbdt_hybrid_v1.json",
            "model": w4_hybrid_bundle,
            "fit_predict": _make_prep_fit_predict(EngineeredFeaturePreprocessor, {"feature_groups": SELECTED_WEEK3_GROUPS}, lambda: LinearResidualGBDTRegressor(**best_hybrid_params)),
        },
        {
            "key": "w4_stacked_ensemble",
            "label": "W4 Zero-Leakage OOF Stacked Ensemble (4 families)",
            "complexity_tier": "high",
            "artifact_file": "w4_stacked_ensemble_v1.json",
            "model": w4_stack_bundle,
            "fit_predict": _make_prep_fit_predict(
                EngineeredFeaturePreprocessor,
                {"feature_groups": SELECTED_WEEK3_GROUPS},
                lambda: StackedEnsembleRegressor(
                    base_specs=stack_base_specs,
                    meta_mode=str(best_stack_params["meta_mode"]),
                    meta_l2=float(best_stack_params["meta_l2"]),
                    n_inner_splits=3,
                    inner_min_train_frac=0.40,
                ),
                chrono_sort=True,
            ),
        },
    ]

    model_results: dict[str, Any] = {}
    exp_oof_preds: dict[str, np.ndarray] = {}
    strat_oof_preds: dict[str, np.ndarray] = {}
    valid_preds: dict[str, np.ndarray] = {}
    exp_oof_idx_ref: np.ndarray | None = None
    exp_oof_y_ref: np.ndarray | None = None
    strat_oof_idx_ref: np.ndarray | None = None
    strat_oof_y_ref: np.ndarray | None = None

    for c in candidates:
        key = c["key"]
        g0_res, e_idx, e_y, e_p = _eval_splits_with_oof(train_df, exp_gap0, c["fit_predict"])
        g10_res, _, _, _ = _eval_splits_with_oof(train_df, exp_gap10, c["fit_predict"])
        s5_res, s_idx, s_y, s_p = _eval_splits_with_oof(train_df, strat_5f, c["fit_predict"])

        exp_oof_preds[key] = e_p
        strat_oof_preds[key] = s_p
        if exp_oof_idx_ref is None:
            exp_oof_idx_ref, exp_oof_y_ref = e_idx, e_y
            strat_oof_idx_ref, strat_oof_y_ref = s_idx, s_y

        # Untouched held-out test set evaluation (n=479)
        mdl = c["model"]
        pred_fn = c["predict_fn"] if "predict_fn" in c else mdl.predict
        v_pred = np.asarray(pred_fn(valid_df), dtype=np.float64)
        valid_preds[key] = v_pred
        v_metrics = compute_regression_metrics(y_valid, v_pred, threshold=MISPRICING_THRESHOLD_USD_PER_MILE)
        tr_pred = np.asarray(pred_fn(train_chrono), dtype=np.float64)
        tr_metrics = compute_regression_metrics(train_chrono[TARGET].to_numpy(dtype=np.float64), tr_pred)

        # Serving engineering stats
        art_kb = (
            float((m_dir / c["artifact_file"]).stat().st_size / 1024.0)
            if c["artifact_file"] is not None and (m_dir / c["artifact_file"]).exists()
            else 0.0
        )
        latency_ms = _measure_inference_latency_ms_per_1k(pred_fn, valid_df, repeats=15)
        n_params = _count_model_parameters(mdl)
        esc_count = (
            int(mdl.predict_with_escalation_flags(valid_df)["escalate_to_pricing_desk"].sum())
            if isinstance(mdl, TrainedModelBundle)
            else None
        )

        model_results[key] = {
            "label": c["label"],
            "complexity_tier": c["complexity_tier"],
            "n_parameters": n_params,
            "artifact_size_kb": art_kb,
            "latency_ms_per_1k": latency_ms,
            "valid_escalations": esc_count,
            "train_fit_rmse": float(tr_metrics["rmse"]),
            "overfit_gap_rmse": float(v_metrics["rmse"] - tr_metrics["rmse"]),
            "expanding_cv_gap0": {
                **g0_res["flat_summary"],
                "pooled_oof_rmse": float(g0_res["pooled"]["rmse"]),
                "pooled_oof_mae": float(g0_res["pooled"]["mae"]),
                "pooled_oof_p90": float(g0_res["pooled"]["p90_abs_err"]),
                "pooled_oof_bias": float(g0_res["pooled"]["bias"]),
                "pooled_oof_r2": float(g0_res["pooled"]["r2"]),
            },
            "expanding_cv_gap10": {
                **g10_res["flat_summary"],
                "pooled_oof_rmse": float(g10_res["pooled"]["rmse"]),
            },
            "stratified_cv_5fold": {
                **s5_res["flat_summary"],
                "pooled_oof_rmse": float(s5_res["pooled"]["rmse"]),
                "pooled_oof_r2": float(s5_res["pooled"]["r2"]),
            },
            "held_out_test": v_metrics,
        }

    assert exp_oof_y_ref is not None and exp_oof_idx_ref is not None
    assert strat_oof_y_ref is not None and strat_oof_idx_ref is not None

    # Paired bootstrap comparisons (B = 2000) vs W3 GD Ridge, W3 Reg GBDT, and W2 GBDT Default
    def _build_bootstrap_table(base_key: str) -> dict[str, dict[str, dict[str, float]]]:
        out: dict[str, dict[str, dict[str, float]]] = {"expanding_oof": {}, "held_out_test": {}}
        for c in candidates:
            k = c["key"]
            if k == base_key:
                continue
            out["expanding_oof"][k] = _paired_bootstrap_with_power(
                exp_oof_y_ref, exp_oof_preds[base_key], exp_oof_preds[k], metric="rmse", n_boot=n_boot, seed=SEED
            )
            out["held_out_test"][k] = _paired_bootstrap_with_power(
                y_valid, valid_preds[base_key], valid_preds[k], metric="rmse", n_boot=n_boot, seed=SEED
            )
        return out

    boot_vs_w3_ridge = _build_bootstrap_table("w3_gd_ridge_enriched")
    boot_vs_w3_gbdt = _build_bootstrap_table("w3_gbdt_regularized")
    boot_vs_w2_gbdt = _build_bootstrap_table("w2_gbdt_default")

    # Priority operational slices on Held-Out Test (n=479) and Expanding OOF (n=1,249)
    train_lanes = train_df["origin_market"].fillna("MISSING").astype(str) + " -> " + train_df["destination_market"].fillna("MISSING").astype(str)
    train_lane_counts = train_lanes.value_counts()
    valid_masks = _compute_slice_masks(valid_df, train_lane_counts)
    exp_oof_df = train_df.iloc[exp_oof_idx_ref]
    oof_masks = _compute_slice_masks(exp_oof_df, train_lane_counts)

    slices_valid: dict[str, dict[str, Any]] = {}
    slices_oof: dict[str, dict[str, Any]] = {}
    for sname, mask in valid_masks.items():
        slices_valid[sname] = {"n": int(np.sum(mask)), "actual_mean": float(np.mean(y_valid[mask])) if np.any(mask) else float("nan")}
        for c in candidates:
            k = c["key"]
            slices_valid[sname][k] = compute_regression_metrics(y_valid[mask], valid_preds[k][mask]) if np.any(mask) else {}
    for sname, mask in oof_masks.items():
        slices_oof[sname] = {"n": int(np.sum(mask)), "actual_mean": float(np.mean(exp_oof_y_ref[mask])) if np.any(mask) else float("nan")}
        for c in candidates:
            k = c["key"]
            slices_oof[sname][k] = compute_regression_metrics(exp_oof_y_ref[mask], exp_oof_preds[k][mask]) if np.any(mask) else {}

    # Urgent <2h Stratified Pooled OOF (n=12) with bootstrap CI (resolves Week 3 Code Review #4!)
    strat_oof_df = train_df.iloc[strat_oof_idx_ref]
    urgent_strat_mask = (strat_oof_df["hours_to_pickup"].to_numpy(dtype=np.float64) < 2.0)
    urgent_strat_y = strat_oof_y_ref[urgent_strat_mask]
    urgent_oof_ci: dict[str, Any] = {"n": int(np.sum(urgent_strat_mask)), "actual_mean": float(np.mean(urgent_strat_y))}
    for k in ["w2_gd_ridge", "w3_gd_ridge_enriched", "w3_gbdt_regularized", "w4_gbdt_tuned", "w4_mlp_tuned", "w4_stacked_ensemble"]:
        m = compute_regression_metrics(urgent_strat_y, strat_oof_preds[k][urgent_strat_mask])
        entry: dict[str, Any] = {"rmse": m["rmse"], "mae": m["mae"], "bias": m["bias"]}
        if k != "w2_gd_ridge":
            # Bootstrap CI on bias reduction & RMSE delta vs W2 GD Ridge
            rng_u = np.random.default_rng(SEED + 99)
            n_u = len(urgent_strat_y)
            b_idx = rng_u.integers(0, n_u, size=(n_boot, n_u))
            err_base = strat_oof_preds["w2_gd_ridge"][urgent_strat_mask] - urgent_strat_y
            err_cand = strat_oof_preds[k][urgent_strat_mask] - urgent_strat_y
            bias_diff_samples = np.abs(np.mean(err_cand[b_idx], axis=1)) - np.abs(np.mean(err_base[b_idx], axis=1))
            rmse_boot = _paired_bootstrap_with_power(
                urgent_strat_y,
                strat_oof_preds["w2_gd_ridge"][urgent_strat_mask],
                strat_oof_preds[k][urgent_strat_mask],
                metric="rmse",
                n_boot=n_boot,
                seed=SEED + 99,
            )
            entry["rmse_diff_vs_w2_ridge"] = rmse_boot
            entry["abs_bias_diff_vs_w2_ridge"] = {
                "observed": float(abs(np.mean(err_cand)) - abs(np.mean(err_base))),
                "ci_low_95": float(np.quantile(bias_diff_samples, 0.025)),
                "ci_high_95": float(np.quantile(bias_diff_samples, 0.975)),
                "prob_lower_abs_bias": float(np.mean(bias_diff_samples < 0.0)),
                "underpowered_warning": True,
            }
        urgent_oof_ci[k] = entry

    # Programmatic Pre-Registered Promotion Gate Decision
    w3_ridge_exp = model_results["w3_gd_ridge_enriched"]["expanding_cv_gap0"]["rmse_mean"]
    w3_ridge_p90 = model_results["w3_gd_ridge_enriched"]["expanding_cv_gap0"]["pooled_oof_p90"]
    gate_checks: dict[str, Any] = {}
    promoted_candidates: list[tuple[float, str]] = []

    for k in ["w4_gbdt_tuned", "w4_mlp_tuned", "w4_ridge_gbdt_hybrid", "w4_stacked_ensemble"]:
        tier = model_results[k]["complexity_tier"]
        req_gain = SINGLE_TREE_PROMOTION_GATE_USD if tier == "tree" else HIGH_COMPLEXITY_PROMOTION_GATE_USD
        cand_exp = model_results[k]["expanding_cv_gap0"]["rmse_mean"]
        cand_p90 = model_results[k]["expanding_cv_gap0"]["pooled_oof_p90"]
        boot_oof = boot_vs_w3_ridge["expanding_oof"][k]
        boot_val = boot_vs_w3_ridge["held_out_test"][k]
        gain_usd = float(w3_ridge_exp - cand_exp)
        p90_reg = float(cand_p90 - w3_ridge_p90)
        passed_gain = gain_usd >= req_gain
        passed_prob = boot_oof["prob_candidate_better"] >= PROMOTION_MIN_BOOT_PROB
        passed_p90 = p90_reg <= MAX_P90_REGRESSION_USD
        passed_val_non_degrade = boot_val["observed_diff"] <= 0.005
        passed_all = bool(passed_gain and passed_prob and passed_p90 and passed_val_non_degrade)
        gate_checks[k] = {
            "required_rmse_gain_usd": req_gain,
            "observed_exp_cv_gain_usd": gain_usd,
            "oof_prob_better_vs_w3_ridge": boot_oof["prob_candidate_better"],
            "p90_delta_usd": p90_reg,
            "held_out_test_rmse_diff_vs_w3_ridge": boot_val["observed_diff"],
            "passed_gain_gate": passed_gain,
            "passed_bootstrap_gate": passed_prob,
            "passed_p90_gate": passed_p90,
            "passed_held_out_check": passed_val_non_degrade,
            "promoted": passed_all,
        }
        if passed_all:
            promoted_candidates.append((cand_exp, k))

    if promoted_candidates:
        promoted_candidates.sort(key=lambda t: t[0])
        selected_champion = promoted_candidates[0][1]
        selection_outcome = "PROMOTED_WEEK4_ADVANCED_ARCHITECTURE"
    else:
        selected_champion = "w3_gd_ridge_enriched"
        selection_outcome = "RETAINED_PARSIMONIOUS_W3_GD_RIDGE_CHAMPION"

    # Best advanced model (for Week 5 ensemble uncertainty / challenger shadow tracking)
    w4_keys_only = ["w4_gbdt_tuned", "w4_mlp_tuned", "w4_ridge_gbdt_hybrid", "w4_stacked_ensemble"]
    best_w4_advanced = min(w4_keys_only, key=lambda k: model_results[k]["expanding_cv_gap0"]["rmse_mean"])

    # Upgraded 20-permutation Gate 5 label-shuffle check on the selected champion
    champ_fit_fn = next(c["fit_predict"] for c in candidates if c["key"] == selected_champion)
    gate5_20perm = _run_20perm_label_shuffle_gate(
        train_df, exp_gap0, champ_fit_fn, n_perms=n_shuffle_perms, seed=SEED
    )

    champ_valid_r2 = float(model_results[selected_champion]["held_out_test"]["r2"])
    # Stacker base disagreement stats on held-out test (Week 5 Uncertainty bridge)
    _, stack_valid_disagree = w4_stack_bundle.estimator.predict_with_disagreement(
        w4_stack_bundle.preprocessor.transform(valid_df)
    )

    selection_summary: dict[str, Any] = {
        "pipeline": "week4_model_selection",
        "holdout_sealed": True,
        "holdout_policy": "freight_load_pricing_holdout.csv retained sealed through Week 4-5 for Week 6 Final Evaluation",
        "evaluation_test_split": "valid (n=479, stratified 20% untouched split from freight_load_pricing_train.csv, SEED=42)",
        "n_train": int(len(train_df)),
        "n_valid_test": int(len(valid_df)),
        "n_bootstrap": int(n_boot),
        "models": model_results,
        "paired_bootstrap_vs_w3_ridge": boot_vs_w3_ridge,
        "paired_bootstrap_vs_w3_gbdt": boot_vs_w3_gbdt,
        "paired_bootstrap_vs_w2_gbdt": boot_vs_w2_gbdt,
        "slices_held_out_test": slices_valid,
        "slices_expanding_oof": slices_oof,
        "urgent_lt_2h_stratified_oof_ci": urgent_oof_ci,
        "promotion_gate_checks": gate_checks,
        "selection_decision": {
            "selected_champion": selected_champion,
            "selected_champion_label": model_results[selected_champion]["label"],
            "outcome": selection_outcome,
            "best_week4_advanced_challenger": best_w4_advanced,
            "production_min_r2_threshold": PRODUCTION_MIN_R2_THRESHOLD,
            "champion_held_out_r2": champ_valid_r2,
            "autonomous_production_ready": bool(champ_valid_r2 >= PRODUCTION_MIN_R2_THRESHOLD),
            "deployment_mode": "SHADOW_OR_ASSISTED_WITH_ESCALATION_GUARDRAILS_ONLY",
        },
        "gate5_20perm_label_shuffle": gate5_20perm,
        "week5_disagreement_preview": {
            "valid_mean_base_std_usd": float(np.mean(stack_valid_disagree)),
            "valid_p90_base_std_usd": float(np.quantile(stack_valid_disagree, 0.90)),
            "valid_max_base_std_usd": float(np.max(stack_valid_disagree)),
        },
        "runtime_sec": float(time.perf_counter() - t0),
    }

    if save_outputs:
        fig_paths = _generate_week4_figures(tuning_summary, selection_summary, f_dir)
        selection_summary["figures"] = fig_paths
        out_path = m_dir / "week4_selection_summary.json"
        out_path.write_text(json.dumps(selection_summary, indent=2), encoding="utf-8")
        selection_summary["summary_artifact"] = str(out_path.relative_to(REPO_ROOT))

    return selection_summary


def format_week4_selection_text(summary: dict[str, Any]) -> str:
    """Format readable console summary of Week 4 10-model head-to-head selection."""
    lines = [
        "=== WEEK 4 HEAD-TO-HEAD MODEL SELECTION (10 CANDIDATES) ===",
        f"Runtime: {summary['runtime_sec']:.2f}s | Held-out test: valid (n={summary['n_valid_test']}) | Week 6 holdout sealed={summary['holdout_sealed']}",
        "",
        f"{'Model':25s} {'Exp-CV0':>8s} {'Exp-CV10':>9s} {'Strat5':>8s} {'TestRMSE':>9s} {'TestMAE':>8s} {'TestP90':>8s} {'TestR2':>8s} {'Params':>7s} {'ms/1k':>7s}",
        "-" * 106,
    ]
    for k, m in summary["models"].items():
        lines.append(
            f"{k:25s} {m['expanding_cv_gap0']['rmse_mean']:8.4f} {m['expanding_cv_gap10']['rmse_mean']:9.4f} "
            f"{m['stratified_cv_5fold']['rmse_mean']:8.4f} {m['held_out_test']['rmse']:9.4f} "
            f"{m['held_out_test']['mae']:8.4f} {m['held_out_test']['p90_abs_err']:8.4f} "
            f"{m['held_out_test']['r2']:+8.4f} {m['n_parameters']:7d} {m['latency_ms_per_1k']:7.2f}"
        )
    dec = summary["selection_decision"]
    lines.append("")
    lines.append(f"DECISION: {dec['outcome']} -> Champion = {dec['selected_champion']} ({dec['selected_champion_label']})")
    lines.append(f"Best W4 Advanced Challenger: {dec['best_week4_advanced_challenger']} | Autonomous Ready: {dec['autonomous_production_ready']}")
    g5 = summary["gate5_20perm_label_shuffle"]
    lines.append(f"Gate 5 (20-perm label shuffle): mean R2 = {g5['mean_oof_r2']:+.5f}, max R2 = {g5['max_oof_r2']:+.5f}, passed={g5['passed']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Week 4 10-model head-to-head selection and generate figures.")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-shuffle-perms", type=int, default=20)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    summary = run_week4_selection_pipeline(
        models_dir=args.models_dir,
        figures_dir=args.figures_dir,
        n_boot=args.n_boot,
        n_shuffle_perms=args.n_shuffle_perms,
        save_outputs=not args.no_save,
    )
    print(format_week4_selection_text(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
