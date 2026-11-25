"""Week 2 validation error analysis and supporting chart generator.

Slices validation predictions (``valid_df``, ``n=479``, ``SEED=42``) from the
saved Week 2 model artifacts (``gd_ridge_v1.json`` and ``gbdt_v1.json``)
against the Week 1 heuristic baseline along three required operational axes:
1. Lane (lane sparsity tier, origin/destination markets, same vs cross-market,
   and distance bands)
2. Load type (equipment type, train-quartile weight bands, and shipper tier)
3. Lead time (``hours_to_pickup`` operational buckets and pickup regimes)

Also computes target-regime tail compression, optimization/overfitting curves,
and exports four CVD-safe publication charts under ``reports/figures/``.

Usage
-----
    python -m src.error_analysis
    python -m src.error_analysis --json
    python -m src.error_analysis --figures-dir reports/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baseline import (
    MISPRICING_THRESHOLD_USD_PER_MILE,
    fit_baseline,
    predict_baseline,
)
from src.cv import compute_regression_metrics
from src.data import (
    ID_COL,
    REPO_ROOT,
    SEED,
    TARGET,
    load_train,
    pickup_regime,
    split_train_validation,
)
from src.models import (
    GradientBoostedTreesRegressor,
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
from src.train import DEFAULT_ARTIFACT_DIR, fit_gbdt_bundle, fit_gd_ridge_bundle

DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "figures"
TEAL = "#1f9d8b"
PURPLE = "#6e56cf"


def _lead_time_bucket(series: pd.Series) -> pd.Series:
    """Bucket ``hours_to_pickup`` into operational lead-time regimes."""
    def _classify(val: Any) -> str:
        if pd.isna(val):
            return "unknown (NaN)"
        h = float(val)
        if h < 2.0:
            return "urgent (<2h)"
        if h < 6.0:
            return "near_urgent (2-6h)"
        if h < 24.0:
            return "same_day (6-24h)"
        if h < 72.0:
            return "short (24-72h)"
        return "planned (>=72h)"

    return series.map(_classify)


def _distance_band(series: pd.Series) -> pd.Series:
    """Bucket ``lane_distance_miles`` into Week 1 rate-card haul bands."""
    def _classify(val: Any) -> str:
        if pd.isna(val):
            return "<missing>"
        d = float(val)
        if d < 250.0:
            return "<250 mi"
        if d < 750.0:
            return "250-750 mi"
        if d < 1500.0:
            return "750-1500 mi"
        if d < 2200.0:
            return "1500-2200 mi"
        return ">=2200 mi"

    return series.map(_classify)


def _lane_type(df: pd.DataFrame) -> pd.Series:
    """Classify each load as same-market, cross-market, or missing-market."""
    orig = df["origin_market"]
    dest = df["destination_market"]
    miss = orig.isna() | dest.isna()
    same = (~miss) & (orig.astype(str) == dest.astype(str))
    out = np.where(miss, "missing_market", np.where(same, "same_market", "cross_market"))
    return pd.Series(out, index=df.index)


def _lane_sparsity_tier(train_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.Series:
    """Assign each row a lane-sparsity tier using ONLY training lane counts."""
    tr_known = train_df["origin_market"].notna() & train_df["destination_market"].notna()
    tr_pairs = (
        train_df.loc[tr_known, "origin_market"].astype(str)
        + " -> "
        + train_df.loc[tr_known, "destination_market"].astype(str)
    )
    pair_counts = tr_pairs.value_counts().to_dict()

    tiers: list[str] = []
    for o, d in zip(target_df["origin_market"], target_df["destination_market"]):
        if pd.isna(o) or pd.isna(d):
            tiers.append("missing_market")
            continue
        pair = f"{o} -> {d}"
        cnt = int(pair_counts.get(pair, 0))
        if pair == "Southeast -> Southeast":
            tiers.append("core_SE_to_SE")
        elif cnt >= 10:
            tiers.append("moderate_train_ge_10")
        elif cnt >= 1:
            tiers.append("sparse_train_1_to_9")
        else:
            tiers.append("unseen_lane_train_0")
    return pd.Series(tiers, index=target_df.index)


def _weight_band(train_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.Series:
    """Bucket ``load_weight_lbs`` by training-set quartiles (no valid peeking)."""
    q25, q50, q75 = np.quantile(train_df["load_weight_lbs"].dropna().to_numpy(dtype=float), [0.25, 0.50, 0.75])

    def _classify(val: Any) -> str:
        if pd.isna(val):
            return "<missing>"
        w = float(val)
        if w < q25:
            return f"Q1 (<{int(round(q25/1000))}k lbs)"
        if w < q50:
            return f"Q2 ({int(round(q25/1000))}-{int(round(q50/1000))}k lbs)"
        if w < q75:
            return f"Q3 ({int(round(q50/1000))}-{int(round(q75/1000))}k lbs)"
        return f"Q4 (>={int(round(q75/1000))}k lbs)"

    return target_df["load_weight_lbs"].map(_classify)


def _target_rate_band(series: pd.Series) -> pd.Series:
    """Bucket actual rate into pricing regimes to expose tail compression."""
    def _classify(val: float) -> str:
        if val < 2.50:
            return "low (<$2.50)"
        if val < 5.00:
            return "core ($2.50-$5.00)"
        if val < 7.00:
            return "elevated ($5.00-$7.00)"
        return "surge (>=$7.00)"

    return series.map(_classify)


def slice_comparison_table(
    eval_df: pd.DataFrame,
    group_series: pd.Series,
    ordered_groups: list[str] | None = None,
    threshold: float = MISPRICING_THRESHOLD_USD_PER_MILE,
) -> list[dict[str, Any]]:
    """Compute per-slice metrics for Heuristic, GD Ridge, and GBDT plus deltas."""
    groups = ordered_groups if ordered_groups is not None else sorted(group_series.unique().tolist())
    rows: list[dict[str, Any]] = []
    for grp in groups:
        mask = (group_series == grp).to_numpy()
        n = int(mask.sum())
        if n == 0:
            continue
        sub = eval_df.loc[mask]
        y = sub[TARGET].to_numpy(dtype=np.float64)
        m_heur = compute_regression_metrics(y, sub["pred_heuristic"].to_numpy(), threshold=threshold)
        m_ridge = compute_regression_metrics(y, sub["pred_gd_ridge"].to_numpy(), threshold=threshold)
        m_gbdt = compute_regression_metrics(y, sub["pred_gbdt"].to_numpy(), threshold=threshold)
        rows.append({
            "group": str(grp),
            "n": n,
            "actual_mean": float(np.mean(y)),
            "actual_median": float(np.median(y)),
            "heuristic_mae": m_heur["mae"],
            "heuristic_rmse": m_heur["rmse"],
            "heuristic_bias": m_heur["bias"],
            "heuristic_mispriced_pct": m_heur["mispriced_pct"],
            "gd_ridge_mae": m_ridge["mae"],
            "gd_ridge_rmse": m_ridge["rmse"],
            "gd_ridge_bias": m_ridge["bias"],
            "gd_ridge_mispriced_pct": m_ridge["mispriced_pct"],
            "gbdt_mae": m_gbdt["mae"],
            "gbdt_rmse": m_gbdt["rmse"],
            "gbdt_bias": m_gbdt["bias"],
            "gbdt_mispriced_pct": m_gbdt["mispriced_pct"],
            "delta_ridge_vs_heur_mae": m_ridge["mae"] - m_heur["mae"],
            "delta_ridge_vs_heur_rmse": m_ridge["rmse"] - m_heur["rmse"],
            "delta_gbdt_vs_heur_mae": m_gbdt["mae"] - m_heur["mae"],
            "delta_gbdt_vs_heur_rmse": m_gbdt["rmse"] - m_heur["rmse"],
            "delta_gbdt_vs_ridge_rmse": m_gbdt["rmse"] - m_ridge["rmse"],
        })
    return rows


def _load_or_fit_bundles(
    train_df: pd.DataFrame,
    artifact_dir: Path | None,
) -> tuple[TrainedModelBundle, TrainedModelBundle]:
    """Load saved Week 2 JSON artifacts if present, else fit cleanly on train_df."""
    if artifact_dir is not None:
        rp = artifact_dir / "gd_ridge_v1.json"
        gp = artifact_dir / "gbdt_v1.json"
        if rp.is_file() and gp.is_file():
            return TrainedModelBundle.load(rp), TrainedModelBundle.load(gp)
    return fit_gd_ridge_bundle(train_df), fit_gbdt_bundle(train_df)


def _plot_optimization_and_overfitting(
    ridge_bundle: TrainedModelBundle,
    gbdt_bundle: TrainedModelBundle,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    heur_valid_rmse: float,
    ridge_valid_rmse: float,
    out_path: Path,
) -> None:
    """Figure 1: Batch GD Ridge convergence + GBDT staged train-vs-valid overfitting."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)

    # Left panel: GD Ridge objective & gradient norm
    ax = axes[0]
    r_diag = ridge_bundle.estimator.to_dict()["diagnostics"]
    iters = np.asarray(r_diag["sampled_iters"], dtype=float)
    losses = np.asarray(r_diag["sampled_loss"], dtype=float)
    gnorms = np.asarray(r_diag["sampled_grad_norm"], dtype=float)

    l1 = ax.plot(iters, losses, color=BLUE, lw=2.2, label="Regularized MSE Loss (left)")
    ax.set_xlabel("Gradient Descent Iteration")
    ax.set_ylabel("Objective Loss L(w, b)", color=BLUE)
    ax.tick_params(axis="y", labelcolor=BLUE)
    ax.set_title("Batch GD Ridge: Smooth Convex Convergence")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(GRID)
    l2 = ax2.semilogy(iters, gnorms, color=ORANGE, lw=1.8, ls="--", label="||grad L||_2 (log, right)")
    ax2.set_ylabel("Gradient L2 Norm (log scale)", color=ORANGE)
    ax2.tick_params(axis="y", labelcolor=ORANGE)
    ax2.grid(False)

    ax.annotate(
        f"Converged @ iter {r_diag['n_iter']}\n||g|| = {r_diag['final_grad_norm']:.1e}\nmax|w - w*| = {r_diag['closed_form_max_diff']:.1e}",
        xy=(iters[-1], losses[-1]),
        xytext=(0.45, 0.58),
        textcoords="axes fraction",
        fontsize=8.5,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SURFACE, edgecolor=GRID),
        arrowprops=dict(arrowstyle="->", color=INK_SECONDARY, lw=1.0),
    )
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="upper right", fontsize=8.3)

    # Right panel: GBDT staged train vs valid RMSE
    ax = axes[1]
    est = gbdt_bundle.estimator
    assert isinstance(est, GradientBoostedTreesRegressor)
    X_tr = gbdt_bundle.preprocessor.transform(train_df)
    X_va = gbdt_bundle.preprocessor.transform(valid_df)
    y_tr = train_df[TARGET].to_numpy(dtype=np.float64)
    y_va = valid_df[TARGET].to_numpy(dtype=np.float64)

    tr_staged = est.staged_predict(X_tr)
    va_staged = est.staged_predict(X_va)
    trees_x = np.arange(1, len(tr_staged) + 1)
    tr_rmse = [float(np.sqrt(np.mean((tr_staged[m] - y_tr) ** 2))) for m in range(len(tr_staged))]
    va_rmse = [float(np.sqrt(np.mean((va_staged[m] - y_va) ** 2))) for m in range(len(va_staged))]

    ax.plot(trees_x, tr_rmse, color=TEAL, lw=2.0, label="GBDT Train RMSE")
    ax.plot(trees_x, va_rmse, color=ORANGE, lw=2.2, label="GBDT Validation RMSE")
    ax.axhline(ridge_valid_rmse, color=BLUE, ls="--", lw=1.6, label=f"GD Ridge Valid RMSE ({ridge_valid_rmse:.3f})")
    ax.axhline(heur_valid_rmse, color=MUTED, ls=":", lw=1.6, label=f"Heuristic Valid RMSE ({heur_valid_rmse:.3f})")
    ax.fill_between(trees_x, tr_rmse, va_rmse, color=ORANGE, alpha=0.10)

    ax.annotate(
        f"Gap = +{va_rmse[-1] - tr_rmse[-1]:.3f} USD/mi\nat 100 trees (overfit)",
        xy=(100, va_rmse[-1]),
        xytext=(50, 2.34),
        fontsize=8.5,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SURFACE, edgecolor=GRID),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.1),
    )
    ax.set_xlabel("Boosting Iteration (Number of CART Trees)")
    ax.set_ylabel("RMSE (USD/mile)")
    ax.set_title("Default GBDT: Functional GD Overfits Low-SNR Residuals")
    ax.legend(loc="lower left", fontsize=8.2)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_model_comparison_and_tails(
    eval_df: pd.DataFrame,
    overall_metrics: dict[str, dict[str, float]],
    target_band_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Figure 2: Overall metric benchmark + target-regime error & bias compression."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7), constrained_layout=True)

    # Left panel: Overall MAE, RMSE, P90 comparison
    ax = axes[0]
    models = ["heuristic_baseline", "gd_ridge", "gbdt"]
    model_labels = ["Week 1\nHeuristic (L1)", "GD Ridge\n(Default L2)", "Default GBDT\n(100 Trees)"]
    metric_specs = [
        ("mae", "MAE", BLUE),
        ("rmse", "RMSE", ORANGE),
        ("p90_abs_err", "P90 |Err|", TEAL),
    ]
    x = np.arange(len(models))
    width = 0.25
    for idx, (m_key, m_lbl, col) in enumerate(metric_specs):
        vals = [overall_metrics[m][m_key] for m in models]
        bars = ax.bar(x + (idx - 1) * width, vals, width=width, color=col, label=m_lbl, edgecolor="none")
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.06,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=INK,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels)
    ax.set_ylabel("Error (USD/mile)")
    ax.set_ylim(0, 4.85)
    ax.set_title("Validation Error Metrics (n=479): L2 Fixes RMSE & P90")
    ax.legend(loc="upper right", ncol=3, fontsize=8.3)

    # Right panel: Mean signed error (bias) across target rate bands
    ax = axes[1]
    band_display = {
        "low (<$2.50)": "Low (<2.50)",
        "core ($2.50-$5.00)": "Core (2.50-5.00)",
        "elevated ($5.00-$7.00)": "Elevated (5.00-7.00)",
        "surge (>=$7.00)": "Surge (>=7.00)",
    }
    bx = np.arange(len(target_band_rows))
    bw = 0.25
    series_cfg = [
        ("heuristic_bias", "Heuristic", CONTEXT_GRAY),
        ("gd_ridge_bias", "GD Ridge", BLUE),
        ("gbdt_bias", "GBDT", ORANGE),
    ]
    for idx, (col_key, lbl, color) in enumerate(series_cfg):
        vals = [r[col_key] for r in target_band_rows]
        ax.bar(bx + (idx - 1) * bw, vals, width=bw, color=color, label=lbl)
    ax.axhline(0.0, color=INK, lw=1.0)
    ax.set_xticks(bx)
    ax.set_xticklabels(
        [f"{band_display.get(r['group'], r['group'])}\n(n={r['n']})" for r in target_band_rows],
        fontsize=8.5,
    )
    ax.set_xlabel("Actual Rate Regime (USD/mile)")
    ax.set_ylabel("Mean Signed Error: Pred - Actual (USD/mile)")
    ax.set_title("Severe Right-Tail Compression Across All Models")
    ax.legend(loc="upper right", fontsize=8.3)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_three_axis_slices(
    lane_rows: list[dict[str, Any]],
    equip_rows: list[dict[str, Any]],
    lead_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Figure 3: Validation RMSE sliced by Lane Sparsity, Load Type, and Lead Time."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), constrained_layout=True)

    panels = [
        (axes[0], lane_rows, "By Lane Sparsity Tier", {
            "core_SE_to_SE": "Core SE->SE",
            "moderate_train_ge_10": "Moderate (>=10)",
            "sparse_train_1_to_9": "Sparse (1-9)",
            "unseen_lane_train_0": "Unseen (n_tr=0)",
            "missing_market": "Missing Market",
        }),
        (axes[1], equip_rows, "By Load Type (Equipment)", {}),
        (axes[2], lead_rows, "By Lead Time (hours_to_pickup)", {
            "urgent (<2h)": "Urgent <2h",
            "near_urgent (2-6h)": "Near 2-6h",
            "same_day (6-24h)": "Same-day 6-24h",
            "short (24-72h)": "Short 24-72h",
            "planned (>=72h)": "Planned >=72h",
            "unknown (NaN)": "Unknown (NaN)",
        }),
    ]

    for ax, rows, title, rename in panels:
        y_pos = np.arange(len(rows))
        h = 0.26
        labels = [f"{rename.get(r['group'], r['group'])} (n={r['n']})" for r in rows]
        heur_v = [r["heuristic_rmse"] for r in rows]
        ridge_v = [r["gd_ridge_rmse"] for r in rows]
        gbdt_v = [r["gbdt_rmse"] for r in rows]

        ax.barh(y_pos + h, heur_v, height=h, color=CONTEXT_GRAY, label="Heuristic")
        ax.barh(y_pos, ridge_v, height=h, color=BLUE, label="GD Ridge")
        ax.barh(y_pos - h, gbdt_v, height=h, color=ORANGE, label="Default GBDT")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Validation RMSE (USD/mile)")
        ax.set_title(title)
        max_v = max(max(heur_v), max(ridge_v), max(gbdt_v))
        ax.set_xlim(0, max_v * 1.15)
        for yi, rv, gv in zip(y_pos, ridge_v, gbdt_v):
            ax.text(gv + 0.05, yi - h, f"{gv:.2f}", va="center", fontsize=7.4, color=ORANGE)
            ax.text(rv + 0.05, yi, f"{rv:.2f}", va="center", fontsize=7.4, color=BLUE)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=8.8)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_failure_modes_deep_dive(
    eval_df: pd.DataFrame,
    lead_rows: list[dict[str, Any]],
    gbdt_bundle: TrainedModelBundle,
    out_path: Path,
) -> None:
    """Figure 4: Quantitative deep dive into the Top 3 Failure Modes."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)

    # Left panel: Model MAE delta vs Heuristic across key error slices (counts computed dynamically)
    ax = axes[0]
    y_all = eval_df[TARGET].to_numpy()
    slice_specs = [
        ("Urgent <2h", (eval_df["lead_time_bucket"] == "urgent (<2h)").to_numpy()),
        ("Near-Urgent 2-6h", (eval_df["lead_time_bucket"] == "near_urgent (2-6h)").to_numpy()),
        (
            "Sparse/Unseen Lane",
            eval_df["lane_sparsity_tier"].isin(["sparse_train_1_to_9", "unseen_lane_train_0"]).to_numpy(),
        ),
        ("Missing Market", (eval_df["lane_sparsity_tier"] == "missing_market").to_numpy()),
        ("Intermodal", (eval_df["equipment_type"] == "Intermodal").to_numpy()),
        ("Low Rate <$2.50", (y_all < 2.50)),
        ("Surge Rate >=$7", (y_all >= 7.00)),
    ]
    slice_labels: list[str] = []
    ridge_dmae, gbdt_dmae = [], []
    for base_lbl, m in slice_specs:
        sub = eval_df.loc[m]
        slice_labels.append(f"{base_lbl}\n(n={len(sub)})")
        y_s = sub[TARGET].to_numpy()
        h_mae = float(np.mean(np.abs(y_s - sub["pred_heuristic"].to_numpy())))
        r_mae = float(np.mean(np.abs(y_s - sub["pred_gd_ridge"].to_numpy())))
        g_mae = float(np.mean(np.abs(y_s - sub["pred_gbdt"].to_numpy())))
        ridge_dmae.append(r_mae - h_mae)
        gbdt_dmae.append(g_mae - h_mae)

    y_pos = np.arange(len(slice_labels))
    h = 0.34
    ax.barh(y_pos - h / 2, ridge_dmae, height=h, color=BLUE, label="GD Ridge - Heuristic")
    ax.barh(y_pos + h / 2, gbdt_dmae, height=h, color=ORANGE, label="Default GBDT - Heuristic")
    ax.axvline(0.0, color=INK, lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(slice_labels, fontsize=8.2)
    ax.invert_yaxis()
    max_abs = max(max(abs(v) for v in ridge_dmae), max(abs(v) for v in gbdt_dmae))
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
    ax.set_xlabel("Delta MAE vs Week 1 Heuristic (USD/mile; negative = better)")
    ax.set_title("Where ML Models Beat vs Fail the Heuristic Baseline")
    ax.legend(loc="lower right", fontsize=8.1)
    for yi, rv, gv in zip(y_pos, ridge_dmae, gbdt_dmae):
        ax.text(
            rv + (0.02 if rv >= 0 else -0.02),
            yi - h / 2,
            f"{rv:+.2f}",
            va="center",
            ha="left" if rv >= 0 else "right",
            fontsize=7.6,
            color=BLUE,
        )
        ax.text(
            gv + (0.02 if gv >= 0 else -0.02),
            yi + h / 2,
            f"{gv:+.2f}",
            va="center",
            ha="left" if gv >= 0 else "right",
            fontsize=7.6,
            color=ORANGE,
        )

    # Right panel: Predicted-rate spread & GBDT split-selection noise vs actual distribution
    ax = axes[1]
    bins = np.linspace(1.0, 10.2, 24)
    ax.hist(
        eval_df[TARGET].to_numpy(),
        bins=bins,
        density=True,
        color=CONTEXT_GRAY,
        alpha=0.55,
        label="Actual Valid Rate",
    )
    ax.hist(
        eval_df["pred_heuristic"].to_numpy(),
        bins=np.linspace(2.5, 6.5, 25),
        density=True,
        histtype="step",
        lw=2.0,
        color=INK_SECONDARY,
        label=f"Heuristic Pred (std={eval_df['pred_heuristic'].std():.2f})",
    )
    ax.hist(
        eval_df["pred_gd_ridge"].to_numpy(),
        bins=np.linspace(2.5, 6.5, 30),
        density=True,
        histtype="step",
        lw=2.2,
        color=BLUE,
        label=f"GD Ridge Pred (std={eval_df['pred_gd_ridge'].std():.2f})",
    )
    ax.hist(
        eval_df["pred_gbdt"].to_numpy(),
        bins=np.linspace(2.0, 7.5, 28),
        density=True,
        histtype="step",
        lw=2.0,
        color=ORANGE,
        label=f"Default GBDT Pred (std={eval_df['pred_gbdt'].std():.2f})",
    )
    ax.set_xlabel("Rate per Mile (USD/mile)")
    ax.set_ylabel("Density")
    ax.set_title("Prediction Collapse vs Over-Dispersed Tree Noise")
    ax.legend(loc="upper right", fontsize=8.0)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_error_analysis(
    artifact_dir: str | Path | None = DEFAULT_ARTIFACT_DIR,
    figures_dir: str | Path | None = DEFAULT_FIGURES_DIR,
    threshold: float = MISPRICING_THRESHOLD_USD_PER_MILE,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Run full Week 2 validation error breakdown and optionally export figures."""
    df = load_train(include_post_outcome=False)
    train_df, valid_df = split_train_validation(df, seed=SEED)

    heuristic_model = fit_baseline(train_df)
    art_path = Path(artifact_dir) if artifact_dir is not None else None
    ridge_bundle, gbdt_bundle = _load_or_fit_bundles(train_df, art_path)

    eval_df = valid_df.copy()
    eval_df["pred_heuristic"] = predict_baseline(heuristic_model, valid_df)
    eval_df["pred_gd_ridge"] = ridge_bundle.predict(valid_df)
    eval_df["pred_gbdt"] = gbdt_bundle.predict(valid_df)
    eval_df["err_heuristic"] = eval_df["pred_heuristic"] - eval_df[TARGET]
    eval_df["err_gd_ridge"] = eval_df["pred_gd_ridge"] - eval_df[TARGET]
    eval_df["err_gbdt"] = eval_df["pred_gbdt"] - eval_df[TARGET]
    eval_df["abs_err_heuristic"] = np.abs(eval_df["err_heuristic"])
    eval_df["abs_err_gd_ridge"] = np.abs(eval_df["err_gd_ridge"])
    eval_df["abs_err_gbdt"] = np.abs(eval_df["err_gbdt"])

    eval_df["lane_sparsity_tier"] = _lane_sparsity_tier(train_df, valid_df)
    eval_df["lane_type"] = _lane_type(valid_df)
    eval_df["distance_band"] = _distance_band(valid_df["lane_distance_miles"])
    eval_df["weight_band"] = _weight_band(train_df, valid_df)
    eval_df["lead_time_bucket"] = _lead_time_bucket(valid_df["hours_to_pickup"])
    eval_df["pickup_regime"] = pickup_regime(valid_df)
    eval_df["target_rate_band"] = _target_rate_band(valid_df[TARGET])
    eval_df["origin_market_clean"] = valid_df["origin_market"].fillna("<missing>").astype(str)
    eval_df["destination_market_clean"] = valid_df["destination_market"].fillna("<missing>").astype(str)
    eval_df["shipper_tier_clean"] = valid_df["shipper_tier"].fillna("<missing>").astype(str)

    y_valid = eval_df[TARGET].to_numpy(dtype=np.float64)
    overall = {
        "heuristic_baseline": compute_regression_metrics(y_valid, eval_df["pred_heuristic"], threshold),
        "gd_ridge": compute_regression_metrics(y_valid, eval_df["pred_gd_ridge"], threshold),
        "gbdt": compute_regression_metrics(y_valid, eval_df["pred_gbdt"], threshold),
    }

    slices = {
        "lane_sparsity_tier": slice_comparison_table(
            eval_df,
            eval_df["lane_sparsity_tier"],
            ordered_groups=[
                "core_SE_to_SE",
                "moderate_train_ge_10",
                "sparse_train_1_to_9",
                "unseen_lane_train_0",
                "missing_market",
            ],
            threshold=threshold,
        ),
        "lane_type": slice_comparison_table(
            eval_df,
            eval_df["lane_type"],
            ordered_groups=["same_market", "cross_market", "missing_market"],
            threshold=threshold,
        ),
        "origin_market": slice_comparison_table(eval_df, eval_df["origin_market_clean"], threshold=threshold),
        "destination_market": slice_comparison_table(eval_df, eval_df["destination_market_clean"], threshold=threshold),
        "distance_band": slice_comparison_table(
            eval_df,
            eval_df["distance_band"],
            ordered_groups=["<250 mi", "250-750 mi", "750-1500 mi", "1500-2200 mi", ">=2200 mi", "<missing>"],
            threshold=threshold,
        ),
        "equipment_type": slice_comparison_table(
            eval_df,
            eval_df["equipment_type"],
            ordered_groups=["Dry Van", "Reefer", "Flatbed", "Step Deck", "Intermodal"],
            threshold=threshold,
        ),
        "weight_band": slice_comparison_table(eval_df, eval_df["weight_band"], threshold=threshold),
        "shipper_tier": slice_comparison_table(eval_df, eval_df["shipper_tier_clean"], threshold=threshold),
        "lead_time_bucket": slice_comparison_table(
            eval_df,
            eval_df["lead_time_bucket"],
            ordered_groups=[
                "urgent (<2h)",
                "near_urgent (2-6h)",
                "same_day (6-24h)",
                "short (24-72h)",
                "planned (>=72h)",
                "unknown (NaN)",
            ],
            threshold=threshold,
        ),
        "pickup_regime": slice_comparison_table(
            eval_df,
            eval_df["pickup_regime"],
            ordered_groups=["urgent", "standard", "unknown"],
            threshold=threshold,
        ),
        "target_rate_band": slice_comparison_table(
            eval_df,
            eval_df["target_rate_band"],
            ordered_groups=[
                "low (<$2.50)",
                "core ($2.50-$5.00)",
                "elevated ($5.00-$7.00)",
                "surge (>=$7.00)",
            ],
            threshold=threshold,
        ),
    }

    # Prediction dispersion & head-to-head load win rates
    prediction_dispersion = {
        "actual_valid": {
            "min": float(eval_df[TARGET].min()),
            "max": float(eval_df[TARGET].max()),
            "mean": float(eval_df[TARGET].mean()),
            "std": float(eval_df[TARGET].std()),
        },
        "heuristic_baseline": {
            "min": float(eval_df["pred_heuristic"].min()),
            "max": float(eval_df["pred_heuristic"].max()),
            "mean": float(eval_df["pred_heuristic"].mean()),
            "std": float(eval_df["pred_heuristic"].std()),
        },
        "gd_ridge": {
            "min": float(eval_df["pred_gd_ridge"].min()),
            "max": float(eval_df["pred_gd_ridge"].max()),
            "mean": float(eval_df["pred_gd_ridge"].mean()),
            "std": float(eval_df["pred_gd_ridge"].std()),
        },
        "gbdt": {
            "min": float(eval_df["pred_gbdt"].min()),
            "max": float(eval_df["pred_gbdt"].max()),
            "mean": float(eval_df["pred_gbdt"].mean()),
            "std": float(eval_df["pred_gbdt"].std()),
        },
    }

    head_to_head = {
        "gd_ridge_beats_heuristic_pct": float(
            np.mean(eval_df["abs_err_gd_ridge"] < eval_df["abs_err_heuristic"]) * 100.0
        ),
        "gbdt_beats_heuristic_pct": float(
            np.mean(eval_df["abs_err_gbdt"] < eval_df["abs_err_heuristic"]) * 100.0
        ),
        "gd_ridge_beats_gbdt_pct": float(
            np.mean(eval_df["abs_err_gd_ridge"] < eval_df["abs_err_gbdt"]) * 100.0
        ),
    }

    # Worst-10 validation loads by GD Ridge absolute error (for concrete inspection)
    worst_cols = [
        ID_COL,
        "origin_market",
        "destination_market",
        "equipment_type",
        "hours_to_pickup",
        "lane_distance_miles",
        TARGET,
        "pred_heuristic",
        "pred_gd_ridge",
        "pred_gbdt",
    ]
    worst_df = eval_df.nlargest(10, "abs_err_gd_ridge")[worst_cols]
    worst_loads: list[dict[str, Any]] = []
    for _, row in worst_df.iterrows():
        worst_loads.append({
            col: (None if pd.isna(row[col]) else (float(row[col]) if isinstance(row[col], (int, float, np.floating)) else str(row[col])))
            for col in worst_cols
        })

    # Worst-10 GBDT regression failures relative to GD Ridge (largest |err_gbdt| - |err_ridge|)
    eval_df["gbdt_excess_err"] = eval_df["abs_err_gbdt"] - eval_df["abs_err_gd_ridge"]
    worst_gbdt_overfit = eval_df.nlargest(8, "gbdt_excess_err")[worst_cols + ["gbdt_excess_err"]]
    gbdt_overfit_cases: list[dict[str, Any]] = []
    for _, row in worst_gbdt_overfit.iterrows():
        gbdt_overfit_cases.append({
            col: (None if pd.isna(row[col]) else (float(row[col]) if isinstance(row[col], (int, float, np.floating)) else str(row[col])))
            for col in worst_cols + ["gbdt_excess_err"]
        })

    figure_paths: dict[str, str] = {}
    if generate_plots and figures_dir is not None:
        fig_dir = Path(figures_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        p1 = fig_dir / "w2_01_optimization_and_overfitting.png"
        p2 = fig_dir / "w2_02_model_comparison_and_residuals.png"
        p3 = fig_dir / "w2_03_error_slices_lane_load_leadtime.png"
        p4 = fig_dir / "w2_04_failure_modes_deep_dive.png"

        _plot_optimization_and_overfitting(
            ridge_bundle,
            gbdt_bundle,
            train_df,
            valid_df,
            overall["heuristic_baseline"]["rmse"],
            overall["gd_ridge"]["rmse"],
            p1,
        )
        _plot_model_comparison_and_tails(eval_df, overall, slices["target_rate_band"], p2)
        _plot_three_axis_slices(
            slices["lane_sparsity_tier"],
            slices["equipment_type"],
            slices["lead_time_bucket"],
            p3,
        )
        _plot_failure_modes_deep_dive(eval_df, slices["lead_time_bucket"], gbdt_bundle, p4)

        for key, path in (
            ("optimization_and_overfitting", p1),
            ("model_comparison_and_residuals", p2),
            ("error_slices_lane_load_leadtime", p3),
            ("failure_modes_deep_dive", p4),
        ):
            try:
                figure_paths[key] = str(path.relative_to(REPO_ROOT))
            except ValueError:
                figure_paths[key] = str(path)

    return {
        "n_valid": int(len(valid_df)),
        "overall_metrics": overall,
        "prediction_dispersion": prediction_dispersion,
        "head_to_head_win_rates": head_to_head,
        "slices": slices,
        "worst_10_validation_loads": worst_loads,
        "worst_gbdt_vs_ridge_cases": gbdt_overfit_cases,
        "figure_paths": figure_paths,
    }


def format_error_summary(report: dict[str, Any]) -> str:
    """Format a compact CLI summary of the validation slices."""
    lines = ["=== Week 2 Validation Error Analysis (n=479, USD/mile) ==="]
    for axis_name in ("lane_sparsity_tier", "equipment_type", "lead_time_bucket", "target_rate_band"):
        lines.append(f"\nSlice: {axis_name}")
        lines.append(
            f"  {'Group':<24} {'n':>4} {'Heur MAE':>9} {'Ridge MAE':>9} {'GBDT MAE':>9} "
            f"{'Heur RMSE':>9} {'Ridge RMSE':>10} {'GBDT RMSE':>9}"
        )
        for r in report["slices"][axis_name]:
            lines.append(
                f"  {r['group']:<24} {r['n']:4d} {r['heuristic_mae']:9.3f} {r['gd_ridge_mae']:9.3f} {r['gbdt_mae']:9.3f} "
                f"{r['heuristic_rmse']:9.3f} {r['gd_ridge_rmse']:10.3f} {r['gbdt_rmse']:9.3f}"
            )
    if report["figure_paths"]:
        lines.append("\nGenerated Figures:")
        for k, v in report["figure_paths"].items():
            lines.append(f"  - {k}: {v}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Week 2 error analysis and generate charts.")
    parser.add_argument("--json", action="store_true", help="Emit full JSON report to stdout.")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--no-plots", action="store_true", help="Skip saving PNG figures.")
    args = parser.parse_args(argv)
    report = run_error_analysis(
        artifact_dir=args.artifact_dir,
        figures_dir=args.figures_dir,
        generate_plots=not args.no_plots,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_error_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
