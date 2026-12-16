"""Week 5 edge-case profiling, lead-time verification, OOD stress testing, and fairness auditing.

All functions run strictly on NumPy, Pandas, and the Python standard library
(zero external ML/stats dependencies) and never access the sealed Week 6 holdout.

Modules provided:
1. ``profile_sparse_lanes_and_edge_cases``: Quantifies lane concentration, sparse
   lanes (<10 training loads), thin segments (``Intermodal``, ``Urgent <2h``),
   multi-missing quote profiles, and heteroscedastic error structure on ``train`` OOF.
2. ``verify_lead_time_hypothesis``: Tests whether the lead-time pricing hypothesis
   holds on the corrected dataset via monotonic bucket statistics, cross-family
   ablation (No Lead-Time vs Raw vs Raw + Engineered) with paired Bootstrap 95% CIs,
   plus ``Monday 78%`` (``day_of_week_posted``) and ``Intermodal`` intervention ablations.
3. ``run_robustness_stress_suite``: 5 concrete OOD & market-spike stress tests:
   - Unseen lane & cold-start category injection
   - Progressive feature missingness corruption (verifying zero-fill ban)
   - Extreme numerical OOD tail stability (MLP vs Ridge vs GBDT extrapolation audit)
   - Market spike shocks (+25% Spot surge, +$1.20/mi uniform fuel/capacity shock,
     3x Spot/Intermodal covariate shift) + Online ACI conformal recovery
   - Input jitter Lipschitz stability
4. ``run_fairness_disparity_audit``: Segment-level bias, under/over-pricing rates,
   RMSE parity ratio, 80%/90% interval coverage parity, Bootstrap 95% CIs + 80% MDE,
   and before-vs-after Mondrian mitigation comparison across equipment types
   (highlighting ``Intermodal``), geographic markets, shipper tiers, and lane sparsity.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from src.cv import (
    MISPRICING_THRESHOLD_USD_PER_MILE,
    compute_regression_metrics,
    evaluate_cv,
    extract_numeric_load_id,
    make_expanding_window_splits,
    make_stratified_folds,
    paired_bootstrap_metric_diff,
)
from src.data import ID_COL, QUOTE_TIME_FEATURES, SEED, TARGET, URGENT_HOURS
from src.feature_engineering import EngineeredFeaturePreprocessor, SELECTED_WEEK3_GROUPS
from src.features import QuoteFeaturePreprocessor
from src.models import GradientBoostedTreesRegressor, GradientDescentRidgeRegressor
from src.advanced_models import MLPRegressor
from src.uncertainty import (
    ConformalIntervalCalibrator,
    compute_interval_metrics,
    run_online_aci_simulation,
)


def _sort_chrono(df: pd.DataFrame) -> pd.DataFrame:
    order = np.argsort(extract_numeric_load_id(df[ID_COL]), kind="mergesort")
    return df.iloc[order].reset_index(drop=True)


def _lane_series(df: pd.DataFrame) -> pd.Series:
    orig = df["origin_market"].astype(object).fillna("__MISSING__").astype(str)
    dest = df["destination_market"].astype(object).fillna("__MISSING__").astype(str)
    return orig + "->" + dest


def _bootstrap_mean_ci(
    values: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict[str, float]:
    """Nonparametric bootstrap 95% CI, SE, and 80%-power MDE for a segment mean (e.g. bias)."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "mean": float("nan"),
            "ci_low_95": float("nan"),
            "ci_high_95": float("nan"),
            "boot_se": float("nan"),
            "mde_80_power": float("nan"),
            "ci_excludes_zero": False,
        }
    obs = float(np.mean(arr))
    if n == 1:
        return {
            "mean": obs,
            "ci_low_95": obs,
            "ci_high_95": obs,
            "boot_se": float("nan"),
            "mde_80_power": float("nan"),
            "ci_excludes_zero": False,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, 0.025))
    hi = float(np.quantile(means, 0.975))
    se = float(np.std(means, ddof=1))
    mde80 = float(2.8016 * se)
    return {
        "mean": obs,
        "ci_low_95": lo,
        "ci_high_95": hi,
        "boot_se": se,
        "mde_80_power": mde80,
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _pure_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 3:
        return float("nan")
    sx = pd.Series(x[mask]).rank()
    sy = pd.Series(y[mask]).rank()
    return float(sx.corr(sy))


def profile_sparse_lanes_and_edge_cases(
    train_df: pd.DataFrame,
    oof_pred: np.ndarray,
    *,
    model_label: str = "w4_mlp_tuned",
) -> dict[str, Any]:
    """Profile sparse lanes, thin load types, and heteroscedasticity strictly on train OOF."""
    y = train_df[TARGET].to_numpy(dtype=np.float64)
    pred = np.asarray(oof_pred, dtype=np.float64)
    resid = pred - y
    abs_err = np.abs(resid)

    # 1. Lane sparsity structure (excluding missing-market lanes for true O-D grid count)
    valid_od = train_df["origin_market"].notna() & train_df["destination_market"].notna()
    od_lanes = _lane_series(train_df.loc[valid_od])
    od_counts = od_lanes.value_counts()
    all_lanes = _lane_series(train_df)
    all_counts = all_lanes.map(all_lanes.value_counts())

    n_unique_markets_o = int(train_df["origin_market"].dropna().nunique())
    n_unique_markets_d = int(train_df["destination_market"].dropna().nunique())
    possible_od = n_unique_markets_o * n_unique_markets_d

    lane_tiers: list[dict[str, Any]] = []
    for label, mask in [
        ("Sparse (<10 train loads)", (all_counts < 10).to_numpy()),
        ("Moderate (10-49 loads)", ((all_counts >= 10) & (all_counts < 50)).to_numpy()),
        ("Dense (50-199 loads)", ((all_counts >= 50) & (all_counts < 200)).to_numpy()),
        ("Core (>=200 loads)", (all_counts >= 200).to_numpy()),
    ]:
        if int(np.sum(mask)) > 0:
            m = compute_regression_metrics(y[mask], pred[mask])
            lane_tiers.append(
                {
                    "tier": label,
                    "n_loads": int(np.sum(mask)),
                    "share_pct": float(100.0 * np.mean(mask)),
                    "n_distinct_lanes": int(all_lanes.loc[mask].nunique()),
                    **m,
                }
            )

    # 2. Equipment-type vulnerability profile
    equipment_profile: list[dict[str, Any]] = []
    for eq, idx in sorted(train_df.groupby("equipment_type").groups.items()):
        pos = train_df.index.get_indexer(idx)
        sub = train_df.iloc[pos]
        m = compute_regression_metrics(y[pos], pred[pos])
        equipment_profile.append(
            {
                "equipment_type": str(eq),
                "n": int(len(pos)),
                "share_pct": float(100.0 * len(pos) / len(train_df)),
                "actual_mean": float(np.mean(y[pos])),
                "actual_std": float(np.std(y[pos], ddof=1)),
                "spearman_hours": _pure_spearman(
                    pd.to_numeric(sub["hours_to_pickup"], errors="coerce").to_numpy(),
                    y[pos],
                ),
                "spearman_distance": _pure_spearman(
                    pd.to_numeric(sub["lane_distance_miles"], errors="coerce").to_numpy(),
                    y[pos],
                ),
                **m,
            }
        )

    # 3. Predicted-rate quartile heteroscedasticity audit
    quartiles = pd.qcut(pred, 4)
    heteroscedasticity: list[dict[str, Any]] = []
    for q_idx, (q_label, idx) in enumerate(
        pd.Series(quartiles).groupby(quartiles, observed=False).groups.items(), start=1
    ):
        pos = np.asarray(idx)
        heteroscedasticity.append(
            {
                "quartile": f"Q{q_idx} {q_label}",
                "n": int(len(pos)),
                "pred_mean": float(np.mean(pred[pos])),
                "resid_std": float(np.std(resid[pos], ddof=1)),
                "mae": float(np.mean(abs_err[pos])),
                "p90_abs_err": float(np.quantile(abs_err[pos], 0.90)),
            }
        )
    p90_vals = [h["p90_abs_err"] for h in heteroscedasticity]
    hetero_ratio = float(max(p90_vals) / max(min(p90_vals), 1e-6))

    # 4. High-risk edge segments catalog
    hours = pd.to_numeric(train_df["hours_to_pickup"], errors="coerce").to_numpy(dtype=np.float64)
    quote_cols = [c for c in QUOTE_TIME_FEATURES if c in train_df.columns]
    miss_cnt = train_df[quote_cols].isna().sum(axis=1).to_numpy()
    dist = pd.to_numeric(train_df["lane_distance_miles"], errors="coerce").to_numpy(dtype=np.float64)

    edge_catalog: list[dict[str, Any]] = []
    for name, mask in [
        ("Intermodal equipment", (train_df["equipment_type"] == "Intermodal").to_numpy()),
        ("Urgent (<2h lead time)", (~np.isnan(hours)) & (hours < URGENT_HOURS)),
        ("Spot (<48h lead time)", (~np.isnan(hours)) & (hours < 48.0)),
        ("Missing hours_to_pickup", np.isnan(hours)),
        ("Missing >=2 quote cols", miss_cnt >= 2),
        ("Missing >=3 quote cols", miss_cnt >= 3),
        ("Sparse lanes (<10 loads)", (all_counts < 10).to_numpy()),
        ("Ultra-short haul (<300 mi)", (~np.isnan(dist)) & (dist < 300.0)),
        ("Extreme long haul (>2500 mi)", (~np.isnan(dist)) & (dist > 2500.0)),
    ]:
        cnt = int(np.sum(mask))
        if cnt > 0:
            m = compute_regression_metrics(y[mask], pred[mask])
            edge_catalog.append(
                {
                    "segment": name,
                    "n": cnt,
                    "share_pct": float(100.0 * cnt / len(train_df)),
                    "actual_mean": float(np.mean(y[mask])),
                    **m,
                }
            )

    return {
        "model_profiled": model_label,
        "n_train": int(len(train_df)),
        "lane_coverage": {
            "possible_known_od_pairs": possible_od,
            "observed_known_od_pairs": int(len(od_counts)),
            "unseen_known_od_pairs": int(possible_od - len(od_counts)),
            "top_lane_name": str(od_counts.index[0]),
            "top_lane_count": int(od_counts.iloc[0]),
            "top_lane_share_pct": float(100.0 * od_counts.iloc[0] / len(od_lanes)),
            "n_sparse_od_lanes_lt10": int(np.sum(od_counts < 10)),
            "min_observed_od_count": int(od_counts.min()),
        },
        "lane_volume_tiers": lane_tiers,
        "equipment_profile": equipment_profile,
        "heteroscedasticity_by_pred_quartile": heteroscedasticity,
        "heteroscedasticity_p90_ratio": hetero_ratio,
        "edge_segment_catalog": edge_catalog,
    }


def verify_lead_time_hypothesis(
    train_df: pd.DataFrame,
    *,
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Verify the lead-time pricing hypothesis + Monday-78% & Intermodal ablations on train CV."""
    y = train_df[TARGET].to_numpy(dtype=np.float64)
    h = pd.to_numeric(train_df["hours_to_pickup"], errors="coerce").to_numpy(dtype=np.float64)
    exp0 = make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=0)
    strat5 = make_stratified_folds(train_df, n_splits=5, seed=seed)

    # 1. Monotonic empirical lead-time rate profile (proving cliff + zero-fill hazard)
    bucket_defs = [
        ("<2h (Urgent)", (~np.isnan(h)) & (h < 2.0)),
        ("2-12h (Tight)", (~np.isnan(h)) & (h >= 2.0) & (h < 12.0)),
        ("12-24h (Short)", (~np.isnan(h)) & (h >= 12.0) & (h < 24.0)),
        ("24-48h (Spot)", (~np.isnan(h)) & (h >= 24.0) & (h < 48.0)),
        ("48-120h (Standard)", (~np.isnan(h)) & (h >= 48.0) & (h < 120.0)),
        (">=120h (Advance)", (~np.isnan(h)) & (h >= 120.0)),
        ("Missing hours_to_pickup", np.isnan(h)),
    ]
    bucket_stats: list[dict[str, Any]] = []
    for label, mask in bucket_defs:
        vals = y[mask]
        bucket_stats.append(
            {
                "bucket": label,
                "n": int(vals.size),
                "mean_rate": float(np.mean(vals)) if vals.size else float("nan"),
                "median_rate": float(np.median(vals)) if vals.size else float("nan"),
                "std_rate": float(np.std(vals, ddof=1)) if vals.size > 1 else float("nan"),
                "p90_rate": float(np.quantile(vals, 0.90)) if vals.size else float("nan"),
            }
        )

    # Helper to collect Exp-CV0 OOF predictions cleanly
    def _eval_and_oof(fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        res = evaluate_cv(train_df, exp0, fn)
        oof = np.full(len(train_df), np.nan, dtype=np.float64)
        for sp in exp0:
            t_fold = train_df.iloc[sp.train_idx].reset_index(drop=True)
            v_fold = train_df.iloc[sp.valid_idx].reset_index(drop=True)
            oof[sp.valid_idx] = fn(t_fold, v_fold)
        mask = ~np.isnan(oof)
        return res, y[mask], oof[mask]

    no_lt_cols = [c for c in QUOTE_TIME_FEATURES if c != "hours_to_pickup"]
    no_dow_cols = [c for c in QUOTE_TIME_FEATURES if c != "day_of_week_posted"]

    def _make_ridge_fn(features: list[str] | None, groups: tuple[str, ...] | None, l2: float = 0.1):
        def _fn(t: pd.DataFrame, v: pd.DataFrame) -> np.ndarray:
            yt = t[TARGET].to_numpy(dtype=np.float64)
            if groups is None:
                p = QuoteFeaturePreprocessor(features=features or list(QUOTE_TIME_FEATURES))
                Xt = p.fit_transform(t)
            else:
                p = EngineeredFeaturePreprocessor(
                    features=features or list(QUOTE_TIME_FEATURES),
                    feature_groups=groups,
                )
                Xt = p.fit_transform(t, yt)
            Xv = p.transform(v)
            m = GradientDescentRidgeRegressor(l2_reg=l2, learning_rate=0.05, max_iter=5000).fit(Xt, yt)
            return m.predict(Xv)
        return _fn

    def _make_mlp_fn(features: list[str] | None, groups: tuple[str, ...] | None):
        def _fn(t: pd.DataFrame, v: pd.DataFrame) -> np.ndarray:
            tc = _sort_chrono(t)
            yt = tc[TARGET].to_numpy(dtype=np.float64)
            if groups is None:
                p = QuoteFeaturePreprocessor(features=features or list(QUOTE_TIME_FEATURES))
                Xt = p.fit_transform(tc)
            else:
                p = EngineeredFeaturePreprocessor(
                    features=features or list(QUOTE_TIME_FEATURES),
                    feature_groups=groups,
                )
                Xt = p.fit_transform(tc, yt)
            Xv = p.transform(v)
            m = MLPRegressor(
                hidden_dims=(16,),
                activation="silu",
                loss="mse",
                learning_rate=0.005,
                weight_decay=0.50,
                dropout=0.2,
                use_skip=False,
                batch_size=128,
                max_epochs=120,
                early_stopping_patience=15,
                val_fraction=0.15,
                cosine_lr=True,
                max_grad_norm=5.0,
                seed=seed,
            ).fit(Xt, yt)
            return m.predict(Xv)
        return _fn

    def _make_gbdt_fn(features: list[str] | None, groups: tuple[str, ...] | None):
        def _fn(t: pd.DataFrame, v: pd.DataFrame) -> np.ndarray:
            yt = t[TARGET].to_numpy(dtype=np.float64)
            if groups is None:
                p = QuoteFeaturePreprocessor(features=features or list(QUOTE_TIME_FEATURES))
                Xt = p.fit_transform(t)
            else:
                p = EngineeredFeaturePreprocessor(
                    features=features or list(QUOTE_TIME_FEATURES),
                    feature_groups=groups,
                )
                Xt = p.fit_transform(t, yt)
            Xv = p.transform(v)
            m = GradientBoostedTreesRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                min_samples_split=20,
                min_samples_leaf=10,
                reg_lambda=1.0,
            ).fit(Xt, yt)
            return m.predict(Xv)
        return _fn

    ablation_specs = [
        ("ridge_l2_01_no_lt", "Ridge (l2=0.1) — No Lead-Time", _make_ridge_fn(no_lt_cols, None, 0.1)),
        ("ridge_l2_01_raw_lt", "Ridge (l2=0.1) — Raw Lead-Time Only", _make_ridge_fn(None, None, 0.1)),
        ("ridge_l2_01_eng_lt", "Ridge (l2=0.1) — Raw + Eng. Lead-Time", _make_ridge_fn(None, ("lead_time",), 0.1)),
        ("ridge_l2_01_w3_full", "Ridge (l2=0.1) — W3 [lead_time + quote_quality]", _make_ridge_fn(None, SELECTED_WEEK3_GROUPS, 0.1)),
        ("ridge_l2_01_no_dow", "Ridge (l2=0.1) — W3 Drop day_of_week (Mon 78%)", _make_ridge_fn(no_dow_cols, SELECTED_WEEK3_GROUPS, 0.1)),
        ("mlp_w4_no_lt", "W4 MLP — No Lead-Time", _make_mlp_fn(no_lt_cols, None)),
        ("mlp_w4_raw_lt", "W4 MLP — Raw Lead-Time Only", _make_mlp_fn(None, None)),
        ("mlp_w4_w3_full", "W4 MLP — W3 [lead_time + quote_quality]", _make_mlp_fn(None, SELECTED_WEEK3_GROUPS)),
        ("mlp_w4_no_dow", "W4 MLP — W3 Drop day_of_week (Mon 78%)", _make_mlp_fn(no_dow_cols, SELECTED_WEEK3_GROUPS)),
        ("gbdt_d3_no_lt", "GBDT (d=3, n=100) — No Lead-Time", _make_gbdt_fn(no_lt_cols, None)),
        ("gbdt_d3_raw_lt", "GBDT (d=3, n=100) — Raw Lead-Time Only", _make_gbdt_fn(None, None)),
        ("gbdt_d3_w3_full", "GBDT (d=3, n=100) — W3 [lead_time + quote_quality]", _make_gbdt_fn(None, SELECTED_WEEK3_GROUPS)),
    ]

    ablation_results: dict[str, Any] = {}
    oof_preds: dict[str, np.ndarray] = {}
    y_oof_ref: np.ndarray | None = None
    for key, label, fn in ablation_specs:
        res, y_oof, pred_oof = _eval_and_oof(fn)
        y_oof_ref = y_oof
        oof_preds[key] = pred_oof
        ablation_results[key] = {
            "label": label,
            "exp_cv0_rmse": float(res["fold_summary"]["rmse"]["mean"]),
            "exp_cv0_rmse_std": float(res["fold_summary"]["rmse"]["std"]),
            "exp_cv0_mae": float(res["fold_summary"]["mae"]["mean"]),
            "exp_cv0_r2": float(res["fold_summary"]["r2"]["mean"]),
            "pooled_oof_p90": float(res["pooled_oof_metrics"]["p90_abs_err"]),
        }

    assert y_oof_ref is not None
    bootstrap_tests = {
        "ridge_raw_vs_no_lt": paired_bootstrap_metric_diff(y_oof_ref, oof_preds["ridge_l2_01_no_lt"], oof_preds["ridge_l2_01_raw_lt"], metric="rmse", n_boot=n_boot, seed=seed),
        "ridge_eng_vs_raw_lt": paired_bootstrap_metric_diff(y_oof_ref, oof_preds["ridge_l2_01_raw_lt"], oof_preds["ridge_l2_01_eng_lt"], metric="rmse", n_boot=n_boot, seed=seed),
        "ridge_no_dow_vs_w3": paired_bootstrap_metric_diff(y_oof_ref, oof_preds["ridge_l2_01_w3_full"], oof_preds["ridge_l2_01_no_dow"], metric="rmse", n_boot=n_boot, seed=seed),
        "mlp_raw_vs_no_lt": paired_bootstrap_metric_diff(y_oof_ref, oof_preds["mlp_w4_no_lt"], oof_preds["mlp_w4_raw_lt"], metric="rmse", n_boot=n_boot, seed=seed),
        "mlp_eng_vs_raw_lt": paired_bootstrap_metric_diff(y_oof_ref, oof_preds["mlp_w4_raw_lt"], oof_preds["mlp_w4_w3_full"], metric="rmse", n_boot=n_boot, seed=seed),
        "mlp_no_dow_vs_w3": paired_bootstrap_metric_diff(y_oof_ref, oof_preds["mlp_w4_w3_full"], oof_preds["mlp_w4_no_dow"], metric="rmse", n_boot=n_boot, seed=seed),
        "gbdt_raw_vs_no_lt": paired_bootstrap_metric_diff(y_oof_ref, oof_preds["gbdt_d3_no_lt"], oof_preds["gbdt_d3_raw_lt"], metric="rmse", n_boot=n_boot, seed=seed),
        "gbdt_eng_vs_raw_lt": paired_bootstrap_metric_diff(y_oof_ref, oof_preds["gbdt_d3_raw_lt"], oof_preds["gbdt_d3_w3_full"], metric="rmse", n_boot=n_boot, seed=seed),
        "recal_ridge_vs_w4_mlp": paired_bootstrap_metric_diff(y_oof_ref, oof_preds["mlp_w4_w3_full"], oof_preds["ridge_l2_01_w3_full"], metric="rmse", n_boot=n_boot, seed=seed),
    }

    # 2. Week 4 Code Review #4: Intermodal targeted intervention ablation on 5-Fold Strat OOF (all 90 Intermodal rows)
    im_mask = (train_df["equipment_type"] == "Intermodal").to_numpy()
    intermodal_interventions: dict[str, Any] = {}
    for mode_key, mode_label in [
        ("base_ridge_l2_01", "Baseline Recalibrated Ridge (l2=0.1, 47 feat)"),
        ("intermodal_interactions", "Ridge + Intermodal x (log1p_hours, distance) + hours x dist"),
        ("intermodal_submodel", "Dedicated Regularized Intermodal Ridge Sub-Model (l2=1.0)"),
    ]:
        oof_s = np.zeros(len(train_df), dtype=np.float64)
        for sp in strat5:
            t_f = train_df.iloc[sp.train_idx].reset_index(drop=True)
            v_f = train_df.iloc[sp.valid_idx].reset_index(drop=True)
            yt_f = t_f[TARGET].to_numpy(dtype=np.float64)
            prep = EngineeredFeaturePreprocessor(feature_groups=SELECTED_WEEK3_GROUPS)
            Xt_f = prep.fit_transform(t_f, yt_f)
            Xv_f = prep.transform(v_f)
            if mode_key == "base_ridge_l2_01":
                est = GradientDescentRidgeRegressor(l2_reg=0.1, learning_rate=0.05, max_iter=5000).fit(Xt_f, yt_f)
                oof_s[sp.valid_idx] = est.predict(Xv_f)
            elif mode_key == "intermodal_interactions":
                fn = prep.feature_names_
                i_im = fn.index("equipment_type=Intermodal")
                i_lh = fn.index("eng__log1p_hours_to_pickup")
                i_d = fn.index("lane_distance_miles")
                def _aug(X: np.ndarray) -> np.ndarray:
                    return np.column_stack([X, X[:, i_im] * X[:, i_lh], X[:, i_im] * X[:, i_d], X[:, i_lh] * X[:, i_d]])
                est = GradientDescentRidgeRegressor(l2_reg=0.1, learning_rate=0.05, max_iter=5000).fit(_aug(Xt_f), yt_f)
                oof_s[sp.valid_idx] = est.predict(_aug(Xv_f))
            else:
                est_all = GradientDescentRidgeRegressor(l2_reg=0.1, learning_rate=0.05, max_iter=5000).fit(Xt_f, yt_f)
                pred_v = est_all.predict(Xv_f)
                t_im = (t_f["equipment_type"] == "Intermodal").to_numpy()
                v_im = (v_f["equipment_type"] == "Intermodal").to_numpy()
                if np.any(v_im) and np.sum(t_im) >= 10:
                    est_im = GradientDescentRidgeRegressor(l2_reg=1.0, learning_rate=0.05, max_iter=5000).fit(Xt_f[t_im], yt_f[t_im])
                    pred_v[v_im] = est_im.predict(Xv_f[v_im])
                oof_s[sp.valid_idx] = pred_v
        intermodal_interventions[mode_key] = {
            "label": mode_label,
            "overall_strat5_oof": compute_regression_metrics(y, oof_s),
            "intermodal_strat5_oof": compute_regression_metrics(y[im_mask], oof_s[im_mask]),
            "n_intermodal": int(np.sum(im_mask)),
        }

    # 3. Engineered lead-time linear weights on full train (l2=0.1)
    full_prep = EngineeredFeaturePreprocessor(feature_groups=SELECTED_WEEK3_GROUPS)
    X_full = full_prep.fit_transform(train_df, y)
    ridge_full = GradientDescentRidgeRegressor(l2_reg=0.1, learning_rate=0.05, max_iter=5000).fit(X_full, y)
    lt_weights = {
        name: float(w)
        for name, w in zip(full_prep.feature_names_, ridge_full.weights_)
        if name.startswith("hours_to_pickup") or name.startswith("eng__")
    }

    return {
        "spearman_hours_to_pickup_train": _pure_spearman(h, y),
        "spearman_lane_distance_train": _pure_spearman(
            pd.to_numeric(train_df["lane_distance_miles"], errors="coerce").to_numpy(dtype=np.float64), y
        ),
        "lead_time_bucket_profile": bucket_stats,
        "cross_family_ablations_exp_cv0": ablation_results,
        "bootstrap_tests_exp_cv0": bootstrap_tests,
        "intermodal_intervention_ablation_strat5": intermodal_interventions,
        "recalibrated_ridge_lead_time_weights": lt_weights,
    }


def run_robustness_stress_suite(
    valid_df: pd.DataFrame,
    models: dict[str, Callable[[pd.DataFrame], np.ndarray]],
    primary_model_key: str,
    calibrator_mondrian: ConformalIntervalCalibrator,
    calibrator_global: ConformalIntervalCalibrator,
    train_oof_norm_scores: np.ndarray,
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    """Execute 5 OOD, missingness, extrapolation, jitter, and market-spike stress scenarios."""
    y_valid = valid_df[TARGET].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    primary_pred_fn = models[primary_model_key]
    base_pred = primary_pred_fn(valid_df)
    base_metrics = compute_regression_metrics(y_valid, base_pred)
    base_lo90, base_hi90, _ = calibrator_mondrian.predict_interval(valid_df, base_pred, alpha=0.10)
    base_int90 = compute_interval_metrics(y_valid, base_pred, base_lo90, base_hi90, alpha=0.10)

    # --- Scenario 1: Unseen Lanes & Cold-Start Categories ---
    unseen_df = valid_df.copy()
    unseen_df["origin_market"] = "Alaska_Unseen"
    unseen_df["destination_market"] = "Canada_East_Unseen"
    unseen_df["shipper_tier"] = "Enterprise_Platinum_Unseen"
    unseen_cat_df = unseen_df.copy()
    unseen_cat_df["equipment_type"] = "Tanker_Unseen"

    unseen_results: dict[str, Any] = {}
    for label, test_df in [
        ("unseen_lane_and_shipper", unseen_df),
        ("all_categoricals_unseen", unseen_cat_df),
    ]:
        per_model: dict[str, Any] = {}
        for mkey, pfn in models.items():
            p_clean = pfn(valid_df)
            p_ood = pfn(test_df)
            per_model[mkey] = {
                "all_finite": bool(np.all(np.isfinite(p_ood))),
                "mean_abs_shift": float(np.mean(np.abs(p_ood - p_clean))),
                "max_abs_shift": float(np.max(np.abs(p_ood - p_clean))),
                "rmse_on_valid_target": compute_regression_metrics(y_valid, p_ood)["rmse"],
            }
        # Primary interval check on unseen lane
        p_pri = primary_pred_fn(test_df)
        lo_u, hi_u, _ = calibrator_mondrian.predict_interval(test_df, p_pri, alpha=0.10)
        unseen_results[label] = {
            "per_model": per_model,
            "primary_interval90": compute_interval_metrics(y_valid, p_pri, lo_u, hi_u, alpha=0.10),
        }

    # --- Scenario 2: Progressive Feature Missingness Corruption (Zero-Fill Guard Check) ---
    missingness_scenarios: list[dict[str, Any]] = []
    corr_defs = [
        ("Baseline (observed missingness)", []),
        ("Drop hours_to_pickup (100% NaN)", ["hours_to_pickup"]),
        ("Drop lane_distance_miles (100% NaN)", ["lane_distance_miles"]),
        ("Drop origin + destination markets", ["origin_market", "destination_market"]),
        ("Drop hours + distance (dual core missing)", ["hours_to_pickup", "lane_distance_miles"]),
        ("Drop 4 quote cols (hours+dist+markets)", ["hours_to_pickup", "lane_distance_miles", "origin_market", "destination_market"]),
    ]
    for label, drop_cols in corr_defs:
        df_c = valid_df.copy()
        for col in drop_cols:
            df_c[col] = np.nan
        p_c = primary_pred_fn(df_c)
        rm = compute_regression_metrics(y_valid, p_c)
        lo_c, hi_c, _ = calibrator_mondrian.predict_interval(df_c, p_c, alpha=0.10)
        im_m = compute_interval_metrics(y_valid, p_c, lo_c, hi_c, alpha=0.10)
        lo_g, hi_g, _ = calibrator_global.predict_interval(df_c, p_c, alpha=0.10)
        im_g = compute_interval_metrics(y_valid, p_c, lo_g, hi_g, alpha=0.10)
        missingness_scenarios.append(
            {
                "scenario": label,
                "n_cols_dropped": len(drop_cols),
                "rmse": rm["rmse"],
                "rmse_delta_vs_base": float(rm["rmse"] - base_metrics["rmse"]),
                "mae": rm["mae"],
                "r2": rm["r2"],
                "pred_mean": float(np.mean(p_c)),
                "mondrian_cov90": im_m["empirical_coverage"],
                "mondrian_width90": im_m["mean_width"],
                "global_cov90": im_g["empirical_coverage"],
                "global_width90": im_g["mean_width"],
            }
        )

    # Explicit zero-fill hazard verification on rows with valid hours >= 120h (Advance):
    # If hours_to_pickup becomes NaN, prediction must move toward Standard (~$4.1), NOT spike to Urgent (~$7.0)!
    adv_rows = valid_df.loc[valid_df["hours_to_pickup"] >= 120.0].copy()
    adv_nan = adv_rows.copy()
    adv_nan["hours_to_pickup"] = np.nan
    adv_zero = adv_rows.copy()
    adv_zero["hours_to_pickup"] = 0.0
    p_adv_orig = primary_pred_fn(adv_rows)
    p_adv_nan = primary_pred_fn(adv_nan)
    p_adv_zero = primary_pred_fn(adv_zero)
    zero_fill_guard_audit = {
        "n_advance_rows": int(len(adv_rows)),
        "mean_pred_original_advance": float(np.mean(p_adv_orig)),
        "mean_pred_when_hours_nan": float(np.mean(p_adv_nan)),
        "mean_pred_if_zero_filled": float(np.mean(p_adv_zero)),
        "avoided_spurious_spike_usd": float(np.mean(p_adv_zero) - np.mean(p_adv_nan)),
        "guard_verified": bool(np.mean(p_adv_nan) < np.mean(p_adv_zero) - 1.5),
    }

    # --- Scenario 3: Extreme Numerical OOD Tails (Extrapolation Safety Audit across Models!) ---
    # Construct canonical synthetic OOD probe loads grounded in a typical Southeast Dry Van Enterprise load
    template = pd.DataFrame(
        [
            {
                "load_id": "OOD_001",
                "origin_market": "Southeast",
                "destination_market": "Southeast",
                "equipment_type": "Dry Van",
                "load_weight_lbs": 30000.0,
                "lane_distance_miles": 1400.0,
                "hours_to_pickup": 72.0,
                "day_of_week_posted": "Monday",
                "shipper_tier": "Enterprise",
            }
        ]
    )
    ood_probes = [
        ("Nominal Standard Load", {}),
        ("Extreme Urgent (0.1h)", {"hours_to_pickup": 0.1}),
        ("Extreme Advance (1,000h)", {"hours_to_pickup": 1000.0}),
        ("Ultra-Short Haul (10 mi)", {"lane_distance_miles": 10.0}),
        ("Transcontinental OOD (6,000 mi)", {"lane_distance_miles": 6000.0}),
        ("Extreme Overweight (120,000 lbs)", {"load_weight_lbs": 120000.0}),
        ("Corrupted Negative Hours (-10h)", {"hours_to_pickup": -10.0}),
        ("Joint Worst-Case OOD (0.1h, 10mi, Intermodal)", {"hours_to_pickup": 0.1, "lane_distance_miles": 10.0, "equipment_type": "Intermodal"}),
    ]
    extreme_tail_rows: list[dict[str, Any]] = []
    for label, overrides in ood_probes:
        probe_df = template.copy()
        for k, val in overrides.items():
            probe_df[k] = val
        row_out: dict[str, Any] = {"probe": label, "predictions": {}}
        for mkey, pfn in models.items():
            val_p = float(pfn(probe_df)[0])
            row_out["predictions"][mkey] = {
                "pred": val_p,
                "is_finite": bool(np.isfinite(val_p)),
                "is_physically_plausible_0_to_20": bool(0.0 <= val_p <= 20.0),
            }
        pri_p = primary_pred_fn(probe_df)
        lo_p, hi_p, _ = calibrator_mondrian.predict_interval(probe_df, pri_p, alpha=0.10)
        row_out["primary_interval90"] = [float(lo_p[0]), float(hi_p[0])]
        row_out["primary_width90"] = float(hi_p[0] - lo_p[0])
        extreme_tail_rows.append(row_out)

    # --- Scenario 4: Market Spike & Covariate Shift + Online ACI Recovery ---
    # Sort valid chronologically by numeric load_id to simulate a realistic temporal stream
    valid_chrono = _sort_chrono(valid_df)
    y_vc = valid_chrono[TARGET].to_numpy(dtype=np.float64)
    p_vc = primary_pred_fn(valid_chrono)
    assert calibrator_mondrian.scale_estimator_ is not None
    scales_vc = calibrator_mondrian.scale_estimator_.predict_scale(valid_chrono, p_vc)
    h_vc = pd.to_numeric(valid_chrono["hours_to_pickup"], errors="coerce").to_numpy(dtype=np.float64)

    # Shock A: +25% Spot-market surge on loads with hours_to_pickup < 48h
    y_shock_spot = np.where((~np.isnan(h_vc)) & (h_vc < 48.0), y_vc * 1.25, y_vc)
    # Shock B: +$1.20/mi uniform fuel/capacity shock starting immediately (regime shift)
    y_shock_fuel = y_vc + 1.20
    # Shock C: Covariate shift (3x upsampling of Spot <48h and Intermodal loads, NO concept drift)
    is_hi_risk = (valid_df["equipment_type"] == "Intermodal").to_numpy() | (
        (~valid_df["hours_to_pickup"].isna()) & (valid_df["hours_to_pickup"] < 48.0)
    ).to_numpy()
    weights = np.where(is_hi_risk, 3.0, 1.0)
    weights = weights / np.sum(weights)
    shift_idx = rng.choice(len(valid_df), size=len(valid_df), replace=True, p=weights)
    df_cov_shift = valid_df.iloc[shift_idx].reset_index(drop=True)
    y_cov_shift = df_cov_shift[TARGET].to_numpy(dtype=np.float64)
    p_cov_shift = primary_pred_fn(df_cov_shift)
    lo_cs_m, hi_cs_m, _ = calibrator_mondrian.predict_interval(df_cov_shift, p_cov_shift, alpha=0.10)
    lo_cs_g, hi_cs_g, _ = calibrator_global.predict_interval(df_cov_shift, p_cov_shift, alpha=0.10)

    aci_spot = run_online_aci_simulation(
        train_oof_norm_scores, y_shock_spot, p_vc, scales_vc, alpha=0.10, gamma=0.05, window=120
    )
    aci_fuel = run_online_aci_simulation(
        train_oof_norm_scores, y_shock_fuel, p_vc, scales_vc, alpha=0.10, gamma=0.05, window=120
    )
    market_spike_results = {
        "shock_a_spot_plus_25pct": {
            "description": "Multiplicative +25% spot rate spike on loads with hours_to_pickup < 48h",
            "point_rmse": compute_regression_metrics(y_shock_spot, p_vc)["rmse"],
            "point_bias": compute_regression_metrics(y_shock_spot, p_vc)["bias"],
            "static_cov90": aci_spot["static_metrics"]["empirical_coverage"],
            "static_width90": aci_spot["static_metrics"]["mean_width"],
            "aci_overall_cov90": aci_spot["aci_metrics"]["empirical_coverage"],
            "aci_late_cov90": aci_spot["aci_late_coverage"],
            "aci_width90": aci_spot["aci_metrics"]["mean_width"],
            "aci_trajectory": aci_spot,
        },
        "shock_b_uniform_plus_1_20_usd": {
            "description": "Uniform +$1.20/mile fuel & capacity shock across all loads",
            "point_rmse": compute_regression_metrics(y_shock_fuel, p_vc)["rmse"],
            "point_bias": compute_regression_metrics(y_shock_fuel, p_vc)["bias"],
            "static_cov90": aci_fuel["static_metrics"]["empirical_coverage"],
            "static_width90": aci_fuel["static_metrics"]["mean_width"],
            "aci_overall_cov90": aci_fuel["aci_metrics"]["empirical_coverage"],
            "aci_late_cov90": aci_fuel["aci_late_coverage"],
            "aci_width90": aci_fuel["aci_metrics"]["mean_width"],
            "aci_trajectory": aci_fuel,
        },
        "shock_c_covariate_shift_3x_spot_intermodal": {
            "description": "3x volume mix shift toward Spot (<48h) and Intermodal loads (no concept drift)",
            "high_risk_share_before_pct": float(100.0 * np.mean(is_hi_risk)),
            "high_risk_share_after_pct": float(100.0 * np.mean(is_hi_risk[shift_idx])),
            "point_rmse": compute_regression_metrics(y_cov_shift, p_cov_shift)["rmse"],
            "global_conformal_cov90": compute_interval_metrics(y_cov_shift, p_cov_shift, lo_cs_g, hi_cs_g, alpha=0.10)["empirical_coverage"],
            "global_conformal_width90": compute_interval_metrics(y_cov_shift, p_cov_shift, lo_cs_g, hi_cs_g, alpha=0.10)["mean_width"],
            "mondrian_adaptive_cov90": compute_interval_metrics(y_cov_shift, p_cov_shift, lo_cs_m, hi_cs_m, alpha=0.10)["empirical_coverage"],
            "mondrian_adaptive_width90": compute_interval_metrics(y_cov_shift, p_cov_shift, lo_cs_m, hi_cs_m, alpha=0.10)["mean_width"],
        },
    }

    # --- Scenario 5: Realistic Quote-Input Jitter (Lipschitz Stability) ---
    jitter_df = valid_df.copy()
    w_mask = jitter_df["load_weight_lbs"].notna()
    d_mask = jitter_df["lane_distance_miles"].notna()
    h_mask = jitter_df["hours_to_pickup"].notna()
    jitter_df.loc[w_mask, "load_weight_lbs"] = jitter_df.loc[w_mask, "load_weight_lbs"] * rng.uniform(0.95, 1.05, size=int(w_mask.sum()))
    jitter_df.loc[d_mask, "lane_distance_miles"] = jitter_df.loc[d_mask, "lane_distance_miles"] * rng.uniform(0.95, 1.05, size=int(d_mask.sum()))
    jitter_df.loc[h_mask, "hours_to_pickup"] = np.maximum(0.25, jitter_df.loc[h_mask, "hours_to_pickup"] + rng.uniform(-1.0, 1.0, size=int(h_mask.sum())))

    jitter_results: dict[str, Any] = {}
    for mkey, pfn in models.items():
        p0 = pfn(valid_df)
        pj = pfn(jitter_df)
        diff = np.abs(pj - p0)
        jitter_results[mkey] = {
            "mean_abs_delta": float(np.mean(diff)),
            "p95_abs_delta": float(np.quantile(diff, 0.95)),
            "max_abs_delta": float(np.max(diff)),
            "rmse_after_jitter": compute_regression_metrics(y_valid, pj)["rmse"],
        }

    return {
        "primary_model": primary_model_key,
        "baseline_valid_rmse": base_metrics["rmse"],
        "baseline_valid_cov90": base_int90["empirical_coverage"],
        "baseline_valid_width90": base_int90["mean_width"],
        "scenario_1_unseen_categories": unseen_results,
        "scenario_2_progressive_missingness": missingness_scenarios,
        "zero_fill_guard_verification": zero_fill_guard_audit,
        "scenario_3_extreme_ood_tails": extreme_tail_rows,
        "scenario_4_market_spikes": market_spike_results,
        "scenario_5_input_jitter_stability": jitter_results,
    }


def run_fairness_disparity_audit(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    intervals_by_method: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    *,
    train_lane_counts: dict[str, int],
    split_name: str = "train_strat5_oof",
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute segment-level pricing fairness, bias CIs, MDE, and interval coverage parity.

    Evaluates four business/fairness dimensions:
      1. ``equipment_type`` (carrier segment — spotlight on ``Intermodal``)
      2. ``origin_market`` (geographic pickup region)
      3. ``destination_market`` (geographic delivery region)
      4. ``shipper_tier`` (SMB / Trial vs Enterprise equity)
      5. ``lane_sparsity`` (Sparse <10 vs Dense/Core lanes)
    """
    y = df[TARGET].to_numpy(dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    resid = yp - y
    overall_reg = compute_regression_metrics(y, yp)

    lanes = _lane_series(df)
    lane_cnt = np.array([train_lane_counts.get(str(k), 0) for k in lanes], dtype=np.int64)
    lane_tier = np.where(
        lane_cnt < 10,
        "Sparse (<10)",
        np.where(lane_cnt < 50, "Moderate (10-49)", np.where(lane_cnt < 200, "Dense (50-199)", "Core (>=200)")),
    )

    dimensions: dict[str, np.ndarray] = {
        "equipment_type": df["equipment_type"].astype(object).fillna("__MISSING__").astype(str).to_numpy(),
        "origin_market": df["origin_market"].astype(object).fillna("__MISSING__").astype(str).to_numpy(),
        "destination_market": df["destination_market"].astype(object).fillna("__MISSING__").astype(str).to_numpy(),
        "shipper_tier": df["shipper_tier"].astype(object).fillna("__MISSING__").astype(str).to_numpy(),
        "lane_sparsity": lane_tier,
    }

    dim_reports: dict[str, Any] = {}
    for d_idx, (dim_name, group_arr) in enumerate(dimensions.items()):
        groups_out: list[dict[str, Any]] = []
        unique_groups = sorted(set(str(g) for g in group_arr))
        for g_idx, g_val in enumerate(unique_groups):
            mask = group_arr == g_val
            n_g = int(np.sum(mask))
            if n_g == 0:
                continue
            rm = compute_regression_metrics(y[mask], yp[mask])
            bias_boot = _bootstrap_mean_ci(resid[mask], n_boot=n_boot, seed=seed + 100 * d_idx + g_idx)

            # Under-pricing hurts carrier acceptance (pred < actual - $1); over-pricing hurts shipper (pred > actual + $1)
            under_pct = float(100.0 * np.mean(resid[mask] < -MISPRICING_THRESHOLD_USD_PER_MILE))
            over_pct = float(100.0 * np.mean(resid[mask] > MISPRICING_THRESHOLD_USD_PER_MILE))

            cov_summary: dict[str, Any] = {}
            for meth_name, alpha_map in intervals_by_method.items():
                cov_summary[meth_name] = {}
                for akey, (lo, hi) in alpha_map.items():
                    im = compute_interval_metrics(
                        y[mask], yp[mask], lo[mask], hi[mask], alpha=float(akey)
                    )
                    cov_summary[meth_name][akey] = {
                        "empirical_coverage": im["empirical_coverage"],
                        "coverage_gap": im["coverage_gap"],
                        "mean_width": im["mean_width"],
                        "winkler_score": im["winkler_score"],
                    }

            groups_out.append(
                {
                    "group": g_val,
                    "n": n_g,
                    "share_pct": float(100.0 * n_g / len(y)),
                    "actual_mean": float(np.mean(y[mask])),
                    "pred_mean": float(np.mean(yp[mask])),
                    "rmse": rm["rmse"],
                    "mae": rm["mae"],
                    "p90_abs_err": rm["p90_abs_err"],
                    "r2": rm["r2"],
                    "rmse_parity_ratio": float(rm["rmse"] / max(overall_reg["rmse"], 1e-6)),
                    "signed_bias": rm["bias"],
                    "bias_ci_95": [bias_boot["ci_low_95"], bias_boot["ci_high_95"]],
                    "bias_mde_80": bias_boot["mde_80_power"],
                    "bias_statistically_nonzero": bias_boot["ci_excludes_zero"],
                    "under_pricing_gt1_pct": under_pct,
                    "over_pricing_gt1_pct": over_pct,
                    "underpowered_flag": bool(n_g < 30),
                    "intervals": cov_summary,
                }
            )

        # Summary disparity metrics across non-missing known groups with n >= 10
        known = [g for g in groups_out if g["group"] != "__MISSING__" and g["n"] >= 10]
        if known:
            max_rmse_ratio = max(g["rmse_parity_ratio"] for g in known)
            min_rmse_ratio = min(g["rmse_parity_ratio"] for g in known)
            max_abs_bias = max(abs(g["signed_bias"]) for g in known)
            worst_rmse_group = max(known, key=lambda g: g["rmse"])["group"]
            worst_bias_group = max(known, key=lambda g: abs(g["signed_bias"]))["group"]
            cov90_disparity = {}
            for meth_name in intervals_by_method:
                covs = [g["intervals"][meth_name]["0.10"]["empirical_coverage"] for g in known if "0.10" in g["intervals"][meth_name]]
                if covs:
                    cov90_disparity[meth_name] = {
                        "min_group_cov90": float(min(covs)),
                        "max_group_cov90": float(max(covs)),
                        "cov90_range": float(max(covs) - min(covs)),
                        "worst_cov90_deficit": float(min(covs) - 0.90),
                    }
        else:
            max_rmse_ratio = float("nan")
            min_rmse_ratio = float("nan")
            max_abs_bias = float("nan")
            worst_rmse_group = "none"
            worst_bias_group = "none"
            cov90_disparity = {}

        dim_reports[dim_name] = {
            "groups": groups_out,
            "disparity_summary": {
                "worst_rmse_group": worst_rmse_group,
                "max_rmse_parity_ratio": float(max_rmse_ratio),
                "min_rmse_parity_ratio": float(min_rmse_ratio),
                "rmse_ratio_span": float(max_rmse_ratio - min_rmse_ratio),
                "worst_abs_bias_group": worst_bias_group,
                "max_abs_bias_usd": float(max_abs_bias),
                "cov90_parity_by_method": cov90_disparity,
            },
        }

    return {
        "split_name": split_name,
        "n_total": int(len(y)),
        "overall_metrics": overall_reg,
        "dimensions": dim_reports,
    }
