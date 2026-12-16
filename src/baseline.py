"""Deterministic pre-posting heuristic pricing baseline and benchmark CLI.

Implements a reproducible, domain-grounded freight brokerage rate-card heuristic
using strictly quote-time features (``QUOTE_TIME_FEATURES``) learned on the
training split (``n = 1,921``) and evaluated on the stratified validation split
(``n = 479``) from ``src.data``.

Heuristic Pricing Formulation:
1. Global L1 Anchor: starts from the training-split median rate per mile
   (``3.67 USD/mile``), which minimizes MAE under right-skewed spot rates.
2. Pickup Lead-Time Regime & Decay (``hours_to_pickup``):
   - ``urgent`` (``< 2.0h``): empirical-Bayes shrunk uplift toward the urgent
     training center ``0.5 * (median + mean)`` with prior weight ``m = 6.0``,
     floored at the empirical urgent training minimum (``$2.43/mile``).
   - ``standard`` (``>= 2.0h``): ridge-shrunk log-lead-time adjustment
     ``beta * (log1p(clip(h, 2, 720)) - median_log_h)`` (``k = 200.0``),
     capturing spot-rate decay as posting lead time increases.
   - ``unknown`` (``NaN``): zero lead-time adjustment (anchored at ``base_rate``;
     never zero-filled into ``urgent``).
3. Hierarchical Shrunk Rate-Card Offsets: separate additive main-effect offsets
   for ``equipment_type``, ``origin_market``, ``destination_market``, and coarse
   ``lane_distance_miles`` haul bands (``<250``, ``250-750``, ``750-1500``,
   ``1500-2200``, ``>=2200`` miles), shrunk toward zero with prior weight
   ``m = 250.0`` (``0.5`` damping factor for L1 stability). Separating origin
   and destination main effects guarantees safe fallback on sparse or unseen
   lane pairs, while coarse mileage bands prevent sensitivity to the 15-20 mile
   dual-routing-engine discrepancy.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.data import (
    ID_COL,
    POST_OUTCOME_COLUMNS,
    QUOTE_TIME_FEATURES,
    TARGET,
    TIMING_SUSPECT_COLUMNS,
    URGENT_HOURS,
    load_train,
    pickup_regime,
    split_train_validation,
)

MISPRICING_THRESHOLD_USD_PER_MILE: float = 1.00
THRESHOLD_SENSITIVITY_GRID: tuple[float, ...] = (0.50, 1.00, 1.50, 2.00)

URGENT_SHRINKAGE_PRIOR: float = 6.0
LEAD_RIDGE_PENALTY: float = 200.0
RATE_CARD_SHRINKAGE_PRIOR: float = 250.0
RATE_CARD_L1_DAMPING: float = 0.50
MISSING_SENTINEL: str = "<missing>"

_CORE_RATE_CARD_COLS: tuple[str, ...] = (
    "equipment_type",
    "origin_market",
    "destination_market",
    "lane_distance_miles",
)


def _exact_mean(values: np.ndarray) -> float:
    """Order-invariant floating-point mean via sorted summation.

    Sorting before reduction ensures bit-for-bit reproducibility when input
    rows are permuted (floating-point addition is non-associative).
    """
    if len(values) == 0:
        return 0.0
    return float(np.sum(np.sort(values)) / float(len(values)))


def _exact_median(values: np.ndarray) -> float:
    """Order-invariant floating-point median (sorted before midpoint averaging)."""
    if len(values) == 0:
        return 0.0
    return float(np.median(np.sort(values)))


def _validate_feature_columns(
    features: Sequence[str] | None,
    df: pd.DataFrame,
    *,
    require_target: bool = False,
) -> list[str]:
    """Enforce strict QUOTE_TIME_FEATURES admissibility and schema presence."""
    if features is None:
        feat_list = list(QUOTE_TIME_FEATURES)
    else:
        feat_list = [str(c) for c in features]
        if not feat_list:
            raise ValueError("features list must not be empty.")

    forbidden_explicit = (
        set(POST_OUTCOME_COLUMNS) | set(TIMING_SUSPECT_COLUMNS) | {TARGET, ID_COL}
    )
    bad_forbidden = [c for c in feat_list if c in forbidden_explicit]
    if bad_forbidden:
        raise ValueError(
            f"Forbidden leakage/suspect/target column(s) in features: {bad_forbidden}. "
            f"Only QUOTE_TIME_FEATURES are allowed."
        )

    non_quote = [c for c in feat_list if c not in QUOTE_TIME_FEATURES]
    if non_quote:
        raise ValueError(
            f"Unknown or non-quote-time column(s) in features: {non_quote}. "
            f"Allowed: {QUOTE_TIME_FEATURES}."
        )

    missing_in_df = [c for c in feat_list if c not in df.columns]
    if missing_in_df:
        raise ValueError(f"Required feature column(s) missing from DataFrame: {missing_in_df}")

    if require_target and TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' missing from training DataFrame.")

    return feat_list


def _distance_band(series: pd.Series) -> pd.Series:
    """Map lane_distance_miles to coarse haul bands immune to 15-20 mile engine jitter."""
    d = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(d)
    out = np.full(len(series), MISSING_SENTINEL, dtype=object)
    out[finite & (d < 250.0)] = "short_<250mi"
    out[finite & (d >= 250.0) & (d < 750.0)] = "regional_250_750mi"
    out[finite & (d >= 750.0) & (d < 1500.0)] = "mid_750_1500mi"
    out[finite & (d >= 1500.0) & (d < 2200.0)] = "long_1500_2200mi"
    out[finite & (d >= 2200.0)] = "xlong_2200mi_plus"
    return pd.Series(out.astype(str), index=series.index)


def _weight_band(series: pd.Series) -> pd.Series:
    """Map load_weight_lbs to coarse weight bands with explicit '<missing>'."""
    w = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(w)
    out = np.full(len(series), MISSING_SENTINEL, dtype=object)
    out[finite & (w < 15000.0)] = "light_<15k"
    out[finite & (w >= 15000.0) & (w < 30000.0)] = "medium_15k_30k"
    out[finite & (w >= 30000.0)] = "heavy_30k_plus"
    return pd.Series(out.astype(str), index=series.index)


def _categorical_key(df: pd.DataFrame, col: str) -> pd.Series:
    """Extract clean categorical string keys with '<missing>' for NaN."""
    if col == "lane_distance_miles":
        return _distance_band(df[col])
    if col == "load_weight_lbs":
        return _weight_band(df[col])
    s = df[col]
    obj = s.astype("object")
    return obj.where(s.notna(), MISSING_SENTINEL).astype(str)


def _compute_lead_component(
    df: pd.DataFrame,
    *,
    base_rate: float,
    has_hours: bool,
    urgent_uplift: float,
    log_h_ref: float,
    beta_log_hours: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute lead-time regime array and baseline rate prior to categorical offsets."""
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=object)
    if not has_hours:
        return np.full(n, base_rate, dtype=float), np.full(n, "unknown", dtype=object)

    h_num = pd.to_numeric(df["hours_to_pickup"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(h_num)
    is_urgent = finite & (h_num < URGENT_HOURS)
    is_std = finite & (h_num >= URGENT_HOURS)

    regimes = np.full(n, "unknown", dtype=object)
    regimes[is_urgent] = "urgent"
    regimes[is_std] = "standard"

    lead_pred = np.full(n, base_rate, dtype=float)
    lead_pred[is_urgent] = base_rate + urgent_uplift
    if np.any(is_std):
        clipped_h = np.clip(h_num[is_std], URGENT_HOURS, 720.0)
        lead_pred[is_std] = base_rate + beta_log_hours * (np.log1p(clipped_h) - log_h_ref)
    return lead_pred, regimes


def fit_baseline(
    train_df: pd.DataFrame,
    features: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fit deterministic shrunk rate-card heuristic strictly on ``train_df``.

    Parameters
    ----------
    train_df:
        Training split DataFrame containing ``QUOTE_TIME_FEATURES`` and ``TARGET``.
    features:
        Optional subset of ``QUOTE_TIME_FEATURES``. Raises ``ValueError`` if any
        post-outcome, timing-suspect, target, or unknown column is requested.
    """
    feat_list = _validate_feature_columns(features, train_df, require_target=True)

    y_series = pd.to_numeric(train_df[TARGET], errors="coerce")
    y_arr = y_series.to_numpy(dtype=float)
    valid_mask = np.isfinite(y_arr)
    if int(valid_mask.sum()) == 0:
        raise ValueError("train_df contains zero finite target values.")

    work_X = train_df.loc[valid_mask, feat_list]
    y = y_arr[valid_mask]
    n_train = int(len(y))

    base_rate = _exact_median(y)
    train_mean = _exact_mean(y)
    y_sorted = np.sort(y)
    min_quote = max(0.50, round(0.80 * float(y_sorted[0]), 4))
    max_quote = min(20.00, max(min_quote + 1.0, round(1.50 * float(y_sorted[-1]), 4)))

    has_hours = "hours_to_pickup" in feat_list
    urgent_uplift = 0.0
    urgent_floor = min_quote
    log_h_ref = 0.0
    beta_log_hours = 0.0
    n_urgent_train = 0

    if has_hours:
        h_num = pd.to_numeric(work_X["hours_to_pickup"], errors="coerce").to_numpy(dtype=float)
        finite_h = np.isfinite(h_num)
        urg_mask = finite_h & (h_num < URGENT_HOURS)
        std_mask = finite_h & (h_num >= URGENT_HOURS)

        urg_vals = np.sort(y[urg_mask])
        n_urgent_train = int(len(urg_vals))
        if n_urgent_train > 0:
            urg_center = 0.5 * (_exact_median(urg_vals) + _exact_mean(urg_vals))
            shrink_u = float(n_urgent_train) / float(n_urgent_train + URGENT_SHRINKAGE_PRIOR)
            urgent_uplift = float((urg_center - base_rate) * shrink_u)
            urgent_floor = float(min(float(urg_vals[0]), base_rate))

        if int(std_mask.sum()) >= 2:
            h_std = np.clip(h_num[std_mask], URGENT_HOURS, 720.0)
            log_h_std = np.log1p(h_std)
            log_h_ref = _exact_median(log_h_std)
            y_std = y[std_mask]
            # Lexicographic sort guarantees bit-for-bit row-order invariance
            order = np.lexsort((y_std, log_h_std))
            xh = log_h_std[order] - log_h_ref
            yh = y_std[order] - base_rate
            denom = float(np.dot(xh, xh) + LEAD_RIDGE_PENALTY)
            if denom > 0.0:
                beta_log_hours = float(np.dot(xh, yh) / denom)

    lead_pred, _ = _compute_lead_component(
        work_X,
        base_rate=base_rate,
        has_hours=has_hours,
        urgent_uplift=urgent_uplift,
        log_h_ref=log_h_ref,
        beta_log_hours=beta_log_hours,
    )
    residuals = y - lead_pred
    res_mean = _exact_mean(residuals)

    active_card_cols = [c for c in _CORE_RATE_CARD_COLS if c in feat_list]
    if not active_card_cols:
        active_card_cols = [c for c in feat_list if c != "hours_to_pickup"]

    rate_card_offsets: dict[str, dict[str, float]] = {}
    for col in active_card_cols:
        keys = _categorical_key(work_X, col).to_numpy()
        unique_levels = sorted(set(keys.tolist()))
        col_offsets: dict[str, float] = {}
        for lvl in unique_levels:
            lvl_res = residuals[keys == lvl]
            n_lvl = len(lvl_res)
            shrink = float(n_lvl) / float(n_lvl + RATE_CARD_SHRINKAGE_PRIOR)
            raw_diff = _exact_mean(lvl_res) - res_mean
            col_offsets[str(lvl)] = float(RATE_CARD_L1_DAMPING * raw_diff * shrink)
        rate_card_offsets[col] = col_offsets

    return {
        "name": "shrunk_regime_rate_card_heuristic_v1",
        "features": feat_list,
        "active_rate_card_columns": active_card_cols,
        "n_train": n_train,
        "n_urgent_train": n_urgent_train,
        "base_rate_usd_per_mile": base_rate,
        "train_mean_usd_per_mile": train_mean,
        "has_hours_to_pickup": has_hours,
        "urgent_hours_cutoff": float(URGENT_HOURS),
        "urgent_uplift_usd_per_mile": urgent_uplift,
        "urgent_floor_usd_per_mile": urgent_floor,
        "log_hours_reference": log_h_ref,
        "beta_log_hours": beta_log_hours,
        "rate_card_offsets": rate_card_offsets,
        "min_quote_usd_per_mile": min_quote,
        "max_quote_usd_per_mile": max_quote,
        "hyperparameters": {
            "urgent_shrinkage_prior": URGENT_SHRINKAGE_PRIOR,
            "lead_ridge_penalty": LEAD_RIDGE_PENALTY,
            "rate_card_shrinkage_prior": RATE_CARD_SHRINKAGE_PRIOR,
            "rate_card_l1_damping": RATE_CARD_L1_DAMPING,
        },
    }


def predict_baseline(
    model: dict[str, Any],
    df: pd.DataFrame,
    features: Sequence[str] | None = None,
) -> np.ndarray:
    """Predict deterministic rate per mile (USD/mile) for quote-time inputs.

    Handles missing values (``NaN``) via explicit ``'<missing>'`` fallback and
    unseen categorical levels/lane pairs via zero-offset shrinkage toward the
    regime base rate without raising ``KeyError``. Never mutates ``df``.
    """
    if not isinstance(model, dict) or "features" not in model:
        raise ValueError("Invalid baseline model dictionary passed to predict_baseline.")

    if features is not None:
        _validate_feature_columns(features, df, require_target=False)

    model_features: list[str] = list(model["features"])
    _validate_feature_columns(model_features, df, require_target=False)

    if len(df) == 0:
        return np.empty(0, dtype=float)

    sub = df[model_features]
    base_rate = float(model["base_rate_usd_per_mile"])
    preds, regimes = _compute_lead_component(
        sub,
        base_rate=base_rate,
        has_hours=bool(model.get("has_hours_to_pickup", False)),
        urgent_uplift=float(model.get("urgent_uplift_usd_per_mile", 0.0)),
        log_h_ref=float(model.get("log_hours_reference", 0.0)),
        beta_log_hours=float(model.get("beta_log_hours", 0.0)),
    )

    offsets_map: dict[str, dict[str, float]] = model.get("rate_card_offsets", {})
    for col in model.get("active_rate_card_columns", []):
        col_table = offsets_map.get(col, {})
        keys = _categorical_key(sub, col)
        # Unseen levels gracefully map to NaN -> 0.0 offset (global/regime fallback)
        adj = keys.map(col_table).fillna(0.0).to_numpy(dtype=float)
        preds = preds + adj

    urgent_floor = float(model.get("urgent_floor_usd_per_mile", 0.50))
    is_urgent = regimes == "urgent"
    if np.any(is_urgent):
        preds[is_urgent] = np.maximum(preds[is_urgent], urgent_floor)

    lo = float(model.get("min_quote_usd_per_mile", 0.50))
    hi = float(model.get("max_quote_usd_per_mile", 20.00))
    return np.clip(preds, lo, hi).astype(float)


def predict_with_escalation_flags(model: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """Return point quotes alongside production escalation / fallback metadata flags."""
    preds = predict_baseline(model, df)
    feat_cols: list[str] = list(model["features"])
    n_missing = df[feat_cols].isna().sum(axis=1).to_numpy(dtype=int)
    reg = (
        pickup_regime(df).to_numpy(dtype=str)
        if "hours_to_pickup" in feat_cols
        else np.full(len(df), "unknown", dtype=str)
    )

    reasons: list[str] = []
    escalate: list[bool] = []
    for r_val, n_miss in zip(reg, n_missing):
        flags: list[str] = []
        if r_val == "urgent":
            flags.append("urgent_pickup_<2h_desk_review")
        if n_miss >= 3:
            flags.append("severe_missingness_>=3_features_desk_review")
        elif r_val == "unknown":
            flags.append("missing_hours_to_pickup_standard_fallback")
        elif n_miss > 0:
            flags.append("partial_missing_feature_fallback")
        escalate.append(r_val == "urgent" or n_miss >= 3)
        reasons.append(";".join(flags) if flags else "none")

    return pd.DataFrame(
        {
            "predicted_rate_usd_per_mile": preds,
            "pickup_regime": reg,
            "n_missing_quote_features": n_missing,
            "escalate_to_pricing_desk": escalate,
            "fallback_reason": reasons,
        },
        index=df.index,
    )


def evaluate_baseline(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    threshold: float = MISPRICING_THRESHOLD_USD_PER_MILE,
) -> dict[str, float]:
    """Compute MAE (USD/mile), RMSE (USD/mile), and % mispriced strictly beyond threshold."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    thresh = float(threshold)

    if yt.ndim != 1 or yp.ndim != 1:
        raise ValueError("y_true and y_pred must be 1-dimensional arrays.")
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: len(y_true)={len(yt)} != len(y_pred)={len(yp)}.")
    if len(yt) == 0:
        raise ValueError("Cannot evaluate baseline on empty arrays (n=0).")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("y_true and y_pred must contain only finite numeric values.")
    if not np.isfinite(thresh) or thresh <= 0.0:
        raise ValueError(f"threshold must be a positive finite float, got {threshold!r}.")

    errors = yt - yp
    abs_errors = np.abs(errors)
    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mispriced_pct = float(100.0 * np.mean(abs_errors > thresh))

    return {
        "n": int(len(yt)),
        "mae": mae,
        "rmse": rmse,
        "mispriced_pct": mispriced_pct,
        "threshold": thresh,
    }


def run_benchmark(
    threshold: float = MISPRICING_THRESHOLD_USD_PER_MILE,
) -> dict[str, Any]:
    """Fit heuristic baseline on the train split and benchmark on the validation split."""
    raw_df = load_train(include_post_outcome=False)
    train_df, valid_df = split_train_validation(raw_df)

    model = fit_baseline(train_df)
    y_train = train_df[TARGET].to_numpy(dtype=float)
    y_valid = valid_df[TARGET].to_numpy(dtype=float)

    valid_preds = predict_baseline(model, valid_df[QUOTE_TIME_FEATURES])
    train_preds = predict_baseline(model, train_df[QUOTE_TIME_FEATURES])

    const_median = float(np.median(np.sort(y_train)))
    const_valid_preds = np.full(len(valid_df), const_median, dtype=float)

    overall = evaluate_baseline(y_valid, valid_preds, threshold=threshold)
    train_metrics = evaluate_baseline(y_train, train_preds, threshold=threshold)
    const_overall = evaluate_baseline(y_valid, const_valid_preds, threshold=threshold)

    regimes = pickup_regime(valid_df).to_numpy(dtype=str)
    slices: dict[str, dict[str, float]] = {}
    const_slices: dict[str, dict[str, float]] = {}
    for slice_name in ("standard", "unknown", "urgent"):
        mask = regimes == slice_name
        if int(mask.sum()) > 0:
            slices[slice_name] = evaluate_baseline(
                y_valid[mask], valid_preds[mask], threshold=threshold
            )
            const_slices[slice_name] = evaluate_baseline(
                y_valid[mask], const_valid_preds[mask], threshold=threshold
            )

    sensitivity: dict[str, dict[str, float]] = {}
    for cand_t in THRESHOLD_SENSITIVITY_GRID:
        key = f"{cand_t:.2f}"
        ev_h = evaluate_baseline(y_valid, valid_preds, threshold=cand_t)
        ev_c = evaluate_baseline(y_valid, const_valid_preds, threshold=cand_t)
        sensitivity[key] = {
            "threshold_usd_per_mile": float(cand_t),
            "heuristic_mispriced_pct": ev_h["mispriced_pct"],
            "constant_median_mispriced_pct": ev_c["mispriced_pct"],
        }

    abs_err = np.abs(y_valid - valid_preds)
    rel_err_pct = 100.0 * abs_err / y_valid
    const_rel_err_pct = 100.0 * np.abs(y_valid - const_valid_preds) / y_valid

    esc_df = predict_with_escalation_flags(model, valid_df)

    return {
        "model_name": model["name"],
        "split": {
            "n_total_train_csv": int(len(raw_df)),
            "n_train": int(len(train_df)),
            "n_validation": int(len(valid_df)),
            "seed": 42,
            "holdout_touched": False,
        },
        "threshold_usd_per_mile": float(threshold),
        "constant_median_usd_per_mile": const_median,
        "overall": overall,
        "constant_median_reference": const_overall,
        "train_split_diagnostics": train_metrics,
        "slices": slices,
        "constant_median_slices": const_slices,
        "threshold_sensitivity": sensitivity,
        "error_diagnostics": {
            "median_abs_error_usd_per_mile": float(np.median(abs_err)),
            "p90_abs_error_usd_per_mile": float(np.quantile(abs_err, 0.90)),
            "mean_signed_bias_usd_per_mile": float(np.mean(valid_preds - y_valid)),
            "underpriced_beyond_threshold_pct": float(
                100.0 * np.mean((y_valid - valid_preds) > float(threshold))
            ),
            "overpriced_beyond_threshold_pct": float(
                100.0 * np.mean((valid_preds - y_valid) > float(threshold))
            ),
            "rel_error_gt_25pct_share": float(100.0 * np.mean(rel_err_pct > 25.0)),
            "const_rel_error_gt_25pct_share": float(100.0 * np.mean(const_rel_err_pct > 25.0)),
        },
        "escalation_summary": {
            "n_escalated_desk_review": int(esc_df["escalate_to_pricing_desk"].sum()),
            "pct_escalated_desk_review": float(
                100.0 * esc_df["escalate_to_pricing_desk"].mean()
            ),
            "n_urgent_flagged": int((esc_df["pickup_regime"] == "urgent").sum()),
            "n_severe_missing_flagged": int((esc_df["n_missing_quote_features"] >= 3).sum()),
            "n_missing_hours_fallback": int((esc_df["pickup_regime"] == "unknown").sum()),
        },
        "fitted_parameters": {
            "base_rate_usd_per_mile": model["base_rate_usd_per_mile"],
            "urgent_uplift_usd_per_mile": model["urgent_uplift_usd_per_mile"],
            "urgent_floor_usd_per_mile": model["urgent_floor_usd_per_mile"],
            "log_hours_reference": model["log_hours_reference"],
            "beta_log_hours": model["beta_log_hours"],
            "min_quote_usd_per_mile": model["min_quote_usd_per_mile"],
            "max_quote_usd_per_mile": model["max_quote_usd_per_mile"],
            "rate_card_offsets": model["rate_card_offsets"],
        },
    }


def _format_scorecard_text(report: dict[str, Any]) -> str:
    """Format human-readable metric-first benchmark scorecard for CLI stdout."""
    ov = report["overall"]
    ref = report["constant_median_reference"]
    thresh = report["threshold_usd_per_mile"]
    lines = [
        "== Heuristic Baseline Benchmark Scorecard (Validation Split) ==",
        "Primary Metrics & Units: MAE (USD/mile), RMSE (USD/mile), "
        f"Mispriced Share (|y - y_hat| > {thresh:.2f} USD/mile)",
        f"Split Governance: train n={report['split']['n_train']}, "
        f"validation n={report['split']['n_validation']} (SEED=42; Week 4 holdout sealed)",
        "",
        f"Model Comparison on Held-Out Validation Split (n = {int(ov['n'])}):",
        f"  Heuristic Baseline          : n={int(ov['n']):3d} | "
        f"MAE = {ov['mae']:.4f} USD/mile | RMSE = {ov['rmse']:.4f} USD/mile | "
        f"Mispriced (>{thresh:.2f} USD/mile) = {ov['mispriced_pct']:.2f}%",
        f"  Constant Train-Median ({report['constant_median_usd_per_mile']:.2f}) : "
        f"n={int(ref['n']):3d} | MAE = {ref['mae']:.4f} USD/mile | "
        f"RMSE = {ref['rmse']:.4f} USD/mile | "
        f"Mispriced (>{thresh:.2f} USD/mile) = {ref['mispriced_pct']:.2f}%",
        "",
        "Validation Pickup-Regime Slice Breakdown (Heuristic vs. Constant Median):",
    ]
    for sname in ("standard", "unknown", "urgent"):
        if sname in report["slices"]:
            s_h = report["slices"][sname]
            s_c = report["constant_median_slices"][sname]
            lines.append(
                f"  {sname:<8s} (n={int(s_h['n']):3d}) : "
                f"MAE = {s_h['mae']:.4f} USD/mile (const {s_c['mae']:.4f}) | "
                f"RMSE = {s_h['rmse']:.4f} USD/mile (const {s_c['rmse']:.4f}) | "
                f"Mispriced = {s_h['mispriced_pct']:.2f}% (const {s_c['mispriced_pct']:.2f}%)"
            )

    lines.append("")
    lines.append(f"Mispricing Threshold Sensitivity (Validation n = {int(ov['n'])}):")
    for _, row in report["threshold_sensitivity"].items():
        t_val = row["threshold_usd_per_mile"]
        lines.append(
            f"  |error| > {t_val:.2f} USD/mile : "
            f"Heuristic = {row['heuristic_mispriced_pct']:.2f}% | "
            f"Constant Median = {row['constant_median_mispriced_pct']:.2f}%"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the reproducible Week 1 heuristic freight pricing baseline benchmark."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full machine-readable benchmark output as JSON.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=MISPRICING_THRESHOLD_USD_PER_MILE,
        help="Mispricing absolute error threshold in USD/mile (default: 1.00).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_benchmark(threshold=args.threshold)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_format_scorecard_text(report))


if __name__ == "__main__":
    main()
