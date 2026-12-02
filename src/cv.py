"""Cross-validation splitters, drift diagnostics, and regression metrics.

Provides dual-track cross-validation strictly on the training split (``n=1,921``):
1. ``make_expanding_window_splits``: Walk-forward chronological splits ordered by
   explicitly parsed numeric ``load_id`` with an optional purge ``gap``. As of
   Week 3 (per Week 2 code review), this is the **primary** model-selection CV
   scheme so feature-space covariate drift over ``load_id`` is strictly guarded.
2. ``make_stratified_folds``: 5-fold CV stratified on ``pickup_regime`` x target
   quintiles, serving as the rare-slice diagnostic track (especially for the
   ``urgent <2h`` regime, ``n=12`` in train).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.baseline import MISPRICING_THRESHOLD_USD_PER_MILE
from src.data import ID_COL, QUOTE_TIME_FEATURES, SEED, TARGET, pickup_regime

_LOAD_ID_NUM_RE = re.compile(r"(\d+)$")


def extract_numeric_load_id(series: pd.Series) -> np.ndarray:
    """Extract numeric chronological integer IDs from ``load_id`` strings.

    Handles zero-padded and non-zero-padded identifiers (e.g. ``TR-00001`` ->
    ``1``, ``TR-99`` -> ``99``, ``TR-100`` -> ``100``) so chronological sorting
    never depends on lexicographic string padding.
    """
    raw = series.astype(str).tolist()
    nums = np.empty(len(raw), dtype=np.int64)
    for i, val in enumerate(raw):
        match = _LOAD_ID_NUM_RE.search(val.strip())
        if match is None:
            raise ValueError(
                f"Cannot extract numeric sequence ID from load_id={val!r}; "
                "expected trailing integer digits."
            )
        nums[i] = int(match.group(1))
    return nums


@dataclass(frozen=True)
class CVSplit:
    """Single cross-validation split holding positional indices into a DataFrame."""

    fold: int
    train_idx: np.ndarray
    valid_idx: np.ndarray
    meta: dict[str, Any]


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    threshold: float = MISPRICING_THRESHOLD_USD_PER_MILE,
) -> dict[str, float]:
    """Compute metric-first regression diagnostics in USD/mile.

    Metrics
    -------
    n: sample count
    mae: Mean Absolute Error (USD/mile)
    rmse: Root Mean Squared Error (USD/mile)
    r2: Coefficient of Determination (1 - SSE / SST)
    medae: Median Absolute Error (USD/mile)
    p90_abs_err: 90th percentile absolute error (USD/mile)
    bias: Mean signed error (pred - actual, USD/mile; negative = under-quoting)
    mispriced_pct: Share of loads with |pred - actual| > threshold (%)
    under_quoted_pct: Share of loads with (actual - pred) > threshold (%)
    over_quoted_pct: Share of loads with (pred - actual) > threshold (%)
    rel_err_gt_25_pct: Share of loads with |pred - actual| / actual > 25% (%)
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    n = int(len(yt))
    if n == 0:
        return {
            "n": 0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "r2": float("nan"),
            "medae": float("nan"),
            "p90_abs_err": float("nan"),
            "bias": float("nan"),
            "mispriced_pct": float("nan"),
            "under_quoted_pct": float("nan"),
            "over_quoted_pct": float("nan"),
            "rel_err_gt_25_pct": float("nan"),
            "threshold": float(threshold),
        }

    signed = yp - yt
    abs_err = np.abs(signed)
    mse = float(np.mean(signed ** 2))
    rmse = float(np.sqrt(mse))
    sst = float(np.sum((yt - float(np.mean(yt))) ** 2))
    r2 = float(1.0 - float(np.sum(signed ** 2)) / sst) if sst > 1e-12 else float("nan")
    rel_err = abs_err / np.maximum(np.abs(yt), 1e-12)

    return {
        "n": n,
        "mae": float(np.mean(abs_err)),
        "rmse": rmse,
        "r2": r2,
        "medae": float(np.median(abs_err)),
        "p90_abs_err": float(np.quantile(abs_err, 0.90)),
        "bias": float(np.mean(signed)),
        "mispriced_pct": float(np.mean(abs_err > threshold) * 100.0),
        "under_quoted_pct": float(np.mean((yt - yp) > threshold) * 100.0),
        "over_quoted_pct": float(np.mean((yp - yt) > threshold) * 100.0),
        "rel_err_gt_25_pct": float(np.mean(rel_err > 0.25) * 100.0),
        "threshold": float(threshold),
    }


def make_stratified_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = SEED,
) -> list[CVSplit]:
    """Build deterministic K-fold splits stratified by ``pickup_regime`` x target quintile.

    Order-invariant with respect to input row permutation (internally sorts by
    ``load_id`` before stratum assignment, then maps back to caller positions).
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")
    if len(df) < n_splits:
        raise ValueError(f"Cannot build {n_splits} folds from {len(df)} rows.")

    num_ids = extract_numeric_load_id(df[ID_COL])
    sort_order = np.argsort(num_ids, kind="mergesort")
    sorted_df = df.iloc[sort_order].reset_index(drop=True)

    regime = pickup_regime(sorted_df)
    target_bin = pd.qcut(
        sorted_df[TARGET], q=5, labels=False, duplicates="drop"
    ).astype(str)
    strata = regime.where(regime == "urgent", regime + "|" + target_bin)

    rng = np.random.default_rng(seed)
    fold_buckets: list[list[int]] = [[] for _ in range(n_splits)]

    # Assign each stratum round-robin with shuffled fold start so rare strata
    # (e.g. urgent n=12) distribute evenly across folds (2-3 per fold).
    fold_offset = 0
    for stratum_name in sorted(strata.unique()):
        positions = np.flatnonzero((strata == stratum_name).to_numpy())
        shuffled = rng.permutation(positions)
        for i, pos in enumerate(shuffled):
            target_fold = (fold_offset + i) % n_splits
            fold_buckets[target_fold].append(int(sort_order[pos]))
        fold_offset = (fold_offset + len(shuffled)) % n_splits

    all_pos = np.arange(len(df), dtype=int)
    splits: list[CVSplit] = []
    for k in range(n_splits):
        val_idx = np.array(sorted(fold_buckets[k]), dtype=int)
        val_mask = np.zeros(len(df), dtype=bool)
        val_mask[val_idx] = True
        tr_idx = all_pos[~val_mask]
        val_regime = pickup_regime(df.iloc[val_idx])
        tr_regime = pickup_regime(df.iloc[tr_idx])
        splits.append(
            CVSplit(
                fold=k + 1,
                train_idx=tr_idx,
                valid_idx=val_idx,
                meta={
                    "scheme": "stratified_kfold",
                    "n_train": int(len(tr_idx)),
                    "n_valid": int(len(val_idx)),
                    "train_urgent": int((tr_regime == "urgent").sum()),
                    "valid_urgent": int((val_regime == "urgent").sum()),
                },
            )
        )
    return splits


def make_expanding_window_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    min_train_frac: float = 0.35,
    gap: int = 0,
) -> list[CVSplit]:
    """Build chronological expanding-window (walk-forward) CV splits ordered by ``load_id``.

    Every split satisfies ``max(train load_id) < min(valid load_id)``. When
    ``gap > 0``, ``gap`` rows immediately preceding the validation window are
    purged from training to mirror production settlement/lead-time embargoing.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")
    if not (0.1 <= min_train_frac < 0.9):
        raise ValueError("min_train_frac must be in [0.1, 0.9).")
    if gap < 0:
        raise ValueError("gap must be >= 0.")

    n = len(df)
    num_ids = extract_numeric_load_id(df[ID_COL])
    sort_order = np.argsort(num_ids, kind="mergesort")
    min_train = int(round(n * min_train_frac))
    remaining = n - min_train - gap
    if remaining < n_splits * 10:
        raise ValueError("Not enough rows after min_train_frac and gap for requested splits.")

    test_size = remaining // n_splits
    splits: list[CVSplit] = []
    for k in range(n_splits):
        val_start = min_train + gap + k * test_size
        val_end = val_start + test_size if k < n_splits - 1 else n
        tr_end = val_start - gap
        tr_idx = sort_order[:tr_end].copy()
        val_idx = sort_order[val_start:val_end].copy()

        tr_ids = df.iloc[tr_idx][ID_COL].astype(str)
        val_ids = df.iloc[val_idx][ID_COL].astype(str)
        tr_num = num_ids[tr_idx]
        val_num = num_ids[val_idx]
        tr_regime = pickup_regime(df.iloc[tr_idx])
        val_regime = pickup_regime(df.iloc[val_idx])
        splits.append(
            CVSplit(
                fold=k + 1,
                train_idx=tr_idx,
                valid_idx=val_idx,
                meta={
                    "scheme": "expanding_window",
                    "gap": int(gap),
                    "n_train": int(len(tr_idx)),
                    "n_valid": int(len(val_idx)),
                    "train_id_range": [str(tr_ids.iloc[0]), str(tr_ids.iloc[-1])],
                    "valid_id_range": [str(val_ids.iloc[0]), str(val_ids.iloc[-1])],
                    "train_numeric_id_range": [int(tr_num[0]), int(tr_num[-1])],
                    "valid_numeric_id_range": [int(val_num[0]), int(val_num[-1])],
                    "train_urgent": int((tr_regime == "urgent").sum()),
                    "valid_urgent": int((val_regime == "urgent").sum()),
                },
            )
        )
    return splits


def evaluate_cv(
    df: pd.DataFrame,
    splits: list[CVSplit],
    fit_predict_fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
    threshold: float = MISPRICING_THRESHOLD_USD_PER_MILE,
) -> dict[str, Any]:
    """Run leakage-free cross-validation using a per-fold ``fit_predict_fn``.

    ``fit_predict_fn(train_fold_df, valid_fold_df)`` must fit all preprocessing
    and model parameters strictly on ``train_fold_df`` and return predictions
    for ``valid_fold_df``.
    """
    fold_results: list[dict[str, Any]] = []
    oof_pred = np.full(len(df), np.nan, dtype=np.float64)
    oof_covered = np.zeros(len(df), dtype=bool)

    for sp in splits:
        tr_df = df.iloc[sp.train_idx]
        va_df = df.iloc[sp.valid_idx]
        preds = np.asarray(fit_predict_fn(tr_df, va_df), dtype=np.float64)
        y_va = va_df[TARGET].to_numpy(dtype=np.float64)
        metrics = compute_regression_metrics(y_va, preds, threshold=threshold)
        fold_results.append({
            "fold": sp.fold,
            **sp.meta,
            "metrics": metrics,
        })
        oof_pred[sp.valid_idx] = preds
        oof_covered[sp.valid_idx] = True

    metric_keys = ("mae", "rmse", "r2", "medae", "p90_abs_err", "bias", "mispriced_pct")
    summary: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        vals = np.array([fr["metrics"][key] for fr in fold_results], dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }

    pooled_idx = np.flatnonzero(oof_covered)
    pooled_metrics = compute_regression_metrics(
        df.iloc[pooled_idx][TARGET].to_numpy(dtype=np.float64),
        oof_pred[pooled_idx],
        threshold=threshold,
    )

    return {
        "n_splits": len(splits),
        "scheme": splits[0].meta.get("scheme", "custom") if splits else "empty",
        "fold_summary": summary,
        "pooled_oof_metrics": pooled_metrics,
        "folds": fold_results,
    }


def load_id_stationarity_diagnostics(train_df: pd.DataFrame) -> dict[str, Any]:
    """Quantify lag autocorrelation and chronological block stability along numeric ``load_id``."""
    num_ids = extract_numeric_load_id(train_df[ID_COL])
    order = np.argsort(num_ids, kind="mergesort")
    sorted_df = train_df.iloc[order].reset_index(drop=True)
    y = sorted_df[TARGET].to_numpy(dtype=np.float64)
    y_centered = y - float(np.mean(y))
    denom = float(np.dot(y_centered, y_centered))

    lags = (1, 2, 3, 5, 10, 20)
    acf = {
        f"lag_{lag}": float(np.dot(y_centered[:-lag], y_centered[lag:]) / denom)
        for lag in lags
    }
    bartlett_95 = float(1.96 / np.sqrt(len(y)))

    idx_blocks = np.array_split(np.arange(len(sorted_df)), 5)
    blocks: list[dict[str, Any]] = []
    for i, idx in enumerate(idx_blocks, 1):
        sub = sorted_df.iloc[idx]
        reg = pickup_regime(sub)
        blocks.append({
            "block": i,
            "n": int(len(sub)),
            "id_start": str(sub[ID_COL].iloc[0]),
            "id_end": str(sub[ID_COL].iloc[-1]),
            "target_mean": float(sub[TARGET].mean()),
            "target_median": float(sub[TARGET].median()),
            "target_std": float(sub[TARGET].std()),
            "urgent_count": int((reg == "urgent").sum()),
        })

    return {
        "n_train": int(len(sorted_df)),
        "bartlett_95_band": bartlett_95,
        "lag_acf": acf,
        "max_abs_acf": float(max(abs(v) for v in acf.values())),
        "chronological_blocks": blocks,
    }


def feature_drift_diagnostics(train_df: pd.DataFrame, n_blocks: int = 5) -> dict[str, Any]:
    """Audit feature-space covariate drift across chronological numeric ``load_id`` blocks.

    Directly checks whether quote-time feature distributions shift along ``load_id``
    even when target lag autocorrelation is near zero (motivating Expanding-Window CV
    as the primary model-selection criterion).
    """
    num_ids = extract_numeric_load_id(train_df[ID_COL])
    order = np.argsort(num_ids, kind="mergesort")
    sorted_df = train_df.iloc[order].reset_index(drop=True)
    idx_blocks = np.array_split(np.arange(len(sorted_df)), n_blocks)

    numeric_cols = ("load_weight_lbs", "lane_distance_miles", "hours_to_pickup")
    cat_cols = (
        "origin_market",
        "destination_market",
        "equipment_type",
        "day_of_week_posted",
        "shipper_tier",
    )

    numeric_drift: dict[str, Any] = {}
    for col in numeric_cols:
        full_vals = pd.to_numeric(sorted_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        full_std = float(np.std(full_vals)) if len(full_vals) > 1 else 1.0
        block_means = [
            float(pd.to_numeric(sorted_df.iloc[idx][col], errors="coerce").mean())
            for idx in idx_blocks
        ]
        block_miss_pct = [
            float(sorted_df.iloc[idx][col].isna().mean() * 100.0)
            for idx in idx_blocks
        ]
        max_mean_delta = float(max(block_means) - min(block_means))
        numeric_drift[col] = {
            "block_means": block_means,
            "block_missing_pct": block_miss_pct,
            "max_mean_delta": max_mean_delta,
            "max_standardized_shift_sd": float(max_mean_delta / max(full_std, 1e-12)),
            "max_missing_pp_shift": float(max(block_miss_pct) - min(block_miss_pct)),
        }

    categorical_drift: dict[str, Any] = {}
    for col in cat_cols:
        series = sorted_df[col].fillna("<missing>").astype(str)
        levels = sorted(series.unique().tolist())
        counts = np.zeros((n_blocks, len(levels)), dtype=np.float64)
        for b_idx, idx in enumerate(idx_blocks):
            vc = series.iloc[idx].value_counts()
            for l_idx, lvl in enumerate(levels):
                counts[b_idx, l_idx] = float(vc.get(lvl, 0))
        row_totals = counts.sum(axis=1, keepdims=True)
        col_totals = counts.sum(axis=0, keepdims=True)
        total = float(counts.sum())
        expected = (row_totals @ col_totals) / max(total, 1.0)
        valid = expected > 0.0
        chi2_stat = float(np.sum(((counts[valid] - expected[valid]) ** 2) / expected[valid]))
        df_chi2 = int((n_blocks - 1) * (len(levels) - 1))

        # Track dominant level share shift & early-vs-late total variation distance (TVD)
        probs = counts / np.maximum(row_totals, 1.0)
        top_idx = int(np.argmax(col_totals[0]))
        top_level = levels[top_idx]
        top_shares_pct = [float(probs[b, top_idx] * 100.0) for b in range(n_blocks)]
        early_vs_late_tvd = float(0.5 * np.sum(np.abs(probs[-1] - probs[0])))
        categorical_drift[col] = {
            "dominant_level": top_level,
            "dominant_block_share_pct": top_shares_pct,
            "dominant_share_pp_range": float(max(top_shares_pct) - min(top_shares_pct)),
            "block1_vs_block5_tvd": early_vs_late_tvd,
            "chi2_stat": chi2_stat,
            "chi2_df": df_chi2,
        }

    # Verify all 8 quote-time features were audited
    audited = set(numeric_drift) | set(categorical_drift)
    missing_audit = [c for c in QUOTE_TIME_FEATURES if c not in audited]
    if missing_audit:
        raise RuntimeError(f"Un-audited quote-time features in drift check: {missing_audit}")

    return {
        "n_train": int(len(sorted_df)),
        "n_blocks": int(n_blocks),
        "numeric_drift": numeric_drift,
        "categorical_drift": categorical_drift,
    }


def paired_bootstrap_metric_diff(
    y_true: np.ndarray | pd.Series,
    pred_baseline: np.ndarray | pd.Series,
    pred_candidate: np.ndarray | pd.Series,
    *,
    metric: str = "rmse",
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, float]:
    """Paired bootstrap CI for ``metric(candidate) - metric(baseline)`` (negative = better)."""
    yt = np.asarray(y_true, dtype=np.float64)
    pa = np.asarray(pred_baseline, dtype=np.float64)
    pb = np.asarray(pred_candidate, dtype=np.float64)
    n = len(yt)
    if not (len(pa) == len(pb) == n) or n == 0:
        raise ValueError("y_true, pred_baseline, and pred_candidate must be non-empty and same length.")

    def _eval_vec(y_s: np.ndarray, p_s: np.ndarray) -> float:
        err = p_s - y_s
        if metric == "rmse":
            return float(np.sqrt(np.mean(err ** 2)))
        if metric == "mae":
            return float(np.mean(np.abs(err)))
        if metric == "p90_abs_err":
            return float(np.quantile(np.abs(err), 0.90))
        raise ValueError(f"Unsupported bootstrap metric: {metric!r}")

    observed_diff = _eval_vec(yt, pb) - _eval_vec(yt, pa)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    if metric == "rmse":
        sq_a = (pa - yt) ** 2
        sq_b = (pb - yt) ** 2
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            diffs[i] = np.sqrt(np.mean(sq_b[idx])) - np.sqrt(np.mean(sq_a[idx]))
    elif metric == "mae":
        abs_a = np.abs(pa - yt)
        abs_b = np.abs(pb - yt)
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            diffs[i] = np.mean(abs_b[idx]) - np.mean(abs_a[idx])
    else:
        abs_a = np.abs(pa - yt)
        abs_b = np.abs(pb - yt)
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            diffs[i] = np.quantile(abs_b[idx], 0.90) - np.quantile(abs_a[idx], 0.90)

    return {
        "metric": metric,
        "n": int(n),
        "n_boot": int(n_boot),
        "observed_diff": float(observed_diff),
        "ci_low_95": float(np.quantile(diffs, 0.025)),
        "ci_high_95": float(np.quantile(diffs, 0.975)),
        "prob_candidate_better": float(np.mean(diffs < 0.0)),
    }
