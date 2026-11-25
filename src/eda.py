"""Exploratory data analysis and price-deviation ranking helpers.

Pure numpy/pandas implementation (no scipy, scikit-learn, or seaborn) built
on top of the data contracts in ``src.data`` and variance-ratio helpers in
``src.checks``. All target-linked summaries, correlation checks, and feature
rankings must be run on the training split only.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.checks import correlation_ratio
from src.data import (
    CATEGORICAL_FEATURES,
    ID_COL,
    NUMERIC_FEATURES,
    POST_OUTCOME_COLUMNS,
    QUOTE_TIME_FEATURES,
    SEED,
    TARGET,
    TARGET_DOCUMENTED_RANGE,
    TIMING_SUSPECT_COLUMNS,
    URGENT_HOURS,
    pickup_regime,
)

MISSING_SENTINEL = "<missing>"

DOMAIN_GROUPS: dict[str, str] = {
    "load_weight_lbs": "Load",
    "equipment_type": "Load",
    "origin_market": "Lane",
    "destination_market": "Lane",
    "lane_distance_miles": "Lane",
    "hours_to_pickup": "Carrier / Posting",
    "day_of_week_posted": "Carrier / Posting",
    "shipper_tier": "Carrier / Posting",
    "carrier_bids_received": "Timing-Suspect",
    "finance_settlement_code": "Post-Outcome Leakage",
    TARGET: "Target",
    ID_COL: "Identifier",
}


def _feature_role(col: str) -> str:
    if col in QUOTE_TIME_FEATURES:
        return "quote_time"
    if col in TIMING_SUSPECT_COLUMNS:
        return "timing_suspect"
    if col in POST_OUTCOME_COLUMNS:
        return "post_outcome"
    if col == TARGET:
        return "target"
    if col == ID_COL:
        return "identifier"
    return "other"


def _safe_eta_squared(codes: np.ndarray, values: np.ndarray) -> float:
    """Compute eta^2 safely, returning 0.0 for single-group or zero-variance inputs."""
    if len(values) < 2 or len(codes) != len(values):
        return 0.0
    if int(codes.max()) == int(codes.min()):
        return 0.0
    sst = float(((values - values.mean()) ** 2).sum())
    if sst <= 0.0:
        return 0.0
    eta = correlation_ratio(codes, values)
    return float(np.clip(eta, 0.0, 1.0))


def _as_category_labels(series: pd.Series) -> pd.Series:
    """Convert any Series to string labels with explicit '<missing>' sentinel."""
    obj = series.astype("object")
    return obj.where(series.notna(), MISSING_SENTINEL).astype(str)


def _discretize_series(series: pd.Series, n_bins: int = 5) -> pd.Series:
    """Discretize a numeric series into <= n_bins quantile/width bins plus '<missing>'."""
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return _as_category_labels(series)

    num = pd.to_numeric(series, errors="coerce").astype(float)
    valid_mask = num.notna() & np.isfinite(num)
    labels = pd.Series(MISSING_SENTINEL, index=series.index, dtype="object")
    if not valid_mask.any():
        return labels.astype(str)

    valid_vals = num.loc[valid_mask]
    n_uniq = int(valid_vals.nunique(dropna=True))
    if n_uniq <= n_bins:
        labels.loc[valid_mask] = valid_vals.astype(str).to_numpy()
        return labels.astype(str)

    try:
        binned = pd.qcut(valid_vals, q=n_bins, duplicates="drop")
        if binned.nunique(dropna=True) < 2:
            raise ValueError("qcut collapsed below 2 bins")
    except ValueError:
        try:
            binned = pd.cut(valid_vals, bins=min(n_bins, n_uniq), duplicates="drop")
        except ValueError:
            labels.loc[valid_mask] = valid_vals.astype(str).to_numpy()
            return labels.astype(str)

    labels.loc[valid_mask] = binned.astype(str).to_numpy()
    return labels.astype(str)


def pearson_corr(x: pd.Series, y: pd.Series) -> float:
    """Compute pure numpy/pandas Pearson correlation on finite aligned pairs."""
    if not isinstance(x, pd.Series):
        x = pd.Series(x)
    if not isinstance(y, pd.Series):
        y = pd.Series(y)
    if not x.index.equals(y.index):
        x, y = x.align(y, join="inner")
    if len(x) < 2:
        return float("nan")

    x_num = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    y_num = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(x_num) & np.isfinite(y_num)
    if int(mask.sum()) < 2:
        return float("nan")

    xv = x_num[mask]
    yv = y_num[mask]
    dx = xv - xv.mean()
    dy = yv - yv.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom == 0.0:
        return float("nan")
    return float(np.clip(np.dot(dx, dy) / denom, -1.0, 1.0))


def spearman_rank_corr(x: pd.Series, y: pd.Series) -> float:
    """Compute pure numpy/pandas Spearman rank correlation with average tie-breaking.

    Aligns mismatched indices via inner join, coerces values to numeric, filters
    to finite pairs, and returns NaN when fewer than 2 valid pairs remain or
    either ranked vector has zero variance.
    """
    if not isinstance(x, pd.Series):
        x = pd.Series(x)
    if not isinstance(y, pd.Series):
        y = pd.Series(y)
    if not x.index.equals(y.index):
        x, y = x.align(y, join="inner")
    if len(x) < 2:
        return float("nan")

    x_num = pd.to_numeric(x, errors="coerce")
    y_num = pd.to_numeric(y, errors="coerce")
    mask = np.isfinite(x_num.to_numpy(dtype=float)) & np.isfinite(y_num.to_numpy(dtype=float))
    if int(mask.sum()) < 2:
        return float("nan")

    rx = x_num.loc[mask].rank(method="average").to_numpy(dtype=float)
    ry = y_num.loc[mask].rank(method="average").to_numpy(dtype=float)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom == 0.0:
        return float("nan")
    return float(np.clip(np.dot(dx, dy) / denom, -1.0, 1.0))


def cramers_v(x: pd.Series, y: pd.Series, bias_corrected: bool = True) -> float:
    """Compute Cramér's V treating missing values as an explicit '<missing>' level.

    Applies the Bergsma (2013) finite-sample bias correction by default, falling
    back safely to the standard denominator when n <= max(r, k). Returns NaN on
    empty aligned inputs and 0.0 for degenerate 1xK / 1x1 tables.
    """
    if not isinstance(x, pd.Series):
        x = pd.Series(x)
    if not isinstance(y, pd.Series):
        y = pd.Series(y)
    if not x.index.equals(y.index):
        x, y = x.align(y, join="inner")
    n = len(x)
    if n == 0:
        return float("nan")

    xs = _as_category_labels(x)
    ys = _as_category_labels(y)
    table = pd.crosstab(xs, ys)
    r, k = table.shape
    if min(r, k) <= 1:
        return 0.0

    observed = table.to_numpy(dtype=float)
    row_sums = observed.sum(axis=1, keepdims=True)
    col_sums = observed.sum(axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / float(n)
    nonzero = expected > 0.0
    chi2 = float(np.sum(((observed[nonzero] - expected[nonzero]) ** 2) / expected[nonzero]))
    phi2 = chi2 / float(n)

    if not bias_corrected:
        denom = float(min(r - 1, k - 1))
        if denom <= 0.0:
            return 0.0
        return float(np.clip(np.sqrt(max(0.0, phi2) / denom), 0.0, 1.0))

    if n <= 1:
        return 0.0
    phi2_corr = max(0.0, phi2 - float((r - 1) * (k - 1)) / float(n - 1))
    r_corr = float(r) - float((r - 1) ** 2) / float(n - 1)
    k_corr = float(k) - float((k - 1) ** 2) / float(n - 1)
    denom_corr = min(r_corr - 1.0, k_corr - 1.0)
    if denom_corr <= 0.0:
        denom_std = float(min(r - 1, k - 1))
        if denom_std <= 0.0:
            return 0.0
        return float(np.clip(np.sqrt(max(0.0, phi2) / denom_std), 0.0, 1.0))
    return float(np.clip(np.sqrt(phi2_corr / denom_corr), 0.0, 1.0))


def domain_feature_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize dataset columns grouped into Load, Lane, Carrier / Posting, and metadata roles."""
    rows: list[dict[str, object]] = []
    n_rows = len(df)
    for col in df.columns:
        s = df[col]
        n_miss = int(s.isna().sum())
        pct_miss = round(100.0 * n_miss / n_rows, 2) if n_rows > 0 else 0.0
        n_uniq = int(s.nunique(dropna=True))
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            non_null = pd.to_numeric(s, errors="coerce").dropna()
            if len(non_null) > 0:
                summary = (
                    f"min={non_null.min():,.2f}, med={non_null.median():,.2f}, max={non_null.max():,.2f}"
                )
            else:
                summary = "all missing"
        else:
            vc = s.dropna().value_counts()
            if len(vc) > 0:
                top_pct = 100.0 * vc.iloc[0] / vc.sum()
                summary = f"top={vc.index[0]} ({top_pct:.1f}% of known)"
            else:
                summary = "all missing"
        rows.append(
            {
                "column": col,
                "domain_group": DOMAIN_GROUPS.get(col, "Other"),
                "role": _feature_role(col),
                "dtype": str(s.dtype),
                "n_missing": n_miss,
                "pct_missing": pct_miss,
                "n_unique": n_uniq,
                "summary": summary,
            }
        )
    return pd.DataFrame(rows).set_index("column")


def numeric_correlation_matrix(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    method: str = "spearman",
) -> pd.DataFrame:
    """Compute a pairwise numeric correlation matrix without scipy."""
    if method not in {"spearman", "pearson"}:
        raise ValueError(f"Unsupported correlation method '{method}'. Expected 'spearman' or 'pearson'.")
    cols = list(columns) if columns is not None else [c for c in NUMERIC_FEATURES if c in df.columns]
    corr_fn = spearman_rank_corr if method == "spearman" else pearson_corr
    k = len(cols)
    mat = np.full((k, k), np.nan, dtype=float)
    for i in range(k):
        for j in range(i, k):
            val = corr_fn(df[cols[i]], df[cols[j]])
            mat[i, j] = val
            mat[j, i] = val
    return pd.DataFrame(mat, index=cols, columns=cols)


def categorical_cramers_v_matrix(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    bias_corrected: bool = True,
) -> pd.DataFrame:
    """Compute a symmetric Cramér's V matrix across categorical columns."""
    cols = list(columns) if columns is not None else [c for c in CATEGORICAL_FEATURES if c in df.columns]
    k = len(cols)
    mat = np.full((k, k), np.nan, dtype=float)
    for i in range(k):
        for j in range(i, k):
            val = cramers_v(df[cols[i]], df[cols[j]], bias_corrected=bias_corrected)
            mat[i, j] = val
            mat[j, i] = val
    return pd.DataFrame(mat, index=cols, columns=cols)


def numeric_categorical_eta_matrix(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
) -> pd.DataFrame:
    """Compute eta^2 (variance of numeric feature explained by categorical levels)."""
    num_list = list(numeric_cols)
    cat_list = list(categorical_cols)
    mat = np.zeros((len(num_list), len(cat_list)), dtype=float)
    for i, ncol in enumerate(num_list):
        y_num = pd.to_numeric(df[ncol], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(y_num)
        y_valid = y_num[valid]
        for j, ccol in enumerate(cat_list):
            if int(valid.sum()) < 2:
                mat[i, j] = float("nan")
                continue
            cats = _as_category_labels(df.loc[valid, ccol])
            codes = pd.factorize(cats)[0]
            mat[i, j] = _safe_eta_squared(codes, y_valid)
    return pd.DataFrame(mat, index=num_list, columns=cat_list)


def missingness_correlation_summary(
    df: pd.DataFrame,
    features: Sequence[str] | None = None,
    target: str = TARGET,
) -> dict[str, pd.DataFrame]:
    """Summarize pairwise missingness indicator correlations and target/deviation links."""
    feat_list = list(features) if features is not None else [
        c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES + POST_OUTCOME_COLUMNS if c in df.columns
    ]
    missing_cols = [c for c in feat_list if int(df[c].isna().sum()) > 0]
    if not missing_cols:
        return {
            "indicator_corr": pd.DataFrame(),
            "target_corr": pd.DataFrame(
                columns=[
                    "n_missing",
                    "pct_missing",
                    "corr_target",
                    "eta_squared_target",
                    "corr_abs_dev",
                    "eta_squared_abs_dev",
                ]
            ),
        }

    indicators = pd.DataFrame(
        {c: df[c].isna().astype(int) for c in missing_cols},
        index=df.index,
    )
    ind_corr = numeric_correlation_matrix(indicators, missing_cols, method="pearson")

    has_target = target in df.columns
    if has_target:
        y_all = pd.to_numeric(df[target], errors="coerce")
        finite_y = y_all.notna() & np.isfinite(y_all.to_numpy(dtype=float))
        y_valid = y_all.loc[finite_y].to_numpy(dtype=float)
        med = float(np.median(y_valid)) if len(y_valid) > 0 else float("nan")
        abs_dev_series = (y_all - med).abs() if len(y_valid) > 0 else pd.Series(np.nan, index=df.index)
        abs_valid = abs_dev_series.loc[finite_y].to_numpy(dtype=float)

    rows: list[dict[str, object]] = []
    n_total = len(df)
    for col in missing_cols:
        ind = indicators[col]
        n_miss = int(ind.sum())
        row: dict[str, object] = {
            "column": col,
            "n_missing": n_miss,
            "pct_missing": round(100.0 * n_miss / n_total, 2) if n_total > 0 else 0.0,
            "corr_target": float("nan"),
            "eta_squared_target": float("nan"),
            "corr_abs_dev": float("nan"),
            "eta_squared_abs_dev": float("nan"),
        }
        if has_target and int(finite_y.sum()) >= 2:
            ind_valid = ind.loc[finite_y]
            codes = ind_valid.to_numpy(dtype=int)
            row["corr_target"] = pearson_corr(ind_valid, y_all.loc[finite_y])
            row["eta_squared_target"] = _safe_eta_squared(codes, y_valid)
            row["corr_abs_dev"] = pearson_corr(ind_valid, abs_dev_series.loc[finite_y])
            row["eta_squared_abs_dev"] = _safe_eta_squared(codes, abs_valid)
        rows.append(row)

    target_df = pd.DataFrame(rows).set_index("column")
    return {"indicator_corr": ind_corr, "target_corr": target_df}


def price_deviation_summary(
    train_df: pd.DataFrame,
    group_col: str,
    target: str = TARGET,
    high_rate_threshold: float = 7.0,
) -> pd.DataFrame:
    """Summarize level and price-deviation dispersion across slices of train_df."""
    if target not in train_df.columns:
        raise KeyError(f"Target column '{target}' not found in train_df.")
    if group_col not in train_df.columns:
        raise KeyError(f"Group column '{group_col}' not found in train_df.")

    y_raw = pd.to_numeric(train_df[target], errors="coerce")
    valid = y_raw.notna() & np.isfinite(y_raw.to_numpy(dtype=float))
    df_valid = train_df.loc[valid].copy()
    y = y_raw.loc[valid].to_numpy(dtype=float)
    if len(y) == 0:
        return pd.DataFrame()

    train_median = float(np.median(y))
    s = df_valid[group_col]
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and int(s.nunique(dropna=True)) > 12:
        groups = _discretize_series(s, n_bins=5)
    else:
        groups = _as_category_labels(s)

    work = pd.DataFrame(
        {
            "group": groups.to_numpy(),
            "y": y,
            "abs_dev": np.abs(y - train_median),
            "signed_dev": y - train_median,
        }
    )

    n_total = len(work)
    rows: list[dict[str, object]] = []
    for grp, part in work.groupby("group", sort=True):
        yv = part["y"].to_numpy(dtype=float)
        grp_med = float(np.median(yv))
        q25, q75 = np.quantile(yv, [0.25, 0.75])
        rows.append(
            {
                "group": grp,
                "n": int(len(yv)),
                "share_pct": round(100.0 * len(yv) / n_total, 2),
                "mean": float(np.mean(yv)),
                "median": grp_med,
                "std": float(np.std(yv, ddof=1)) if len(yv) > 1 else 0.0,
                "iqr": float(q75 - q25),
                "mad_around_group_median": float(np.mean(np.abs(yv - grp_med))),
                "mean_abs_dev": float(part["abs_dev"].mean()),
                "mean_signed_dev": float(part["signed_dev"].mean()),
                "median_signed_dev": float(part["signed_dev"].median()),
                "pct_high_rate": float(100.0 * np.mean(yv > high_rate_threshold)),
            }
        )
    out = pd.DataFrame(rows).set_index("group")
    return out.sort_values("n", ascending=False)


def anomaly_summary(train_df: pd.DataFrame, target: str = TARGET) -> dict[str, pd.DataFrame]:
    """Summarize pricing anomalies and conditional deviations strictly on train_df."""
    if target not in train_df.columns:
        raise KeyError(f"Target column '{target}' not found in train_df.")

    lo, hi = TARGET_DOCUMENTED_RANGE
    y_num = pd.to_numeric(train_df[target], errors="coerce")
    valid = y_num.notna() & np.isfinite(y_num.to_numpy(dtype=float))
    df = train_df.loc[valid].copy()
    y = y_num.loc[valid].to_numpy(dtype=float)
    train_median = float(np.median(y)) if len(y) > 0 else float("nan")
    abs_dev = np.abs(y - train_median)

    # 1. Target out-of-range rows
    out_mask = (df[target] < lo) | (df[target] > hi)
    cols_keep = [
        c
        for c in [
            ID_COL,
            target,
            "equipment_type",
            "origin_market",
            "destination_market",
            "lane_distance_miles",
            "hours_to_pickup",
            "carrier_bids_received",
        ]
        if c in df.columns
    ]
    outliers = df.loc[out_mask, cols_keep].copy()
    if len(outliers) > 0:
        outliers["bound_side"] = np.where(outliers[target] < lo, "below_min", "above_max")
        outliers = outliers.sort_values(target)

    # 2. Pickup regime summary
    if "hours_to_pickup" in df.columns:
        regime_df = df.assign(_pickup_regime=pickup_regime(df).to_numpy())
        pickup_tbl = price_deviation_summary(regime_df, "_pickup_regime", target=target)
    else:
        pickup_tbl = pd.DataFrame()

    # 3. Lane distance mismatch summary
    if {"origin_market", "destination_market", "lane_distance_miles"}.issubset(df.columns):
        lane_type = np.where(
            df["origin_market"].isna() | df["destination_market"].isna(),
            "missing_market",
            np.where(df["origin_market"] == df["destination_market"], "same_market", "cross_market"),
        )
        lane_work = pd.DataFrame(
            {
                "lane_type": lane_type,
                "dist": pd.to_numeric(df["lane_distance_miles"], errors="coerce"),
                "y": y,
                "abs_dev": abs_dev,
            }
        )
        lane_rows = []
        for lt, part in lane_work.groupby("lane_type", sort=True):
            d = part["dist"].dropna()
            lane_rows.append(
                {
                    "lane_type": lt,
                    "n": int(len(part)),
                    "n_with_distance": int(len(d)),
                    "dist_min": float(d.min()) if len(d) else float("nan"),
                    "dist_median": float(d.median()) if len(d) else float("nan"),
                    "dist_max": float(d.max()) if len(d) else float("nan"),
                    "rate_mean": float(part["y"].mean()),
                    "rate_median": float(part["y"].median()),
                    "mean_abs_dev": float(part["abs_dev"].mean()),
                }
            )
        lane_tbl = pd.DataFrame(lane_rows).set_index("lane_type")
    else:
        lane_tbl = pd.DataFrame()

    # 4. Implied total payout & rate stability across distance bands
    if "lane_distance_miles" in df.columns:
        dist = pd.to_numeric(df["lane_distance_miles"], errors="coerce")
        band = pd.cut(
            dist,
            bins=[0.0, 150.0, 750.0, 1500.0, 2200.0, np.inf],
            labels=["<150 mi", "150-750 mi", "750-1500 mi", "1500-2200 mi", ">2200 mi"],
            right=False,
        )
        band_str = band.astype("object").where(dist.notna(), MISSING_SENTINEL).astype(str)
        payout = dist * y_num.loc[valid]
        band_work = pd.DataFrame(
            {
                "distance_band": band_str.to_numpy(),
                "y": y,
                "abs_dev": abs_dev,
                "payout": payout.to_numpy(dtype=float),
            }
        )
        band_order = ["<150 mi", "150-750 mi", "750-1500 mi", "1500-2200 mi", ">2200 mi", MISSING_SENTINEL]
        band_rows = []
        for bname in [b for b in band_order if b in set(band_work["distance_band"])]:
            part = band_work[band_work["distance_band"] == bname]
            pv = part["payout"].dropna()
            band_rows.append(
                {
                    "distance_band": bname,
                    "n": int(len(part)),
                    "rate_mean": float(part["y"].mean()),
                    "rate_median": float(part["y"].median()),
                    "rate_std": float(part["y"].std(ddof=1)) if len(part) > 1 else 0.0,
                    "mean_abs_dev": float(part["abs_dev"].mean()),
                    "payout_min": float(pv.min()) if len(pv) else float("nan"),
                    "payout_median": float(pv.median()) if len(pv) else float("nan"),
                    "payout_max": float(pv.max()) if len(pv) else float("nan"),
                }
            )
        payout_tbl = pd.DataFrame(band_rows).set_index("distance_band")
    else:
        payout_tbl = pd.DataFrame()

    # 5. Zero-bid & urgent-bid anomalies (if timing-suspect column is present)
    if "carrier_bids_received" in df.columns:
        bids = pd.to_numeric(df["carrier_bids_received"], errors="coerce")
        bid_group = np.where(
            bids.isna(),
            MISSING_SENTINEL,
            np.where(bids == 0, "zero_bids", "positive_bids"),
        )
        bid_df = df.assign(_bid_group=bid_group)
        zero_bid_tbl = price_deviation_summary(bid_df, "_bid_group", target=target)
        if "hours_to_pickup" in df.columns:
            urgent_mask = pd.to_numeric(df["hours_to_pickup"], errors="coerce") < URGENT_HOURS
            urgent_cols = [c for c in [ID_COL, "hours_to_pickup", "carrier_bids_received", target] if c in df.columns]
            urgent_bid_tbl = df.loc[urgent_mask, urgent_cols].sort_values("hours_to_pickup")
        else:
            urgent_bid_tbl = pd.DataFrame()
    else:
        zero_bid_tbl = pd.DataFrame()
        urgent_bid_tbl = pd.DataFrame()

    return {
        "target_range_outliers": outliers,
        "pickup_regime_summary": pickup_tbl,
        "lane_distance_mismatch": lane_tbl,
        "implied_payout_by_distance_band": payout_tbl,
        "zero_bid_loads": zero_bid_tbl,
        "urgent_bid_anomalies": urgent_bid_tbl,
    }


def two_way_interaction_scan(
    train_df: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    target: str = TARGET,
    n_perm: int = 500,
    seed: int = SEED,
    n_bins: int = 4,
) -> pd.DataFrame:
    """Test two-way feature combinations against raw target and |y - median| via permutation."""
    if target not in train_df.columns:
        raise KeyError(f"Target column '{target}' not found in train_df.")

    pair_list = list(pairs)
    cols_expected = [
        "pair",
        "feature_a",
        "feature_b",
        "n_groups",
        "min_cell_n",
        "cells_under_10",
        "eta_squared_abs_dev",
        "perm_p_abs_dev",
        "eta_squared_raw",
        "perm_p_raw",
    ]
    if not pair_list:
        return pd.DataFrame(columns=cols_expected).set_index("pair")

    for col_a, col_b in pair_list:
        if col_a not in train_df.columns or col_b not in train_df.columns:
            raise KeyError(f"Interaction pair ({col_a}, {col_b}) references missing column.")

    y_raw = pd.to_numeric(train_df[target], errors="coerce")
    valid = y_raw.notna() & np.isfinite(y_raw.to_numpy(dtype=float))
    df_valid = train_df.loc[valid]
    y = y_raw.loc[valid].to_numpy(dtype=float)
    n_rows = len(y)
    if n_rows < 2:
        return pd.DataFrame(columns=cols_expected).set_index("pair")

    med = float(np.median(y))
    abs_dev = np.abs(y - med)
    rng = np.random.default_rng(seed)

    discretized: dict[str, pd.Series] = {}
    rows: list[dict[str, object]] = []
    for col_a, col_b in pair_list:
        if col_a not in discretized:
            discretized[col_a] = _discretize_series(df_valid[col_a], n_bins=n_bins)
        if col_b not in discretized:
            discretized[col_b] = _discretize_series(df_valid[col_b], n_bins=n_bins)

        combo = discretized[col_a] + " | " + discretized[col_b]
        codes = pd.factorize(combo)[0]
        counts = np.bincount(codes)
        eta_abs = _safe_eta_squared(codes, abs_dev)
        eta_raw = _safe_eta_squared(codes, y)

        if n_perm > 0 and len(counts) > 1:
            ge_abs = 0
            ge_raw = 0
            for _ in range(n_perm):
                perm = rng.permutation(n_rows)
                if _safe_eta_squared(codes, abs_dev[perm]) >= eta_abs:
                    ge_abs += 1
                if _safe_eta_squared(codes, y[perm]) >= eta_raw:
                    ge_raw += 1
            p_abs = float(ge_abs + 1) / float(n_perm + 1)
            p_raw = float(ge_raw + 1) / float(n_perm + 1)
        else:
            p_abs = float("nan")
            p_raw = float("nan")

        rows.append(
            {
                "pair": f"{col_a} x {col_b}",
                "feature_a": col_a,
                "feature_b": col_b,
                "n_groups": int(len(counts)),
                "min_cell_n": int(counts.min()) if len(counts) else 0,
                "cells_under_10": int((counts < 10).sum()),
                "eta_squared_abs_dev": eta_abs,
                "perm_p_abs_dev": p_abs,
                "eta_squared_raw": eta_raw,
                "perm_p_raw": p_raw,
            }
        )

    out = pd.DataFrame(rows).sort_values(
        ["eta_squared_abs_dev", "eta_squared_raw", "pair"],
        ascending=[False, False, True],
    )
    return out.set_index("pair")


def rank_price_deviation_features(
    train_df: pd.DataFrame,
    features: Sequence[str] = QUOTE_TIME_FEATURES,
    target: str = TARGET,
    n_bins: int = 5,
    n_perm: int = 2000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Rank candidate features by explanatory power over price deviation |y - median(y)|.

    Must be called on the training split only. Returns a DataFrame indexed by
    ``feature`` and sorted descending by ``eta_squared_abs_dev`` (tie-broken by
    ``mad_reduction_pct``, ``eta_squared_raw``, then ``feature`` ascending).
    """
    feat_list = list(features)
    if target not in train_df.columns:
        raise KeyError(f"Target column '{target}' not found in train_df.")
    missing_feats = [f for f in feat_list if f not in train_df.columns]
    if missing_feats:
        raise KeyError(f"Feature column(s) not found in train_df: {missing_feats}")

    cols_schema = [
        "rank",
        "role",
        "domain_group",
        "feature_type",
        "n_groups",
        "n_missing",
        "pct_missing",
        "eta_squared_abs_dev",
        "spearman_abs_dev",
        "eta_squared_raw",
        "spearman_raw",
        "mad_reduction_pct",
        "abs_dev_group_spread",
        "signed_dev_median_spread",
        "perm_p_value",
        "perm_p_raw",
    ]
    if not feat_list:
        empty = pd.DataFrame(columns=["feature"] + cols_schema).set_index("feature")
        return empty

    y_all = pd.to_numeric(train_df[target], errors="coerce")
    valid = y_all.notna() & np.isfinite(y_all.to_numpy(dtype=float))
    df_valid = train_df.loc[valid]
    y = y_all.loc[valid].to_numpy(dtype=float)
    n_rows = len(y)

    if n_rows < 2:
        rows = [
            {
                "feature": f,
                "rank": idx + 1,
                "role": _feature_role(f),
                "domain_group": DOMAIN_GROUPS.get(f, "Other"),
                "feature_type": "numeric"
                if pd.api.types.is_numeric_dtype(train_df[f])
                and not pd.api.types.is_bool_dtype(train_df[f])
                else "categorical",
                "n_groups": int(min(1, n_rows)),
                "n_missing": int(df_valid[f].isna().sum()),
                "pct_missing": round(100.0 * int(df_valid[f].isna().sum()) / n_rows, 2)
                if n_rows > 0
                else 0.0,
                "eta_squared_abs_dev": 0.0,
                "spearman_abs_dev": float("nan"),
                "eta_squared_raw": 0.0,
                "spearman_raw": float("nan"),
                "mad_reduction_pct": 0.0,
                "abs_dev_group_spread": 0.0,
                "signed_dev_median_spread": 0.0,
                "perm_p_value": float("nan"),
                "perm_p_raw": float("nan"),
            }
            for idx, f in enumerate(feat_list)
        ]
        return pd.DataFrame(rows).set_index("feature")[cols_schema]

    train_median = float(np.median(y))
    abs_dev = np.abs(y - train_median)
    signed_dev = y - train_median
    baseline_mad = float(np.mean(abs_dev))

    y_series = pd.Series(y, index=df_valid.index)
    abs_dev_series = pd.Series(abs_dev, index=df_valid.index)
    rng = np.random.default_rng(seed)

    rows = []
    for col in feat_list:
        s = df_valid[col]
        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if is_num:
            s_num = pd.to_numeric(s, errors="coerce")
            finite_feat = s_num.notna() & np.isfinite(s_num.to_numpy(dtype=float))
            n_missing = int((~finite_feat).sum())
            groups = _discretize_series(s_num, n_bins=n_bins)
            sp_abs = spearman_rank_corr(s_num, abs_dev_series)
            sp_raw = spearman_rank_corr(s_num, y_series)
        else:
            n_missing = int(s.isna().sum())
            groups = _as_category_labels(s)
            sp_abs = float("nan")
            sp_raw = float("nan")

        codes = pd.factorize(groups)[0]
        n_groups = int(codes.max()) + 1 if len(codes) > 0 else 0

        eta_abs = _safe_eta_squared(codes, abs_dev)
        eta_raw = _safe_eta_squared(codes, y)

        grp_frame = pd.DataFrame(
            {
                "g": codes,
                "y": y,
                "abs_dev": abs_dev,
                "signed_dev": signed_dev,
            }
        )
        cond_abs_sum = 0.0
        grp_abs_means: list[float] = []
        grp_signed_meds: list[float] = []
        for _, part in grp_frame.groupby("g", sort=False):
            py = part["y"].to_numpy(dtype=float)
            pmed = float(np.median(py))
            cond_abs_sum += float(np.abs(py - pmed).sum())
            grp_abs_means.append(float(part["abs_dev"].mean()))
            grp_signed_meds.append(float(part["signed_dev"].median()))

        cond_mad = cond_abs_sum / float(n_rows)
        if baseline_mad > 0.0:
            mad_red_pct = 100.0 * (baseline_mad - cond_mad) / baseline_mad
        else:
            mad_red_pct = 0.0

        abs_spread = float(max(grp_abs_means) - min(grp_abs_means)) if grp_abs_means else 0.0
        sig_spread = float(max(grp_signed_meds) - min(grp_signed_meds)) if grp_signed_meds else 0.0

        if n_perm > 0 and n_groups > 1:
            ge_abs = 0
            ge_raw = 0
            for _ in range(n_perm):
                perm = rng.permutation(n_rows)
                if _safe_eta_squared(codes, abs_dev[perm]) >= eta_abs:
                    ge_abs += 1
                if _safe_eta_squared(codes, y[perm]) >= eta_raw:
                    ge_raw += 1
            p_abs = float(ge_abs + 1) / float(n_perm + 1)
            p_raw = float(ge_raw + 1) / float(n_perm + 1)
        elif n_perm > 0:
            p_abs = 1.0
            p_raw = 1.0
        else:
            p_abs = float("nan")
            p_raw = float("nan")

        rows.append(
            {
                "feature": col,
                "role": _feature_role(col),
                "domain_group": DOMAIN_GROUPS.get(col, "Other"),
                "feature_type": "numeric" if is_num else "categorical",
                "n_groups": n_groups,
                "n_missing": n_missing,
                "pct_missing": round(100.0 * n_missing / float(n_rows), 2),
                "eta_squared_abs_dev": eta_abs,
                "spearman_abs_dev": sp_abs,
                "eta_squared_raw": eta_raw,
                "spearman_raw": sp_raw,
                "mad_reduction_pct": mad_red_pct,
                "abs_dev_group_spread": abs_spread,
                "signed_dev_median_spread": sig_spread,
                "perm_p_value": p_abs,
                "perm_p_raw": p_raw,
            }
        )

    out = pd.DataFrame(rows).sort_values(
        ["eta_squared_abs_dev", "mad_reduction_pct", "eta_squared_raw", "feature"],
        ascending=[False, False, False, True],
    )
    out.insert(0, "rank", np.arange(1, len(out) + 1, dtype=int))
    return out.set_index("feature")[cols_schema]
