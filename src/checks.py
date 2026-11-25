"""Data-quality checks and model-free association tests.

Nothing here fits a model. Run `python -m src.checks` for a plain-text audit of
the training file; the notebook uses the same functions and adds the plots.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import (
    CATEGORICAL_FEATURES,
    ID_COL,
    NUMERIC_FEATURES,
    POST_OUTCOME_COLUMNS,
    QUOTE_TIME_FEATURES,
    TARGET,
    TARGET_DOCUMENTED_RANGE,
    URGENT_HOURS,
    load_train,
    split_train_validation,
)

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Missing count and share per column, worst first."""
    n = df.isna().sum()
    out = pd.DataFrame({"n_missing": n, "pct_missing": (100 * n / len(df)).round(2)})
    return out.sort_values("n_missing", ascending=False)


def target_outside_documented_range(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose target falls outside the range the data dictionary states."""
    lo, hi = TARGET_DOCUMENTED_RANGE
    return df.loc[(df[TARGET] < lo) | (df[TARGET] > hi), [ID_COL, TARGET]].sort_values(TARGET)


def category_balance(df: pd.DataFrame) -> pd.DataFrame:
    """How concentrated each categorical column is (shares exclude missing values)."""
    rows = []
    for col in [c for c in CATEGORICAL_FEATURES if c in df.columns]:
        counts = df[col].value_counts()
        if counts.empty:
            rows.append(
                {
                    "column": col,
                    "n_levels": 0,
                    "top_level": "<none>",
                    "top_share_pct": 0.0,
                    "smallest_level": "<none>",
                    "smallest_level_rows": 0,
                }
            )
            continue
        rows.append(
            {
                "column": col,
                "n_levels": len(counts),
                "top_level": counts.index[0],
                "top_share_pct": round(100 * counts.iloc[0] / counts.sum(), 1),
                "smallest_level": counts.index[-1],
                "smallest_level_rows": int(counts.iloc[-1]),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "n_levels",
                "top_level",
                "top_share_pct",
                "smallest_level",
                "smallest_level_rows",
            ]
        )
    return pd.DataFrame(rows).set_index("column")


def lane_distance_by_lane_type(df: pd.DataFrame) -> pd.DataFrame:
    """Distance summary for lanes that stay inside one market vs. lanes that cross markets."""
    known = df.dropna(subset=["origin_market", "destination_market", "lane_distance_miles"])
    lane_type = np.where(
        known["origin_market"] == known["destination_market"], "same market", "cross market"
    )
    return known.groupby(lane_type)["lane_distance_miles"].describe().round(0)


def correlation_ratio(codes: np.ndarray, y: np.ndarray) -> float:
    """Eta squared: share of the variance of y explained by group means (0..1)."""
    if len(y) <= 1 or len(codes) != len(y):
        return 0.0
    tss = float(((y - y.mean()) ** 2).sum())
    if tss <= 0.0 or not np.isfinite(tss):
        return 0.0
    n = np.bincount(codes)
    valid = n > 0
    group_mean = np.zeros(len(n), dtype=float)
    group_mean[valid] = np.bincount(codes, weights=y)[valid] / n[valid]
    return float((n[valid] * (group_mean[valid] - y.mean()) ** 2).sum() / tss)


def association_with_target(
    df: pd.DataFrame, columns: list[str], n_perm: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """Strength of association between each column and the target, with a permutation p-value.

    Categorical columns: eta squared (missing treated as its own level).
    Numeric columns: Spearman rank correlation on rows where the value is present.
    The p-value is the share of target shuffles whose statistic is at least as extreme.
    """
    rng = np.random.default_rng(seed)
    known_categorical = set(CATEGORICAL_FEATURES + POST_OUTCOME_COLUMNS)
    rows = []
    for col in columns:
        is_numeric = col in NUMERIC_FEATURES or (
            col not in known_categorical
            and pd.api.types.is_numeric_dtype(df[col])
            and not pd.api.types.is_bool_dtype(df[col])
        )
        if is_numeric:
            measure = "spearman_rho"
            present = df[col].notna() & df[TARGET].notna()
            if int(present.sum()) < 2:
                stat = 0.0
                p_val = 1.0
            else:
                x = df.loc[present, col].rank().to_numpy(dtype=float, copy=True)
                y = df.loc[present, TARGET].rank().to_numpy(dtype=float, copy=True)
                if np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
                    stat = 0.0
                    p_val = 1.0
                else:
                    stat = float(np.corrcoef(x, y)[0, 1])
                    null = np.array(
                        [np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(n_perm)]
                    )
                    extreme = np.abs(null) >= abs(stat)
                    p_val = float((extreme.sum() + 1) / (n_perm + 1))
        else:
            measure = "eta_squared"
            codes = pd.factorize(df[col].fillna("<missing>"))[0]
            y = df[TARGET].to_numpy(dtype=float, copy=True)
            tss = float(((y - y.mean()) ** 2).sum()) if len(y) >= 2 else 0.0
            if len(y) < 2 or tss <= 0.0 or len(np.unique(codes)) < 2:
                stat = 0.0
                p_val = 1.0
            else:
                stat = correlation_ratio(codes, y)
                null = np.array(
                    [correlation_ratio(codes, rng.permutation(y)) for _ in range(n_perm)]
                )
                extreme = null >= stat
                p_val = float((extreme.sum() + 1) / (n_perm + 1))
        rows.append(
            {
                "column": col,
                "measure": measure,
                "value": round(stat, 4),
                # +1 correction so a p-value is never reported as exactly zero
                "perm_p_value": round(p_val, 4),
            }
        )
    return pd.DataFrame(rows).set_index("column")


def missingness_association_with_target(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    n_perm: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Strength of association between each column's missingness indicator and the target."""
    if columns is None:
        columns = [c for c in FEATURES + POST_OUTCOME_COLUMNS if c in df.columns]
    rng = np.random.default_rng(seed)
    y = df[TARGET].to_numpy(dtype=float, copy=True)
    tss = float(((y - y.mean()) ** 2).sum()) if len(y) >= 2 else 0.0
    rows = []
    for col in columns:
        is_missing = df[col].isna().astype(int).to_numpy()
        n_miss = int(is_missing.sum())
        if n_miss == 0 or n_miss == len(df) or len(y) < 2 or tss <= 0.0:
            stat = 0.0
            p_val = 1.0
        else:
            stat = correlation_ratio(is_missing, y)
            null = np.array([correlation_ratio(is_missing, rng.permutation(y)) for _ in range(n_perm)])
            p_val = float((null >= stat).sum() + 1) / (n_perm + 1)
        rows.append(
            {
                "column": col,
                "n_missing": n_miss,
                "measure": "eta_squared",
                "value": round(stat, 4),
                "perm_p_value": round(p_val, 4),
            }
        )
    return pd.DataFrame(rows).set_index("column")


def audit(df: pd.DataFrame) -> pd.DataFrame:
    """Headline data-quality facts about the training file, one row per check."""
    lo, hi = TARGET_DOCUMENTED_RANGE
    n_rows = len(df)
    feat_cols = [c for c in FEATURES if c in df.columns]
    qt_cols = [c for c in QUOTE_TIME_FEATURES if c in df.columns]
    feat_missing_row = (
        df[feat_cols].isna().any(axis=1) if feat_cols else pd.Series(False, index=df.index)
    )
    qt_missing_row = (
        df[qt_cols].isna().any(axis=1) if qt_cols else pd.Series(False, index=df.index)
    )
    if {"origin_market", "destination_market"}.issubset(df.columns):
        known_lane = df.dropna(subset=["origin_market", "destination_market"])
        same_market = known_lane[known_lane["origin_market"] == known_lane["destination_market"]]
        n_pairs_seen = known_lane.groupby(["origin_market", "destination_market"]).ngroups
        n_possible_pairs = int(df["origin_market"].nunique() * df["destination_market"].nunique())
    else:
        same_market = df.iloc[0:0]
        n_pairs_seen = 0
        n_possible_pairs = 0

    same_max_raw = (
        same_market["lane_distance_miles"].max()
        if "lane_distance_miles" in same_market.columns and len(same_market) > 0
        else np.nan
    )
    same_max = int(same_max_raw) if pd.notna(same_max_raw) else None

    dup_id = int(df[ID_COL].duplicated().sum()) if ID_COL in df.columns else 0
    non_id_cols = [c for c in df.columns if c != ID_COL]
    dup_rows = int(df[non_id_cols].duplicated().sum()) if non_id_cols else 0
    below_min = int((df[TARGET] < lo).sum()) if TARGET in df.columns else 0
    above_max = int((df[TARGET] > hi).sum()) if TARGET in df.columns else 0
    urgent_n = (
        int((df["hours_to_pickup"] < URGENT_HOURS).sum()) if "hours_to_pickup" in df.columns else 0
    )
    hours_miss = int(df["hours_to_pickup"].isna().sum()) if "hours_to_pickup" in df.columns else 0
    zero_bids = (
        int((df["carrier_bids_received"] == 0).sum())
        if "carrier_bids_received" in df.columns
        else 0
    )

    checks = [
        ("rows", n_rows),
        ("duplicate load_id", dup_id),
        ("duplicate rows ignoring load_id", dup_rows),
        ("rows with >= 1 missing feature", int(feat_missing_row.sum())),
        (
            "pct rows with >= 1 missing feature",
            round(100 * float(feat_missing_row.mean()), 1) if n_rows > 0 else 0.0,
        ),
        ("rows with >= 1 missing quote-time feature", int(qt_missing_row.sum())),
        (
            "pct rows with >= 1 missing quote-time feature",
            round(100 * float(qt_missing_row.mean()), 1) if n_rows > 0 else 0.0,
        ),
        (f"target below documented min {lo}", below_min),
        (f"target above documented max {hi}", above_max),
        (f"urgent loads (hours_to_pickup < {URGENT_HOURS:g})", urgent_n),
        ("loads with hours_to_pickup missing", hours_miss),
        ("loads with zero carrier bids but an agreed rate", zero_bids),
        ("origin-destination market pairs seen", f"{n_pairs_seen} of {n_possible_pairs}"),
        ("max distance on a same-market lane (miles)", same_max),
    ]
    return pd.DataFrame(checks, columns=["check", "value"]).set_index("check")


def main() -> None:
    df = load_train(include_post_outcome=True)
    with pd.option_context("display.width", 120, "display.max_colwidth", 60):
        print("== Audit of the training file ==")
        print(audit(df).to_string(), "\n")
        print("== Missing values ==")
        print(missingness(df).to_string(), "\n")
        print("== Categorical balance ==")
        print(category_balance(df).to_string(), "\n")
        print("== Lane distance: same-market vs cross-market ==")
        print(lane_distance_by_lane_type(df).to_string(), "\n")
        # Anything that relates features to the target uses the train split only,
        # so the validation split stays an honest check on decisions made from it.
        train, _ = split_train_validation(df)
        print("== Association with the target (train split only, no model) ==")
        print(association_with_target(train, FEATURES + POST_OUTCOME_COLUMNS).to_string(), "\n")
        print("== Missingness association with the target (train split only, no model) ==")
        print(missingness_association_with_target(train, FEATURES + POST_OUTCOME_COLUMNS).to_string())


if __name__ == "__main__":
    main()
