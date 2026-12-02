"""Leakage-proof Week 3 quote-time feature engineering pipeline.

Constructs domain-grounded engineered features strictly from the 8 admissible
``QUOTE_TIME_FEATURES`` (and ``y_train`` *only* for strictly causal past-only
Empirical-Bayes lane rate encoding during training).

Design Guardrails
-----------------
1. **Strict Quote-Time Whitelist**: Rejects ``finance_settlement_code``
   (post-outcome), ``carrier_bids_received`` (post-posting), ``agreed_rate_per_mile``,
   and any non-whitelisted column via ``validate_quote_features``.
2. **No Zero-Filling of Missing Lead Times**: Missing ``hours_to_pickup`` never
   maps to ``0.0`` and never triggers ``is_urgent_lt_2h`` / ``is_tight_lt_12h`` /
   ``is_short_lt_24h`` / ``is_spot_lt_48h``; those indicators evaluate strictly
   ``0.0`` when ``hours_to_pickup`` is missing while preserving the explicit
   ``hours_to_pickup__is_missing`` flag from ``QuoteFeaturePreprocessor``.
3. **Strictly Causal Past-Only Target Encoding**: When ``lane_eb_target`` is
   enabled, ``fit_transform(train_df, y_train)`` sorts training rows by explicit
   numeric ``load_id`` and computes each row's Empirical-Bayes shrunk lane mean
   using *only strictly earlier* training rows (zero future or self-row target
   leakage). At inference time (``transform(new_df)``), only the frozen post-fit
   training map is used (100% row-independent; unseen lanes fall back to the
   training global mean).
4. **JSON Portability**: Fully serializable via ``to_dict()`` / ``from_dict()``
   for self-contained model artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.cv import extract_numeric_load_id
from src.data import ID_COL, QUOTE_TIME_FEATURES
from src.features import MISSING_SENTINEL, QuoteFeaturePreprocessor, validate_quote_features

PREPROCESSOR_TYPE_ENGINEERED = "engineered_quote_features"

# Ordered catalog of Week 3 candidate engineered feature groups.
ALL_FEATURE_GROUPS: tuple[str, ...] = (
    "lead_time",
    "quote_quality",
    "lane_eb_target",
    "market_sd",
    "physical",
    "interactions",
    "weekend",
)

# CV-validated, sign-consistent Week 3 production feature groups.
# NOTE: ``lane_eb_target`` is implemented and audited in ablation but excluded
# from production because finite-sample negative-correlation shrinkage produces
# an economically inverted negative linear weight under low lane-level SNR.
SELECTED_WEEK3_GROUPS: tuple[str, ...] = (
    "lead_time",
    "quote_quality",
)

FEATURE_GROUP_MEMBERS: dict[str, tuple[str, ...]] = {
    "lead_time": (
        "eng__log1p_hours_to_pickup",
        "eng__inv_hours_plus2",
        "eng__is_urgent_lt_2h",
        "eng__is_tight_lt_12h",
        "eng__is_short_lt_24h",
        "eng__is_spot_lt_48h",
    ),
    "quote_quality": (
        "eng__missing_feature_count",
        "eng__any_market_missing",
    ),
    "lane_eb_target": (
        "eng__lane_eb_rate_m50",
    ),
    "market_sd": (
        "eng__origin_ob_ib_ratio",
        "eng__dest_ob_ib_ratio",
        "eng__net_market_imbalance",
        "eng__lane_log_volume",
        "eng__is_sparse_lane",
        "eng__is_same_market",
    ),
    "physical": (
        "eng__log1p_lane_distance",
        "eng__weight_per_mile",
        "eng__dist_short_haul",
        "eng__dist_regional_haul",
        "eng__dist_long_haul",
    ),
    "interactions": (
        "eng__spot48_x_reefer",
        "eng__spot48_x_intermodal",
        "eng__spot48_x_flatbed",
    ),
    "weekend": (
        "eng__is_weekend_post",
    ),
}


def validate_feature_groups(groups: Sequence[str] | None) -> list[str]:
    """Validate and canonicalize engineered feature group names."""
    if groups is None:
        return list(SELECTED_WEEK3_GROUPS)
    group_list = [str(g) for g in groups]
    unknown = [g for g in group_list if g not in FEATURE_GROUP_MEMBERS]
    if unknown:
        raise ValueError(
            f"Unknown engineered feature group(s): {unknown}. "
            f"Valid groups: {ALL_FEATURE_GROUPS}."
        )
    # Preserve canonical deterministic ordering while deduplicating
    seen: set[str] = set()
    ordered: list[str] = []
    for g in ALL_FEATURE_GROUPS:
        if g in group_list and g not in seen:
            ordered.append(g)
            seen.add(g)
    return ordered


def _safe_str_col(series: pd.Series) -> pd.Series:
    """Safely convert any column (including all-NaN float64) to strings with sentinel."""
    return series.astype(object).fillna(MISSING_SENTINEL).astype(str)


def _lane_keys(df: pd.DataFrame) -> np.ndarray:
    """Build deterministic ``origin_market->destination_market`` keys."""
    orig = _safe_str_col(df["origin_market"])
    dest = _safe_str_col(df["destination_market"])
    return (orig + "->" + dest).to_numpy(dtype=object)


@dataclass
class EngineeredFeaturePreprocessor:
    """Leak-free Week 3 feature transformer combining raw quote features + engineered signals."""

    features: Sequence[str] = field(default_factory=lambda: list(QUOTE_TIME_FEATURES))
    feature_groups: Sequence[str] = field(default_factory=lambda: list(SELECTED_WEEK3_GROUPS))
    standardize_numeric: bool = True
    add_missing_indicators: bool = True
    eb_prior_weight: float = 50.0
    market_ratio_prior: float = 5.0

    base_preprocessor_: QuoteFeaturePreprocessor = field(init=False)
    active_groups_: list[str] = field(default_factory=list, init=False)
    engineered_feature_names_: list[str] = field(default_factory=list, init=False)
    feature_names_: list[str] = field(default_factory=list, init=False)

    # Learned training-only statistics for engineered columns
    eng_medians_: dict[str, float] = field(default_factory=dict, init=False)
    eng_means_: dict[str, float] = field(default_factory=dict, init=False)
    eng_stds_: dict[str, float] = field(default_factory=dict, init=False)
    eng_standardized_: dict[str, bool] = field(default_factory=dict, init=False)

    # Fold-only lookup tables (market supply-demand proxy, lane volumes, EB lane rate)
    market_ob_ib_ratio_: dict[str, float] = field(default_factory=dict, init=False)
    lane_counts_: dict[str, int] = field(default_factory=dict, init=False)
    lane_eb_map_: dict[str, float] = field(default_factory=dict, init=False)
    global_target_mean_: float = field(default=0.0, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.features = validate_quote_features(self.features)
        self.active_groups_ = validate_feature_groups(self.feature_groups)
        if self.eb_prior_weight <= 0.0:
            raise ValueError("eb_prior_weight must be > 0.")
        if self.market_ratio_prior <= 0.0:
            raise ValueError("market_ratio_prior must be > 0.")

    def _compute_causal_train_eb(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, float], float]:
        """Compute strictly causal past-only expanding EB lane rates on training rows.

        Each row sorted by numeric ``load_id`` receives an Empirical-Bayes shrunk
        lane mean computed strictly from earlier training rows (``< t``), preventing
        both self-row and future-row target leakage. The very first row (with zero
        prior history) receives ``NaN`` and is median-imputed via training stats.
        """
        lanes = _lane_keys(train_df)
        n = len(train_df)
        global_mean = float(np.mean(y_train))
        prior = float(self.eb_prior_weight)

        if ID_COL in train_df.columns:
            num_ids = extract_numeric_load_id(train_df[ID_COL])
            order = np.argsort(num_ids, kind="mergesort")
        else:
            order = np.arange(n, dtype=np.int64)

        tr_enc = np.full(n, np.nan, dtype=np.float64)
        sums: dict[str, float] = {}
        cnts: dict[str, int] = {}
        run_sum = 0.0
        run_cnt = 0

        for idx in order:
            key = str(lanes[idx])
            if run_cnt > 0:
                running_prior = run_sum / float(run_cnt)
                tr_enc[idx] = (sums.get(key, 0.0) + prior * running_prior) / (
                    float(cnts.get(key, 0)) + prior
                )
            # Update running sufficient statistics strictly AFTER encoding row idx
            val = float(y_train[idx])
            sums[key] = sums.get(key, 0.0) + val
            cnts[key] = cnts.get(key, 0) + 1
            run_sum += val
            run_cnt += 1

        eb_map = {
            k: float((sums[k] + prior * global_mean) / (float(cnts[k]) + prior))
            for k in sorted(sums)
        }
        return tr_enc, eb_map, global_mean

    def _compute_raw_engineered(
        self,
        df: pd.DataFrame,
        *,
        causal_eb_override: np.ndarray | None = None,
    ) -> list[tuple[str, np.ndarray, bool]]:
        """Compute raw (unscaled) engineered columns in deterministic order.

        Returns list of ``(col_name, values_1d, should_standardize)``.
        """
        n = len(df)
        out: list[tuple[str, np.ndarray, bool]] = []

        hours = pd.to_numeric(df["hours_to_pickup"], errors="coerce").to_numpy(dtype=np.float64)
        dist = pd.to_numeric(df["lane_distance_miles"], errors="coerce").to_numpy(dtype=np.float64)
        weight = pd.to_numeric(df["load_weight_lbs"], errors="coerce").to_numpy(dtype=np.float64)

        if "lead_time" in self.active_groups_:
            valid_h = np.isfinite(hours)
            safe_h = np.where(valid_h, np.maximum(hours, 0.0), np.nan)
            out.append(("eng__log1p_hours_to_pickup", np.log1p(safe_h), True))
            out.append(("eng__inv_hours_plus2", 1.0 / (safe_h + 2.0), True))
            # Strictly 0.0 when hours_to_pickup is missing (never zero-fill!)
            out.append(("eng__is_urgent_lt_2h", (valid_h & (hours < 2.0)).astype(np.float64), False))
            out.append(("eng__is_tight_lt_12h", (valid_h & (hours < 12.0)).astype(np.float64), False))
            out.append(("eng__is_short_lt_24h", (valid_h & (hours < 24.0)).astype(np.float64), False))
            out.append(("eng__is_spot_lt_48h", (valid_h & (hours < 48.0)).astype(np.float64), False))

        if "quote_quality" in self.active_groups_:
            miss_cnt = np.zeros(n, dtype=np.float64)
            for col in self.features:
                miss_cnt += df[col].isna().to_numpy(dtype=np.float64)
            any_mkt_miss = (
                df["origin_market"].isna() | df["destination_market"].isna()
            ).to_numpy(dtype=np.float64)
            out.append(("eng__missing_feature_count", miss_cnt, True))
            out.append(("eng__any_market_missing", any_mkt_miss, False))

        if "lane_eb_target" in self.active_groups_:
            if causal_eb_override is not None:
                eb_vals = np.asarray(causal_eb_override, dtype=np.float64)
            else:
                lanes = _lane_keys(df)
                eb_vals = np.array(
                    [self.lane_eb_map_.get(str(k), self.global_target_mean_) for k in lanes],
                    dtype=np.float64,
                )
            out.append(("eng__lane_eb_rate_m50", eb_vals, True))

        if "market_sd" in self.active_groups_:
            orig = _safe_str_col(df["origin_market"]).to_numpy(dtype=object)
            dest = _safe_str_col(df["destination_market"]).to_numpy(dtype=object)
            orig_ratio = np.array([self.market_ob_ib_ratio_.get(str(m), 1.0) for m in orig], dtype=np.float64)
            dest_ratio = np.array([self.market_ob_ib_ratio_.get(str(m), 1.0) for m in dest], dtype=np.float64)
            lanes = _lane_keys(df)
            l_cnt = np.array([float(self.lane_counts_.get(str(k), 0)) for k in lanes], dtype=np.float64)
            same_mkt = ((orig == dest) & (orig != MISSING_SENTINEL)).astype(np.float64)
            out.append(("eng__origin_ob_ib_ratio", orig_ratio, True))
            out.append(("eng__dest_ob_ib_ratio", dest_ratio, True))
            out.append(("eng__net_market_imbalance", orig_ratio - dest_ratio, True))
            out.append(("eng__lane_log_volume", np.log1p(l_cnt), True))
            out.append(("eng__is_sparse_lane", (l_cnt < 10.0).astype(np.float64), False))
            out.append(("eng__is_same_market", same_mkt, False))

        if "physical" in self.active_groups_:
            valid_d = np.isfinite(dist)
            valid_w = np.isfinite(weight)
            safe_d = np.where(valid_d, np.maximum(dist, 0.0), np.nan)
            w_per_mi = np.where(valid_d & valid_w, weight / np.maximum(dist, 50.0), np.nan)
            out.append(("eng__log1p_lane_distance", np.log1p(safe_d), True))
            out.append(("eng__weight_per_mile", w_per_mi, True))
            out.append(("eng__dist_short_haul", (valid_d & (dist < 500.0)).astype(np.float64), False))
            out.append(("eng__dist_regional_haul", (valid_d & (dist >= 500.0) & (dist < 1200.0)).astype(np.float64), False))
            out.append(("eng__dist_long_haul", (valid_d & (dist >= 1200.0)).astype(np.float64), False))

        if "interactions" in self.active_groups_:
            valid_h = np.isfinite(hours)
            spot48 = (valid_h & (hours < 48.0)).astype(np.float64)
            eq = _safe_str_col(df["equipment_type"]).to_numpy(dtype=object)
            for label in ("Reefer", "Intermodal", "Flatbed"):
                flag = (eq == label).astype(np.float64)
                out.append((f"eng__spot48_x_{label.lower()}", spot48 * flag, False))

        if "weekend" in self.active_groups_:
            wk = df["day_of_week_posted"].isin(["Saturday", "Sunday"]).to_numpy(dtype=np.float64)
            out.append(("eng__is_weekend_post", wk, False))

        return out

    def _fit_internal(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray | pd.Series | None,
    ) -> np.ndarray | None:
        """Fit base preprocessor and all engineered statistics strictly on ``train_df``."""
        if len(train_df) == 0:
            raise ValueError("Cannot fit EngineeredFeaturePreprocessor on an empty DataFrame.")

        self.base_preprocessor_ = QuoteFeaturePreprocessor(
            features=list(self.features),
            standardize_numeric=self.standardize_numeric,
            add_missing_indicators=self.add_missing_indicators,
        ).fit(train_df)

        # Fold-only market supply-demand proxy & lane volume tables
        orig = _safe_str_col(train_df["origin_market"])
        dest = _safe_str_col(train_df["destination_market"])
        ob = orig.value_counts().to_dict()
        ib = dest.value_counts().to_dict()
        prior_m = float(self.market_ratio_prior)
        all_mkts = sorted(set(ob) | set(ib))
        self.market_ob_ib_ratio_ = {
            str(m): float((ob.get(m, 0) + prior_m) / (ib.get(m, 0) + prior_m))
            for m in all_mkts
        }
        lanes = _lane_keys(train_df)
        lane_series = pd.Series(lanes).value_counts().to_dict()
        self.lane_counts_ = {str(k): int(v) for k, v in sorted(lane_series.items())}

        # Strictly causal past-only EB lane rate encoding if requested
        causal_eb_vals: np.ndarray | None = None
        if "lane_eb_target" in self.active_groups_:
            if y_train is None:
                raise ValueError(
                    "y_train is required when 'lane_eb_target' feature group is enabled."
                )
            y_arr = np.asarray(y_train, dtype=np.float64)
            if len(y_arr) != len(train_df):
                raise ValueError(
                    f"Length mismatch: train_df ({len(train_df)}) vs y_train ({len(y_arr)})."
                )
            causal_eb_vals, eb_map, gm = self._compute_causal_train_eb(train_df, y_arr)
            self.lane_eb_map_ = eb_map
            self.global_target_mean_ = gm
        else:
            self.lane_eb_map_ = {}
            self.global_target_mean_ = 0.0

        raw_cols = self._compute_raw_engineered(train_df, causal_eb_override=causal_eb_vals)
        self.eng_medians_ = {}
        self.eng_means_ = {}
        self.eng_stds_ = {}
        self.eng_standardized_ = {}
        self.engineered_feature_names_ = []

        for name, vals, should_std in raw_cols:
            finite = vals[np.isfinite(vals)]
            med = float(np.median(finite)) if len(finite) > 0 else 0.0
            imp = np.where(np.isfinite(vals), vals, med)
            mu = float(np.mean(imp))
            sd = float(np.std(imp))
            if sd <= 1e-12:
                sd = 1.0
            self.eng_medians_[name] = med
            self.eng_means_[name] = mu
            self.eng_stds_[name] = sd
            self.eng_standardized_[name] = bool(should_std and self.standardize_numeric)
            self.engineered_feature_names_.append(name)

        self.feature_names_ = list(self.base_preprocessor_.feature_names_) + list(
            self.engineered_feature_names_
        )
        self.is_fitted_ = True
        return causal_eb_vals

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray | pd.Series | None = None,
    ) -> EngineeredFeaturePreprocessor:
        """Fit preprocessor statistics strictly on ``train_df`` (and ``y_train`` if EB enabled)."""
        self._fit_internal(train_df, y_train)
        return self

    def _encode_engineered(
        self,
        df: pd.DataFrame,
        *,
        causal_eb_override: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply frozen training-fold imputation and scaling to engineered columns."""
        n = len(df)
        if not self.engineered_feature_names_:
            return np.empty((n, 0), dtype=np.float64)
        if n == 0:
            return np.empty((0, len(self.engineered_feature_names_)), dtype=np.float64)

        raw_cols = self._compute_raw_engineered(df, causal_eb_override=causal_eb_override)
        blocks: list[np.ndarray] = []
        for name, vals, _ in raw_cols:
            med = self.eng_medians_[name]
            imp = np.where(np.isfinite(vals), vals, med)
            if self.eng_standardized_[name]:
                imp = (imp - self.eng_means_[name]) / self.eng_stds_[name]
            blocks.append(imp.reshape(-1, 1))
        return np.hstack(blocks)

    def fit_transform(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray | pd.Series | None = None,
    ) -> np.ndarray:
        """Fit on ``train_df`` and return leak-free training feature matrix.

        When ``lane_eb_target`` is enabled, training rows receive their strictly
        causal past-only EB lane rate encodings (never their own or future targets).
        """
        causal_eb_vals = self._fit_internal(train_df, y_train)
        X_base = self.base_preprocessor_.transform(train_df)
        X_eng = self._encode_engineered(train_df, causal_eb_override=causal_eb_vals)
        return np.hstack([X_base, X_eng])

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform out-of-sample rows using strictly frozen training statistics."""
        if not self.is_fitted_:
            raise RuntimeError("EngineeredFeaturePreprocessor must be fitted before transform().")
        X_base = self.base_preprocessor_.transform(df)
        X_eng = self._encode_engineered(df, causal_eb_override=None)
        return np.hstack([X_base, X_eng])

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted engineered preprocessor to JSON-compatible dictionary."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted EngineeredFeaturePreprocessor.")
        return {
            "preprocessor_type": PREPROCESSOR_TYPE_ENGINEERED,
            "features": list(self.features),
            "feature_groups": list(self.active_groups_),
            "standardize_numeric": bool(self.standardize_numeric),
            "add_missing_indicators": bool(self.add_missing_indicators),
            "eb_prior_weight": float(self.eb_prior_weight),
            "market_ratio_prior": float(self.market_ratio_prior),
            "base_preprocessor": self.base_preprocessor_.to_dict(),
            "engineered_feature_names": list(self.engineered_feature_names_),
            "feature_names": list(self.feature_names_),
            "eng_medians": dict(self.eng_medians_),
            "eng_means": dict(self.eng_means_),
            "eng_stds": dict(self.eng_stds_),
            "eng_standardized": dict(self.eng_standardized_),
            "market_ob_ib_ratio": dict(self.market_ob_ib_ratio_),
            "lane_counts": dict(self.lane_counts_),
            "lane_eb_map": dict(self.lane_eb_map_),
            "global_target_mean": float(self.global_target_mean_),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EngineeredFeaturePreprocessor:
        """Reconstruct a fitted engineered preprocessor from serialized JSON dict."""
        obj = cls(
            features=list(payload["features"]),
            feature_groups=list(payload["feature_groups"]),
            standardize_numeric=bool(payload["standardize_numeric"]),
            add_missing_indicators=bool(payload["add_missing_indicators"]),
            eb_prior_weight=float(payload.get("eb_prior_weight", 50.0)),
            market_ratio_prior=float(payload.get("market_ratio_prior", 5.0)),
        )
        obj.base_preprocessor_ = QuoteFeaturePreprocessor.from_dict(payload["base_preprocessor"])
        obj.engineered_feature_names_ = list(payload["engineered_feature_names"])
        obj.feature_names_ = list(payload["feature_names"])
        obj.eng_medians_ = {str(k): float(v) for k, v in payload["eng_medians"].items()}
        obj.eng_means_ = {str(k): float(v) for k, v in payload["eng_means"].items()}
        obj.eng_stds_ = {str(k): float(v) for k, v in payload["eng_stds"].items()}
        obj.eng_standardized_ = {str(k): bool(v) for k, v in payload["eng_standardized"].items()}
        obj.market_ob_ib_ratio_ = {str(k): float(v) for k, v in payload["market_ob_ib_ratio"].items()}
        obj.lane_counts_ = {str(k): int(v) for k, v in payload["lane_counts"].items()}
        obj.lane_eb_map_ = {str(k): float(v) for k, v in payload["lane_eb_map"].items()}
        obj.global_target_mean_ = float(payload["global_target_mean"])
        obj.is_fitted_ = True
        return obj
