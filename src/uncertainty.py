"""Week 5 pure-NumPy calibrated prediction intervals, Mondrian conformal wrappers, and abstention routing.

Implements finite-sample distribution-free prediction intervals using only NumPy,
Pandas, and the Python standard library (zero external ML/stats dependencies):

1. ``GlobalSplitConformal``: Constant-width split conformal baseline calibrated on
   a chronological held-out calibration tail strictly inside ``train``.
2. ``CrossConformalIntervalModel``: 5-fold stratified CV+ / cross-conformal wrapper
   supporting three uncertainty geometries:
   - ``"global"``: Homoscedastic constant half-width ``q_{1-alpha}``.
   - ``"adaptive"``: Heteroscedastic locally-weighted half-width
     ``q_{1-alpha} * sigma_hat(x)``, where ``sigma_hat(x)`` is a lightweight
     log-residual Ridge spread estimator trained strictly on out-of-fold residuals.
   - ``"mondrian_adaptive"``: Group-conditional (Mondrian) finite-sample quantiles
     per operational risk stratum (``intermodal``, ``spot_or_missing_lt``,
     ``standard_truckload``, ``advance_truckload``) combined with ``sigma_hat(x)``
     scaling to prevent systematic under-coverage on volatile ``Intermodal`` and
     spot freight loads while keeping advance-booked truckload intervals sharp.
3. ``run_online_aci_simulation``: Adaptive Conformal Inference (Gibbs & Candes,
   2021) rolling quantile-level update under market-spike distribution shift.
4. ``evaluate_abstention_policy``: Tiered deterministic + uncertainty-width
   pricing-desk escalation routing and risk-coverage curve calibration.

All calibration statistics are learned strictly inside the training partition
(never peeking at ``valid`` or the sealed Week 6 holdout).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.cv import compute_regression_metrics
from src.data import QUOTE_TIME_FEATURES, URGENT_HOURS
from src.models import GradientDescentRidgeRegressor

CONFORMAL_ARTIFACT_VERSION = "w5_conformal_v1"

RISK_STRATA_ORDER: tuple[str, ...] = (
    "intermodal",
    "spot_or_missing_lt",
    "standard_truckload",
    "advance_truckload",
)


def finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample conformal quantile ceil((1 - alpha) * (n + 1)) / n.

    Under exchangeability of calibration and test conformity scores, this quantile
    guarantees marginal finite-sample coverage >= 1 - alpha (Vovk et al., 2005;
    Lei et al., 2018).
    """
    arr = np.asarray(scores, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("Calibration scores array must be non-empty and finite.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
    n = int(arr.size)
    rank = int(np.ceil((1.0 - alpha) * (n + 1)))
    rank = max(1, min(rank, n))
    sorted_scores = np.sort(arr)
    return float(sorted_scores[rank - 1])


def assign_risk_stratum(df: pd.DataFrame) -> np.ndarray:
    """Map each load to an interpretable quote-time operational risk stratum.

    Uses strictly quote-time columns (``equipment_type`` and ``hours_to_pickup``).
    Missing ``hours_to_pickup`` is grouped with spot loads (high residual variance),
    never zero-filled into urgent.
    """
    eq = df["equipment_type"].astype(object).fillna("__MISSING__").astype(str).to_numpy()
    hours = pd.to_numeric(df["hours_to_pickup"], errors="coerce").to_numpy(dtype=np.float64)
    strata = np.empty(len(df), dtype=object)
    is_im = eq == "Intermodal"
    is_missing_or_spot = np.isnan(hours) | (hours < 48.0)
    is_advance = (~np.isnan(hours)) & (hours >= 120.0)
    strata[:] = "standard_truckload"
    strata[is_advance] = "advance_truckload"
    strata[is_missing_or_spot] = "spot_or_missing_lt"
    strata[is_im] = "intermodal"
    return strata


def compute_interval_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    alpha: float,
) -> dict[str, float]:
    """Compute empirical coverage, sharpness, Winkler score, and pinball loss."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if yt.size == 0:
        return {
            "n": 0,
            "nominal_coverage": float(1.0 - alpha),
            "empirical_coverage": float("nan"),
            "coverage_gap": float("nan"),
            "below_lower_pct": float("nan"),
            "above_upper_pct": float("nan"),
            "mean_width": float("nan"),
            "median_width": float("nan"),
            "p90_width": float("nan"),
            "winkler_score": float("nan"),
            "pinball_loss_mean": float("nan"),
        }

    covered = (yt >= lo) & (yt <= hi)
    below = yt < lo
    above = yt > hi
    widths = hi - lo

    # Winkler interval score (lower is better): width + (2/alpha) * excess outside [lo, hi]
    penalty = np.where(below, (2.0 / alpha) * (lo - yt), 0.0) + np.where(
        above, (2.0 / alpha) * (yt - hi), 0.0
    )
    winkler = widths + penalty

    # Mean pinball loss for the two nominal endpoints q_lo = alpha/2 and q_hi = 1 - alpha/2
    q_lo = alpha / 2.0
    q_hi = 1.0 - alpha / 2.0
    err_lo = yt - lo
    err_hi = yt - hi
    pinball_lo = np.maximum(q_lo * err_lo, (q_lo - 1.0) * err_lo)
    pinball_hi = np.maximum(q_hi * err_hi, (q_hi - 1.0) * err_hi)

    emp_cov = float(np.mean(covered))
    nom_cov = float(1.0 - alpha)
    return {
        "n": int(yt.size),
        "nominal_coverage": nom_cov,
        "empirical_coverage": emp_cov,
        "coverage_gap": float(emp_cov - nom_cov),
        "below_lower_pct": float(100.0 * np.mean(below)),
        "above_upper_pct": float(100.0 * np.mean(above)),
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
        "p90_width": float(np.quantile(widths, 0.90)),
        "winkler_score": float(np.mean(winkler)),
        "pinball_loss_mean": float(0.5 * (np.mean(pinball_lo) + np.mean(pinball_hi))),
    }


def _extract_lane_keys(df: pd.DataFrame) -> np.ndarray:
    orig = df["origin_market"].astype(object).fillna("__MISSING__").astype(str)
    dest = df["destination_market"].astype(object).fillna("__MISSING__").astype(str)
    return (orig + "->" + dest).to_numpy(dtype=object)


def _build_scale_design(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    *,
    lane_counts: dict[str, int],
    dist_median: float,
    dist_std: float,
    pred_mean: float,
    pred_std: float,
    disagreement_std: np.ndarray | None = None,
    disagree_mean: float = 0.0,
    disagree_std: float = 1.0,
) -> np.ndarray:
    """Build strictly quote-time heteroscedasticity feature matrix for scale estimation."""
    yp = np.asarray(y_pred, dtype=np.float64)
    yp_z = (yp - pred_mean) / max(pred_std, 1e-6)
    yp_z_sq = np.clip(yp_z, -4.0, 4.0) ** 2

    hours = pd.to_numeric(df["hours_to_pickup"], errors="coerce").to_numpy(dtype=np.float64)
    h_missing = np.isnan(hours).astype(np.float64)
    is_urgent = ((~np.isnan(hours)) & (hours < URGENT_HOURS)).astype(np.float64)
    is_spot = ((~np.isnan(hours)) & (hours < 48.0)).astype(np.float64)
    is_advance = ((~np.isnan(hours)) & (hours >= 120.0)).astype(np.float64)

    dist = pd.to_numeric(df["lane_distance_miles"], errors="coerce").to_numpy(dtype=np.float64)
    d_missing = np.isnan(dist).astype(np.float64)
    dist_filled = np.where(np.isnan(dist), dist_median, dist)
    dist_z = np.clip((dist_filled - dist_median) / max(dist_std, 1e-6), -4.0, 4.0)

    eq = df["equipment_type"].astype(object).fillna("__MISSING__").astype(str).to_numpy()
    is_intermodal = (eq == "Intermodal").astype(np.float64)

    quote_cols = [c for c in QUOTE_TIME_FEATURES if c in df.columns]
    miss_count = df[quote_cols].isna().sum(axis=1).to_numpy(dtype=np.float64)
    miss_ge2 = (miss_count >= 2.0).astype(np.float64)

    lanes = _extract_lane_keys(df)
    is_sparse_lane = np.array([1.0 if lane_counts.get(k, 0) < 10 else 0.0 for k in lanes], dtype=np.float64)

    cols = [
        yp_z,
        yp_z_sq,
        is_intermodal,
        is_urgent,
        is_spot,
        is_advance,
        h_missing,
        dist_z,
        d_missing,
        miss_count / 4.0,
        miss_ge2,
        is_sparse_lane,
    ]
    if disagreement_std is not None:
        ds = np.asarray(disagreement_std, dtype=np.float64)
        ds_z = np.clip((ds - disagree_mean) / max(disagree_std, 1e-6), -4.0, 4.0)
        cols.append(ds_z)
    return np.column_stack(cols)


@dataclass
class ResidualScaleEstimator:
    """Pure-NumPy log-residual spread estimator s(x) = exp(w^T z(x) + b) clipped safely."""

    l2_reg: float = 5.0
    eps_resid: float = 0.25
    min_scale: float = 0.55
    max_scale: float = 4.50
    use_disagreement: bool = False

    lane_counts_: dict[str, int] = field(default_factory=dict, init=False)
    dist_median_: float = field(default=1450.0, init=False)
    dist_std_: float = field(default=800.0, init=False)
    pred_mean_: float = field(default=4.2, init=False)
    pred_std_: float = field(default=1.7, init=False)
    disagree_mean_: float = field(default=0.0, init=False)
    disagree_std_: float = field(default=1.0, init=False)
    ridge_: GradientDescentRidgeRegressor | None = field(default=None, init=False)

    def fit(
        self,
        df: pd.DataFrame,
        y_pred: np.ndarray,
        abs_residuals: np.ndarray,
        disagreement_std: np.ndarray | None = None,
    ) -> "ResidualScaleEstimator":
        lanes = _extract_lane_keys(df)
        vals, cnts = np.unique(lanes, return_counts=True)
        self.lane_counts_ = {str(k): int(c) for k, c in zip(vals, cnts)}

        dist = pd.to_numeric(df["lane_distance_miles"], errors="coerce").to_numpy(dtype=np.float64)
        valid_dist = dist[np.isfinite(dist)]
        self.dist_median_ = float(np.median(valid_dist)) if valid_dist.size else 1450.0
        self.dist_std_ = float(np.std(valid_dist)) if valid_dist.size > 1 else 800.0

        yp = np.asarray(y_pred, dtype=np.float64)
        self.pred_mean_ = float(np.mean(yp))
        self.pred_std_ = float(np.std(yp)) if yp.size > 1 else 1.0

        if self.use_disagreement and disagreement_std is not None:
            ds = np.asarray(disagreement_std, dtype=np.float64)
            self.disagree_mean_ = float(np.mean(ds))
            self.disagree_std_ = float(np.std(ds)) if ds.size > 1 else 1.0
        else:
            self.disagree_mean_ = 0.0
            self.disagree_std_ = 1.0

        Z = _build_scale_design(
            df,
            yp,
            lane_counts=self.lane_counts_,
            dist_median=self.dist_median_,
            dist_std=self.dist_std_,
            pred_mean=self.pred_mean_,
            pred_std=self.pred_std_,
            disagreement_std=disagreement_std if self.use_disagreement else None,
            disagree_mean=self.disagree_mean_,
            disagree_std=self.disagree_std_,
        )
        # Predict smoothed log residual scale; shift so mean scale ~ OOF MAE
        target_log_scale = np.log(np.maximum(np.asarray(abs_residuals, dtype=np.float64), self.eps_resid))
        self.ridge_ = GradientDescentRidgeRegressor(
            l2_reg=self.l2_reg,
            learning_rate=0.03,
            max_iter=4000,
            tol=1e-9,
        ).fit(Z, target_log_scale)
        return self

    def predict_scale(
        self,
        df: pd.DataFrame,
        y_pred: np.ndarray,
        disagreement_std: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.ridge_ is None:
            raise RuntimeError("ResidualScaleEstimator must be fitted before calling predict_scale().")
        Z = _build_scale_design(
            df,
            y_pred,
            lane_counts=self.lane_counts_,
            dist_median=self.dist_median_,
            dist_std=self.dist_std_,
            pred_mean=self.pred_mean_,
            pred_std=self.pred_std_,
            disagreement_std=disagreement_std if self.use_disagreement else None,
            disagree_mean=self.disagree_mean_,
            disagree_std=self.disagree_std_,
        )
        log_s = self.ridge_.predict(Z)
        # Clip log-space first to prevent exp overflow on extreme OOD inputs
        log_s = np.clip(log_s, np.log(self.min_scale), np.log(self.max_scale))
        return np.exp(log_s)

    def to_dict(self) -> dict[str, Any]:
        if self.ridge_ is None:
            raise RuntimeError("Cannot serialize unfitted ResidualScaleEstimator.")
        return {
            "l2_reg": float(self.l2_reg),
            "eps_resid": float(self.eps_resid),
            "min_scale": float(self.min_scale),
            "max_scale": float(self.max_scale),
            "use_disagreement": bool(self.use_disagreement),
            "lane_counts": dict(self.lane_counts_),
            "dist_median": float(self.dist_median_),
            "dist_std": float(self.dist_std_),
            "pred_mean": float(self.pred_mean_),
            "pred_std": float(self.pred_std_),
            "disagree_mean": float(self.disagree_mean_),
            "disagree_std": float(self.disagree_std_),
            "ridge": self.ridge_.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ResidualScaleEstimator":
        obj = cls(
            l2_reg=float(payload["l2_reg"]),
            eps_resid=float(payload["eps_resid"]),
            min_scale=float(payload["min_scale"]),
            max_scale=float(payload["max_scale"]),
            use_disagreement=bool(payload.get("use_disagreement", False)),
        )
        obj.lane_counts_ = {str(k): int(v) for k, v in payload["lane_counts"].items()}
        obj.dist_median_ = float(payload["dist_median"])
        obj.dist_std_ = float(payload["dist_std"])
        obj.pred_mean_ = float(payload["pred_mean"])
        obj.pred_std_ = float(payload["pred_std"])
        obj.disagree_mean_ = float(payload.get("disagree_mean", 0.0))
        obj.disagree_std_ = float(payload.get("disagree_std", 1.0))
        obj.ridge_ = GradientDescentRidgeRegressor.from_dict(payload["ridge"])
        return obj


@dataclass
class ConformalIntervalCalibrator:
    """Calibrated conformal prediction interval wrapper supporting 3 interval geometries.

    Modes
    -----
    - ``"global"``: Homoscedastic half-width ``q_{1-alpha}``.
    - ``"adaptive"``: Locally-weighted half-width ``q_{1-alpha} * s(x)``.
    - ``"mondrian_adaptive"``: Group-conditional quantile ``q_{1-alpha, g(x)} * s(x)``
      with fallback to global quantile when a calibration stratum has fewer than
      ``min_group_size`` points.

    All lower bounds respect ``lower_floor`` (default ``0.0`` USD/mile) so intervals
    never emit physically impossible negative freight rates while preserving exact
    coverage for strictly positive actual rates.
    """

    mode: str = "mondrian_adaptive"
    alphas: tuple[float, ...] = (0.20, 0.10)
    lower_floor: float = 0.0
    min_group_size: int = 15
    scale_l2_reg: float = 5.0
    model_name: str = "unknown"

    scale_estimator_: ResidualScaleEstimator | None = field(default=None, init=False)
    global_quantiles_: dict[str, float] = field(default_factory=dict, init=False)
    group_quantiles_: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    group_counts_: dict[str, int] = field(default_factory=dict, init=False)
    n_cal_: int = field(default=0, init=False)

    def fit_from_residuals(
        self,
        cal_df: pd.DataFrame,
        y_cal: np.ndarray,
        y_pred_cal: np.ndarray,
        *,
        scale_fit_df: pd.DataFrame | None = None,
        scale_fit_y_pred: np.ndarray | None = None,
        scale_fit_abs_resid: np.ndarray | None = None,
        disagreement_cal: np.ndarray | None = None,
        disagreement_scale_fit: np.ndarray | None = None,
    ) -> "ConformalIntervalCalibrator":
        """Fit residual scale (if adaptive) and compute finite-sample conformal quantiles.

        For strict split-conformal calibration, pass ``scale_fit_*`` from the separate
        training fold (zero reuse of calibration residuals for scale fitting). For
        5-fold cross-conformal calibration, ``cal_df`` contains OOF residuals and
        internal out-of-fold scale predictions can also be passed via ``scale_fit_*``.
        """
        if self.mode not in ("global", "adaptive", "mondrian_adaptive"):
            raise ValueError(f"Unsupported conformal mode: {self.mode}")

        yt = np.asarray(y_cal, dtype=np.float64)
        yp = np.asarray(y_pred_cal, dtype=np.float64)
        abs_resid = np.abs(yt - yp)
        self.n_cal_ = int(yt.size)

        if self.mode in ("adaptive", "mondrian_adaptive"):
            use_disagree = disagreement_cal is not None
            self.scale_estimator_ = ResidualScaleEstimator(
                l2_reg=self.scale_l2_reg,
                use_disagreement=use_disagree,
            )
            s_df = cal_df if scale_fit_df is None else scale_fit_df
            s_yp = yp if scale_fit_y_pred is None else np.asarray(scale_fit_y_pred, dtype=np.float64)
            s_ar = abs_resid if scale_fit_abs_resid is None else np.asarray(scale_fit_abs_resid, dtype=np.float64)
            s_ds = disagreement_cal if disagreement_scale_fit is None else disagreement_scale_fit
            self.scale_estimator_.fit(s_df, s_yp, s_ar, disagreement_std=s_ds)
            scales = self.scale_estimator_.predict_scale(cal_df, yp, disagreement_std=disagreement_cal)
            scores = abs_resid / scales
        else:
            self.scale_estimator_ = None
            scores = abs_resid

        strata = assign_risk_stratum(cal_df)
        self.group_counts_ = {
            g: int(np.sum(strata == g)) for g in RISK_STRATA_ORDER
        }
        self.global_quantiles_ = {}
        self.group_quantiles_ = {}

        for alpha in self.alphas:
            akey = f"{alpha:.2f}"
            q_glob = finite_sample_conformal_quantile(scores, alpha)
            self.global_quantiles_[akey] = q_glob
            if self.mode == "mondrian_adaptive":
                g_map: dict[str, float] = {}
                for g in RISK_STRATA_ORDER:
                    mask = strata == g
                    if int(np.sum(mask)) >= self.min_group_size:
                        g_map[g] = finite_sample_conformal_quantile(scores[mask], alpha)
                    else:
                        g_map[g] = q_glob
                self.group_quantiles_[akey] = g_map

        return self

    def predict_interval(
        self,
        df: pd.DataFrame,
        y_pred: np.ndarray,
        *,
        alpha: float = 0.10,
        disagreement_std: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(lower, upper, half_width)`` arrays for target coverage ``1 - alpha``."""
        akey = f"{alpha:.2f}"
        if akey not in self.global_quantiles_:
            raise KeyError(
                f"alpha={alpha:.2f} was not calibrated; available: {list(self.global_quantiles_.keys())}"
            )
        yp = np.asarray(y_pred, dtype=np.float64)

        if self.mode == "global":
            q = self.global_quantiles_[akey]
            half_width = np.full(len(df), q, dtype=np.float64)
        elif self.mode == "adaptive":
            assert self.scale_estimator_ is not None
            scales = self.scale_estimator_.predict_scale(df, yp, disagreement_std=disagreement_std)
            half_width = self.global_quantiles_[akey] * scales
        else:
            assert self.scale_estimator_ is not None
            scales = self.scale_estimator_.predict_scale(df, yp, disagreement_std=disagreement_std)
            strata = assign_risk_stratum(df)
            q_map = self.group_quantiles_[akey]
            q_glob = self.global_quantiles_[akey]
            q_vec = np.array([q_map.get(str(g), q_glob) for g in strata], dtype=np.float64)
            half_width = q_vec * scales

        lower = np.maximum(self.lower_floor, yp - half_width)
        upper = np.maximum(lower, yp + half_width)
        return lower, upper, half_width

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_version": CONFORMAL_ARTIFACT_VERSION,
            "model_name": self.model_name,
            "mode": self.mode,
            "alphas": [float(a) for a in self.alphas],
            "lower_floor": float(self.lower_floor),
            "min_group_size": int(self.min_group_size),
            "scale_l2_reg": float(self.scale_l2_reg),
            "n_cal": int(self.n_cal_),
            "global_quantiles": dict(self.global_quantiles_),
            "group_quantiles": {k: dict(v) for k, v in self.group_quantiles_.items()},
            "group_counts": dict(self.group_counts_),
            "scale_estimator": None if self.scale_estimator_ is None else self.scale_estimator_.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ConformalIntervalCalibrator":
        obj = cls(
            mode=str(payload["mode"]),
            alphas=tuple(float(a) for a in payload["alphas"]),
            lower_floor=float(payload["lower_floor"]),
            min_group_size=int(payload["min_group_size"]),
            scale_l2_reg=float(payload["scale_l2_reg"]),
            model_name=str(payload.get("model_name", "unknown")),
        )
        obj.n_cal_ = int(payload["n_cal"])
        obj.global_quantiles_ = {str(k): float(v) for k, v in payload["global_quantiles"].items()}
        obj.group_quantiles_ = {
            str(k): {str(g): float(q) for g, q in gmap.items()}
            for k, gmap in payload.get("group_quantiles", {}).items()
        }
        obj.group_counts_ = {str(k): int(v) for k, v in payload.get("group_counts", {}).items()}
        se_data = payload.get("scale_estimator")
        obj.scale_estimator_ = None if se_data is None else ResidualScaleEstimator.from_dict(se_data)
        return obj

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ConformalIntervalCalibrator":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def run_online_aci_simulation(
    cal_scores_init: np.ndarray,
    stream_y_true: np.ndarray,
    stream_y_pred: np.ndarray,
    stream_scales: np.ndarray,
    *,
    alpha: float = 0.10,
    gamma: float = 0.05,
    window: int = 120,
    lower_floor: float = 0.0,
) -> dict[str, Any]:
    """Simulate Adaptive Conformal Inference (Gibbs & Candes, 2021) under market shock.

    At each streaming load t:
      1. Compute rolling quantile at adaptive miscoverage level ``alpha_t`` from the
         most recent ``window`` normalized residuals.
      2. Form interval ``[max(lower_floor, y_hat_t - q_t * s_t), y_hat_t + q_t * s_t]``.
      3. Observe ``err_t = 1{y_t not in interval_t}`` and update
         ``alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), 0.005, 0.50)``.

    Returns static-vs-ACI rolling coverage trajectories and summary statistics.
    """
    init_scores = list(np.asarray(cal_scores_init, dtype=np.float64)[-window:])
    yt = np.asarray(stream_y_true, dtype=np.float64)
    yp = np.asarray(stream_y_pred, dtype=np.float64)
    sc = np.maximum(np.asarray(stream_scales, dtype=np.float64), 1e-6)
    n = int(yt.size)

    # Static conformal baseline using frozen pre-shock quantile
    q_static = finite_sample_conformal_quantile(np.asarray(cal_scores_init, dtype=np.float64), alpha)
    lo_static = np.maximum(lower_floor, yp - q_static * sc)
    hi_static = yp + q_static * sc
    cov_static = ((yt >= lo_static) & (yt <= hi_static)).astype(np.float64)

    # Online ACI adaptive update
    alpha_t = float(alpha)
    buf = list(init_scores)
    lo_aci = np.zeros(n, dtype=np.float64)
    hi_aci = np.zeros(n, dtype=np.float64)
    cov_aci = np.zeros(n, dtype=np.float64)
    alpha_traj = np.zeros(n, dtype=np.float64)

    for i in range(n):
        alpha_traj[i] = alpha_t
        q_t = finite_sample_conformal_quantile(np.asarray(buf, dtype=np.float64), alpha_t)
        lo_aci[i] = max(lower_floor, yp[i] - q_t * sc[i])
        hi_aci[i] = yp[i] + q_t * sc[i]
        hit = 1.0 if (lo_aci[i] <= yt[i] <= hi_aci[i]) else 0.0
        cov_aci[i] = hit
        err_t = 1.0 - hit
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - err_t), 0.005, 0.50))
        buf.append(float(abs(yt[i] - yp[i]) / sc[i]))
        if len(buf) > window:
            buf.pop(0)

    # Split stream into early shock (first 25%) and stabilized post-adaptation (last 50%)
    q1 = max(1, n // 4)
    half = max(1, n // 2)
    return {
        "n_stream": n,
        "alpha": float(alpha),
        "gamma": float(gamma),
        "window": int(window),
        "static_metrics": compute_interval_metrics(yt, yp, lo_static, hi_static, alpha=alpha),
        "aci_metrics": compute_interval_metrics(yt, yp, lo_aci, hi_aci, alpha=alpha),
        "static_early_coverage": float(np.mean(cov_static[:q1])),
        "static_late_coverage": float(np.mean(cov_static[half:])),
        "aci_early_coverage": float(np.mean(cov_aci[:q1])),
        "aci_late_coverage": float(np.mean(cov_aci[half:])),
        "cov_static_series": cov_static.tolist(),
        "cov_aci_series": cov_aci.tolist(),
        "alpha_trajectory": alpha_traj.tolist(),
    }


def evaluate_abstention_policy(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower_90: np.ndarray,
    upper_90: np.ndarray,
    *,
    width_thresholds: Sequence[float] = (8.0, 7.0, 6.5, 6.0, 5.5, 5.0, 4.5, 4.0),
) -> dict[str, Any]:
    """Evaluate hard operational guardrails + uncertainty-width abstention Pareto curve.

    Tier 1 (Hard Escalation, deterministic):
      ``hours_to_pickup < 2.0h`` OR ``>= 3`` missing quote-time features.
    Tier 2 (Segment Guardrail):
      Tier 1 OR ``equipment_type == "Intermodal"`` (R2 < 0.25 segment threshold).
    Tier 3 (Uncertainty-Width Selective Automation):
      Tier 2 OR 90% interval width ``(upper_90 - lower_90) > W_max``.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    lo = np.asarray(lower_90, dtype=np.float64)
    hi = np.asarray(upper_90, dtype=np.float64)
    widths = hi - lo

    hours = pd.to_numeric(df["hours_to_pickup"], errors="coerce").to_numpy(dtype=np.float64)
    quote_cols = [c for c in QUOTE_TIME_FEATURES if c in df.columns]
    miss_count = df[quote_cols].isna().sum(axis=1).to_numpy(dtype=np.int64)
    eq = df["equipment_type"].astype(object).fillna("__MISSING__").astype(str).to_numpy()

    hard_esc = ((~np.isnan(hours)) & (hours < URGENT_HOURS)) | (miss_count >= 3)
    intermodal_esc = hard_esc | (eq == "Intermodal")

    def _summarize_mask(name: str, esc_mask: np.ndarray) -> dict[str, Any]:
        keep = ~esc_mask
        n_total = int(len(yt))
        n_esc = int(np.sum(esc_mask))
        n_keep = int(np.sum(keep))
        out: dict[str, Any] = {
            "policy": name,
            "n_total": n_total,
            "n_escalated": n_esc,
            "escalation_rate_pct": float(100.0 * n_esc / max(1, n_total)),
            "automation_coverage_pct": float(100.0 * n_keep / max(1, n_total)),
        }
        if n_keep > 0:
            rm = compute_regression_metrics(yt[keep], yp[keep])
            im = compute_interval_metrics(yt[keep], yp[keep], lo[keep], hi[keep], alpha=0.10)
            out["auto_rmse"] = rm["rmse"]
            out["auto_mae"] = rm["mae"]
            out["auto_r2"] = rm["r2"]
            out["auto_p90_abs_err"] = rm["p90_abs_err"]
            out["auto_cov90"] = im["empirical_coverage"]
            out["auto_mean_width90"] = im["mean_width"]
        if n_esc > 0:
            er = compute_regression_metrics(yt[esc_mask], yp[esc_mask])
            out["escalated_rmse"] = er["rmse"]
            out["escalated_mae"] = er["mae"]
        return out

    tiers = [
        _summarize_mask("Tier 0: No Escalation (100% Auto)", np.zeros(len(yt), dtype=bool)),
        _summarize_mask("Tier 1: Hard Guardrail (<2h or >=3 missing)", hard_esc),
        _summarize_mask("Tier 2: Hard Guardrail + Intermodal Review", intermodal_esc),
    ]
    width_curve = [
        _summarize_mask(f"Tier 3: Tier2 + Width90 > ${w:.1f}/mi", intermodal_esc | (widths > w))
        for w in width_thresholds
    ]
    return {
        "tiers": tiers,
        "width_pareto_curve": width_curve,
    }
