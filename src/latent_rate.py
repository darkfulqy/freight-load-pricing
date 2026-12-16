"""Bounded latent-Gaussian rate model (Week 5): one model for point quotes and intervals.

The rate lives in a bounded band, so a straight line in USD/mile is the wrong shape:
it overshoots at both ends and assumes constant noise. On the logit scale

    z = log((y - lo) / (hi - y)) = w . x + sigma_g * eps,   eps ~ N(0, 1)

the training data are linear in lead time and distance with near-constant noise.
The fitted density gives the mean (RMSE-optimal quote), the median (MAE-optimal
quote) and asymmetric prediction intervals without a second model.

Missing ``hours_to_pickup`` / ``lane_distance_miles`` are never filled with a single
value. They are integrated over their training distribution, in fitting (EM) and in
prediction, so a quote with no lead time automatically gets a wider interval.

Only quote-time columns are read, and everything is fitted on the rows passed to ``fit``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from src.data import TARGET

HOURS_SCALE = 100.0
MILES_SCALE = 1000.0
_SQRT_2PI = float(np.sqrt(2.0 * np.pi))


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    """Standard normal CDF by interpolation on a dense grid (abs error < 1e-7)."""
    return np.interp(x, _CDF_X, _CDF_Y)


_CDF_X = np.linspace(-9.0, 9.0, 18001)
_CDF_Y = np.array([NormalDist().cdf(float(v)) for v in _CDF_X])


@dataclass
class LatentRateModel:
    """Logit-normal regression with integrated-out missing inputs."""

    intermodal: str = "sigma"  # "none" | "sigma" | "shift_sigma" | "slope_sigma"; lowest train CV
    pad_lo: float = 0.05  # bound offsets beyond the training min / max, USD/mile
    pad_hi: float = 0.15
    n_support: int = 15
    max_iter: int = 60
    intermodal_prior_rows: float = 20.0  # shrinks the thin Intermodal noise estimate

    lo_: float = field(default=0.0, init=False)
    hi_: float = field(default=0.0, init=False)
    coef_: np.ndarray = field(default_factory=lambda: np.empty(0), init=False)
    sigma_: np.ndarray = field(default_factory=lambda: np.empty(0), init=False)
    hours_support_: np.ndarray = field(default_factory=lambda: np.empty(0), init=False)
    miles_support_: np.ndarray = field(default_factory=lambda: np.empty(0), init=False)
    nodes_: np.ndarray = field(default_factory=lambda: np.empty(0), init=False)

    def __post_init__(self) -> None:
        if self.intermodal not in ("none", "sigma", "shift_sigma", "slope_sigma"):
            raise ValueError(f"Unknown intermodal mode: {self.intermodal!r}")
        if self.pad_lo <= 0.0 or self.pad_hi <= 0.0:
            raise ValueError("Bound pads must be > 0 so training rates stay inside the band.")
        # Midpoint quantile nodes of N(0,1) for the output mean.
        nd = NormalDist()
        self.nodes_ = np.array([nd.inv_cdf((i + 0.5) / 200) for i in range(200)])

    # -- design -----------------------------------------------------------------
    def _expand(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (row index, design matrix, prior weight, group) with missing inputs expanded."""
        h = pd.to_numeric(df["hours_to_pickup"], errors="coerce").to_numpy(dtype=np.float64)
        m = pd.to_numeric(df["lane_distance_miles"], errors="coerce").to_numpy(dtype=np.float64)
        # Outside the observed range the line is unsupported: hold it at the edge.
        h = np.clip(h, self.hours_support_[0], self.hours_support_[-1])
        m = np.clip(m, self.miles_support_[0], self.miles_support_[-1])
        im = (df["equipment_type"].astype(object) == "Intermodal").to_numpy(dtype=np.float64)
        qh, qm = self.hours_support_[1:-1], self.miles_support_[1:-1]
        rows, hs, ms, ws = [], [], [], []
        for hm, mm in ((False, False), (True, False), (False, True), (True, True)):
            idx = np.flatnonzero((np.isnan(h) == hm) & (np.isnan(m) == mm))
            if idx.size == 0:
                continue
            gh, gm = np.meshgrid(qh if hm else [0.0], qm if mm else [0.0], indexing="ij")
            gh, gm = gh.ravel(), gm.ravel()
            k = gh.size
            rows.append(np.repeat(idx, k))
            hs.append(np.tile(gh, idx.size) if hm else np.repeat(h[idx], k))
            ms.append(np.tile(gm, idx.size) if mm else np.repeat(m[idx], k))
            ws.append(np.full(idx.size * k, 1.0 / k))
        r = np.concatenate(rows)
        x_h, x_m = np.concatenate(hs) / HOURS_SCALE, np.concatenate(ms) / MILES_SCALE
        g = im[r]
        cols = [np.ones_like(x_h), x_h, x_m]
        if self.intermodal in ("shift_sigma", "slope_sigma"):
            cols.append(g)
        if self.intermodal == "slope_sigma":
            cols.append(g * x_h)
        group = np.zeros(len(r), dtype=int) if self.intermodal == "none" else g.astype(int)
        return r, np.column_stack(cols), np.concatenate(ws), group

    # -- fitting ----------------------------------------------------------------
    def fit(self, df: pd.DataFrame, y: np.ndarray | None = None) -> LatentRateModel:
        yt = np.asarray(df[TARGET] if y is None else y, dtype=np.float64)
        if len(yt) == 0 or len(yt) != len(df):
            raise ValueError("df and y must be non-empty with matching row counts.")
        self.lo_, self.hi_ = float(yt.min() - self.pad_lo), float(yt.max() + self.pad_hi)
        z = np.log((yt - self.lo_) / (self.hi_ - yt))

        def support(col: str) -> np.ndarray:
            v = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            p = (np.arange(self.n_support) + 0.5) / self.n_support
            return np.concatenate([[v.min()], np.quantile(v, p), [v.max()]])

        self.hours_support_ = support("hours_to_pickup")
        self.miles_support_ = support("lane_distance_miles")
        r, X, prior, g = self._expand(df)
        n_group = 1 if self.intermodal == "none" else 2
        zr, w = z[r], prior.copy()
        sigma = np.full(n_group, float(np.std(z)))
        coef = np.zeros(X.shape[1])
        for _ in range(self.max_iter):
            wls = w / sigma[g] ** 2
            new = np.linalg.solve((X * wls[:, None]).T @ X + 1e-8 * np.eye(X.shape[1]), X.T @ (wls * zr))
            sq = (zr - X @ new) ** 2
            pooled = float(np.sum(w * sq) / np.sum(w))
            sigma = np.array([
                np.sqrt((np.sum((w * sq)[g == k]) + self.intermodal_prior_rows * pooled)
                        / (np.sum(w[g == k]) + self.intermodal_prior_rows))
                for k in range(n_group)
            ])
            logp = np.log(prior) - 0.5 * sq / sigma[g] ** 2 - np.log(sigma[g])
            top = np.full(len(df), -np.inf)
            np.maximum.at(top, r, logp)
            p = np.exp(logp - top[r])
            w = p / np.bincount(r, weights=p, minlength=len(df))[r]
            done = float(np.max(np.abs(new - coef))) < 1e-9
            coef = new
            if done:
                break
        self.coef_, self.sigma_ = coef, sigma
        return self

    # -- prediction -------------------------------------------------------------
    def _components(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.coef_.size == 0:
            raise RuntimeError("LatentRateModel must be fitted before predicting.")
        r, X, w, g = self._expand(df)
        return r, X @ self.coef_, self.sigma_[g], w

    def _to_rate(self, z: np.ndarray) -> np.ndarray:
        return self.lo_ + (self.hi_ - self.lo_) / (1.0 + np.exp(-z))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Conditional mean rate (minimises squared error)."""
        r, mu, sd, w = self._components(df)
        mean = self._to_rate(mu[:, None] + sd[:, None] * self.nodes_[None, :]).mean(axis=1)
        return np.bincount(r, weights=w * mean, minlength=len(df))

    def cdf(self, df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        """P(rate <= y | x), used for calibration checks."""
        yt = np.asarray(y, dtype=np.float64)
        u = np.clip((yt - self.lo_) / (self.hi_ - self.lo_), 1e-12, 1.0 - 1e-12)
        z = np.log(u / (1.0 - u))
        r, mu, sd, w = self._components(df)
        return np.bincount(r, weights=w * _norm_cdf((z[r] - mu) / sd), minlength=len(df))

    def quantile(self, df: pd.DataFrame, q: float) -> np.ndarray:
        """Conditional rate quantile by bisection on the mixture CDF."""
        if not 0.0 < q < 1.0:
            raise ValueError("q must lie in (0, 1).")
        r, mu, sd, w = self._components(df)
        lo, hi = np.full(len(df), -25.0), np.full(len(df), 25.0)
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            c = np.bincount(r, weights=w * _norm_cdf((mid[r] - mu) / sd), minlength=len(df))
            lo, hi = np.where(c < q, mid, lo), np.where(c < q, hi, mid)
        return self._to_rate(0.5 * (lo + hi))

    def predict_interval(self, df: pd.DataFrame, level: float) -> tuple[np.ndarray, np.ndarray]:
        """Equal-tailed interval at model level ``level``."""
        return self.quantile(df, 0.5 - level / 2.0), self.quantile(df, 0.5 + level / 2.0)

    # -- persistence ------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "latent_rate",
            "params": {k: getattr(self, k) for k in (
                "intermodal", "pad_lo", "pad_hi", "n_support", "max_iter", "intermodal_prior_rows")},
            "lo": self.lo_, "hi": self.hi_,
            "coef": self.coef_.tolist(), "sigma": self.sigma_.tolist(),
            "hours_support": self.hours_support_.tolist(), "miles_support": self.miles_support_.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LatentRateModel:
        obj = cls(**payload["params"])
        obj.lo_, obj.hi_ = float(payload["lo"]), float(payload["hi"])
        for k in ("coef", "sigma", "hours_support", "miles_support"):
            setattr(obj, f"{k}_", np.asarray(payload[k], dtype=np.float64))
        return obj

    def save(self, path: str | Path, **extra: Any) -> Path:
        out = Path(path)
        out.write_text(json.dumps({**self.to_dict(), **extra}, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> LatentRateModel:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
