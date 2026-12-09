"""Pure-NumPy Week 2 regression models built on gradient descent.

Models
------
1. ``GradientDescentRidgeRegressor``:
   L2-regularized linear regression trained via batch gradient descent in
   parameter space on the sample-normalized objective:
       L(w, b) = (1 / 2n) * ||X w + b - y||_2^2 + (l2_reg / 2) * ||w||_2^2
   Intercept ``b`` is unpenalized. Includes exact closed-form cross-check and
   per-iteration optimization diagnostics.

2. ``GradientBoostedTreesRegressor``:
   Gradient-boosted CART regression trees trained via functional gradient
   descent on squared-error loss:
       F_0(x) = mean(y)
       r_m    = -dL/dF = y - F_{m-1}(x)
       F_m(x) = F_{m-1}(x) + learning_rate * h_m(x)
   Default hyperparameters follow canonical GBDT defaults
   (``n_estimators=100``, ``learning_rate=0.1``, ``max_depth=3``,
   ``min_samples_split=2``, ``min_samples_leaf=1``).

3. ``TrainedModelBundle``:
   Self-contained, JSON-serializable model artifact pairing
   ``QuoteFeaturePreprocessor``, a fitted estimator, metadata, and the Week 1
   pricing-desk escalation guardrails.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data import QUOTE_TIME_FEATURES, pickup_regime
from src.feature_engineering import (
    PREPROCESSOR_TYPE_ENGINEERED,
    EngineeredFeaturePreprocessor,
)
from src.features import QuoteFeaturePreprocessor

MODEL_SCHEMA_VERSION = "week2-v1"
DEFAULT_RIDGE_PARAMS: dict[str, Any] = {
    "l2_reg": 1.0,
    "learning_rate": 0.05,
    "max_iter": 2000,
    "tol": 1e-8,
}
DEFAULT_HUBER_PARAMS: dict[str, Any] = {
    "delta": 2.0,
    "l2_reg": 2.0,
    "learning_rate": 0.05,
    "max_iter": 3000,
    "tol": 1e-8,
}
DEFAULT_GBDT_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "reg_lambda": 0.0,
}


@dataclass
class GradientDescentRidgeRegressor:
    """L2-regularized linear regression optimized with batch gradient descent."""

    l2_reg: float = 1.0
    learning_rate: float = 0.05
    max_iter: int = 2000
    tol: float = 1e-8

    weights_: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64), init=False)
    intercept_: float = field(default=0.0, init=False)
    loss_history_: list[float] = field(default_factory=list, init=False)
    grad_norm_history_: list[float] = field(default_factory=list, init=False)
    history_iters_: list[int] = field(default_factory=list, init=False)
    n_iter_: int = field(default=0, init=False)
    converged_: bool = field(default=False, init=False)
    closed_form_max_diff_: float = field(default=float("nan"), init=False)
    is_fitted_: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.l2_reg < 0.0:
            raise ValueError("l2_reg must be >= 0.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if self.max_iter < 1:
            raise ValueError("max_iter must be >= 1.")

    def _objective(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
        r = X @ w + b - y
        mse_half = 0.5 * float(np.mean(r ** 2))
        reg = 0.5 * self.l2_reg * float(np.dot(w, w))
        return mse_half + reg

    def _analytical_solution(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
        """Closed-form Ridge solution with unpenalized intercept for convergence audit."""
        n, p = X.shape
        x_mean = np.mean(X, axis=0)
        y_mean = float(np.mean(y))
        Xc = X - x_mean
        yc = y - y_mean
        A = (Xc.T @ Xc) / n + self.l2_reg * np.eye(p, dtype=np.float64)
        rhs = (Xc.T @ yc) / n
        w_star = np.linalg.solve(A, rhs)
        b_star = y_mean - float(x_mean @ w_star)
        return w_star, b_star

    def fit(self, X: np.ndarray, y: np.ndarray) -> GradientDescentRidgeRegressor:
        """Fit weights and intercept using batch gradient descent."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError("X must be 2-dimensional.")
        n, p = X_arr.shape
        if n == 0 or len(y_arr) != n:
            raise ValueError("X and y must be non-empty with matching row counts.")

        w = np.zeros(p, dtype=np.float64)
        b = float(np.mean(y_arr))
        loss_hist: list[float] = []
        grad_hist: list[float] = []
        converged = False

        for it in range(1, self.max_iter + 1):
            residual = X_arr @ w + b - y_arr
            loss = 0.5 * float(np.mean(residual ** 2)) + 0.5 * self.l2_reg * float(np.dot(w, w))
            grad_w = (X_arr.T @ residual) / n + self.l2_reg * w
            grad_b = float(np.mean(residual))
            grad_norm = float(np.sqrt(float(np.dot(grad_w, grad_w)) + grad_b ** 2))

            loss_hist.append(loss)
            grad_hist.append(grad_norm)

            if grad_norm <= self.tol:
                converged = True
                self.n_iter_ = it
                break

            w = w - self.learning_rate * grad_w
            b = b - self.learning_rate * grad_b
        else:
            self.n_iter_ = self.max_iter

        self.weights_ = w
        self.intercept_ = float(b)
        self.loss_history_ = loss_hist
        self.grad_norm_history_ = grad_hist
        self.history_iters_ = list(range(1, len(loss_hist) + 1))
        self.converged_ = converged

        # Verify gradient-descent convergence against analytical optimum
        w_star, b_star = self._analytical_solution(X_arr, y_arr)
        max_w_diff = float(np.max(np.abs(w - w_star))) if p > 0 else 0.0
        self.closed_form_max_diff_ = max(max_w_diff, abs(self.intercept_ - b_star))
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values for feature matrix ``X``."""
        if not self.is_fitted_:
            raise RuntimeError("GradientDescentRidgeRegressor must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        if len(X_arr) == 0:
            return np.empty(0, dtype=np.float64)
        return X_arr @ self.weights_ + self.intercept_

    def to_dict(self) -> dict[str, Any]:
        """Serialize model parameters and optimization summary to JSON dict."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted GradientDescentRidgeRegressor.")
        # Downsample history cleanly if huge while preserving exact iteration indices
        total_pts = len(self.loss_history_)
        iter_axis = (
            self.history_iters_
            if len(self.history_iters_) == total_pts
            else list(range(1, total_pts + 1))
        )
        step = max(1, total_pts // 200)
        sampled_pos = list(range(0, total_pts, step))
        if sampled_pos[-1] != total_pts - 1:
            sampled_pos.append(total_pts - 1)
        return {
            "model_type": "gd_ridge",
            "params": {
                "l2_reg": float(self.l2_reg),
                "learning_rate": float(self.learning_rate),
                "max_iter": int(self.max_iter),
                "tol": float(self.tol),
            },
            "weights": [float(v) for v in self.weights_.tolist()],
            "intercept": float(self.intercept_),
            "diagnostics": {
                "n_iter": int(self.n_iter_),
                "converged": bool(self.converged_),
                "initial_loss": float(self.loss_history_[0]),
                "final_loss": float(self.loss_history_[-1]),
                "initial_grad_norm": float(self.grad_norm_history_[0]),
                "final_grad_norm": float(self.grad_norm_history_[-1]),
                "closed_form_max_diff": float(self.closed_form_max_diff_),
                "sampled_iters": [int(iter_axis[i]) for i in sampled_pos],
                "sampled_loss": [float(self.loss_history_[i]) for i in sampled_pos],
                "sampled_grad_norm": [float(self.grad_norm_history_[i]) for i in sampled_pos],
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GradientDescentRidgeRegressor:
        """Reconstruct a fitted GD Ridge estimator from serialized dict."""
        params = payload["params"]
        obj = cls(
            l2_reg=float(params["l2_reg"]),
            learning_rate=float(params["learning_rate"]),
            max_iter=int(params["max_iter"]),
            tol=float(params["tol"]),
        )
        obj.weights_ = np.asarray(payload["weights"], dtype=np.float64)
        obj.intercept_ = float(payload["intercept"])
        diag = payload.get("diagnostics", {})
        obj.n_iter_ = int(diag.get("n_iter", 0))
        obj.converged_ = bool(diag.get("converged", True))
        obj.history_iters_ = [int(v) for v in diag.get("sampled_iters", [])]
        obj.loss_history_ = [float(v) for v in diag.get("sampled_loss", [])]
        obj.grad_norm_history_ = [float(v) for v in diag.get("sampled_grad_norm", [])]
        obj.closed_form_max_diff_ = float(diag.get("closed_form_max_diff", float("nan")))
        obj.is_fitted_ = True
        return obj


@dataclass
class HuberGradientDescentRegressor:
    """Robust Huber-loss linear regression with L2 weight penalty via batch GD.

    Minimizes the sample-normalized smooth Huber objective:
        L(w, b) = (1 / n) * sum_i H_delta(x_i^T w + b - y_i) + (l2_reg / 2) * ||w||_2^2
    where ``H_delta(r) = 0.5 * r^2`` for ``|r| <= delta`` and
    ``delta * (|r| - 0.5 * delta)`` otherwise. Intercept ``b`` is unpenalized
    and initialized at ``median(y)`` to balance MAE robustness against tail RMSE.
    """

    delta: float = 2.0
    l2_reg: float = 2.0
    learning_rate: float = 0.05
    max_iter: int = 3000
    tol: float = 1e-8

    weights_: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64), init=False)
    intercept_: float = field(default=0.0, init=False)
    loss_history_: list[float] = field(default_factory=list, init=False)
    grad_norm_history_: list[float] = field(default_factory=list, init=False)
    history_iters_: list[int] = field(default_factory=list, init=False)
    n_iter_: int = field(default=0, init=False)
    converged_: bool = field(default=False, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.delta <= 0.0:
            raise ValueError("delta must be > 0.")
        if self.l2_reg < 0.0:
            raise ValueError("l2_reg must be >= 0.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if self.max_iter < 1:
            raise ValueError("max_iter must be >= 1.")

    def fit(self, X: np.ndarray, y: np.ndarray) -> HuberGradientDescentRegressor:
        """Fit robust Huber linear weights and intercept via batch gradient descent."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError("X must be 2-dimensional.")
        n, p = X_arr.shape
        if n == 0 or len(y_arr) != n:
            raise ValueError("X and y must be non-empty with matching row counts.")

        w = np.zeros(p, dtype=np.float64)
        b = float(np.median(y_arr))
        loss_hist: list[float] = []
        grad_hist: list[float] = []
        converged = False
        delta = float(self.delta)

        for it in range(1, self.max_iter + 1):
            r = X_arr @ w + b - y_arr
            abs_r = np.abs(r)
            quad = abs_r <= delta
            huber_vals = np.where(quad, 0.5 * (r ** 2), delta * (abs_r - 0.5 * delta))
            loss = float(np.mean(huber_vals)) + 0.5 * self.l2_reg * float(np.dot(w, w))
            psi = np.where(quad, r, delta * np.sign(r))
            grad_w = (X_arr.T @ psi) / n + self.l2_reg * w
            grad_b = float(np.mean(psi))
            grad_norm = float(np.sqrt(float(np.dot(grad_w, grad_w)) + grad_b ** 2))

            loss_hist.append(loss)
            grad_hist.append(grad_norm)

            if grad_norm <= self.tol:
                converged = True
                self.n_iter_ = it
                break

            w = w - self.learning_rate * grad_w
            b = b - self.learning_rate * grad_b
        else:
            self.n_iter_ = self.max_iter

        self.weights_ = w
        self.intercept_ = float(b)
        self.loss_history_ = loss_hist
        self.grad_norm_history_ = grad_hist
        self.history_iters_ = list(range(1, len(loss_hist) + 1))
        self.converged_ = converged
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values for feature matrix ``X``."""
        if not self.is_fitted_:
            raise RuntimeError("HuberGradientDescentRegressor must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        if len(X_arr) == 0:
            return np.empty(0, dtype=np.float64)
        return X_arr @ self.weights_ + self.intercept_

    def to_dict(self) -> dict[str, Any]:
        """Serialize Huber GD estimator parameters and optimization summary."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted HuberGradientDescentRegressor.")
        total_pts = len(self.loss_history_)
        iter_axis = (
            self.history_iters_
            if len(self.history_iters_) == total_pts
            else list(range(1, total_pts + 1))
        )
        step = max(1, total_pts // 200)
        sampled_pos = list(range(0, total_pts, step))
        if sampled_pos[-1] != total_pts - 1:
            sampled_pos.append(total_pts - 1)
        return {
            "model_type": "huber_gd",
            "params": {
                "delta": float(self.delta),
                "l2_reg": float(self.l2_reg),
                "learning_rate": float(self.learning_rate),
                "max_iter": int(self.max_iter),
                "tol": float(self.tol),
            },
            "weights": [float(v) for v in self.weights_.tolist()],
            "intercept": float(self.intercept_),
            "diagnostics": {
                "n_iter": int(self.n_iter_),
                "converged": bool(self.converged_),
                "initial_loss": float(self.loss_history_[0]),
                "final_loss": float(self.loss_history_[-1]),
                "initial_grad_norm": float(self.grad_norm_history_[0]),
                "final_grad_norm": float(self.grad_norm_history_[-1]),
                "sampled_iters": [int(iter_axis[i]) for i in sampled_pos],
                "sampled_loss": [float(self.loss_history_[i]) for i in sampled_pos],
                "sampled_grad_norm": [float(self.grad_norm_history_[i]) for i in sampled_pos],
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> HuberGradientDescentRegressor:
        """Reconstruct a fitted Huber GD estimator from serialized dict."""
        params = payload["params"]
        obj = cls(
            delta=float(params["delta"]),
            l2_reg=float(params["l2_reg"]),
            learning_rate=float(params["learning_rate"]),
            max_iter=int(params["max_iter"]),
            tol=float(params["tol"]),
        )
        obj.weights_ = np.asarray(payload["weights"], dtype=np.float64)
        obj.intercept_ = float(payload["intercept"])
        diag = payload.get("diagnostics", {})
        obj.n_iter_ = int(diag.get("n_iter", 0))
        obj.converged_ = bool(diag.get("converged", True))
        obj.history_iters_ = [int(v) for v in diag.get("sampled_iters", [])]
        obj.loss_history_ = [float(v) for v in diag.get("sampled_loss", [])]
        obj.grad_norm_history_ = [float(v) for v in diag.get("sampled_grad_norm", [])]
        obj.is_fitted_ = True
        return obj


def _fit_cart_tree(
    X: np.ndarray,
    y: np.ndarray,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    gain_accum: np.ndarray,
    depth: int = 0,
    reg_lambda: float = 0.0,
    feature_indices: np.ndarray | None = None,
    split_counts: np.ndarray | None = None,
) -> dict[str, Any]:
    """Recursively fit a deterministic exact-split CART regression tree (L2-regularized MSE)."""
    n = len(y)
    total_sum = float(np.sum(y))
    leaf_val = float(total_sum / (float(n) + reg_lambda)) if (n + reg_lambda) > 0.0 else 0.0
    if depth >= max_depth or n < min_samples_split or n < 2 * min_samples_leaf:
        return {"leaf": True, "value": leaf_val, "n_samples": int(n)}

    y_min = float(np.min(y))
    y_max = float(np.max(y))
    if y_max - y_min <= 1e-12:
        return {"leaf": True, "value": leaf_val, "n_samples": int(n)}

    parent_score = (total_sum * total_sum) / (float(n) + reg_lambda)
    best_gain = 0.0
    best_feat = -1
    best_thresh = 0.0

    n_features = X.shape[1]
    cand_features = range(n_features) if feature_indices is None else feature_indices
    left_counts = np.arange(1, n, dtype=np.float64)
    right_counts = float(n) - left_counts

    for j in cand_features:
        j_int = int(j)
        xj = X[:, j_int]
        order = np.argsort(xj, kind="mergesort")
        xs = xj[order]
        if xs[0] == xs[-1]:
            continue
        ys = y[order]
        csum = np.cumsum(ys)[:-1]
        valid = (xs[1:] != xs[:-1]) & (left_counts >= min_samples_leaf) & (right_counts >= min_samples_leaf)
        if not np.any(valid):
            continue
        right_sum = total_sum - csum
        score = (csum * csum) / (left_counts + reg_lambda) + (right_sum * right_sum) / (right_counts + reg_lambda)
        gain = np.where(valid, score - parent_score, -1.0)
        best_idx = int(np.argmax(gain))
        cand_gain = float(gain[best_idx])
        if cand_gain > best_gain + 1e-12:
            best_gain = cand_gain
            best_feat = j_int
            best_thresh = float(0.5 * (xs[best_idx] + xs[best_idx + 1]))

    if best_feat == -1:
        return {"leaf": True, "value": leaf_val, "n_samples": int(n)}

    mask = X[:, best_feat] <= best_thresh
    if not np.any(mask) or np.all(mask):
        return {"leaf": True, "value": leaf_val, "n_samples": int(n)}

    gain_accum[best_feat] += best_gain
    if split_counts is not None:
        split_counts[best_feat] += 1
    return {
        "leaf": False,
        "feature_idx": int(best_feat),
        "threshold": float(best_thresh),
        "gain": float(best_gain),
        "n_samples": int(n),
        "left": _fit_cart_tree(
            X[mask],
            y[mask],
            max_depth,
            min_samples_split,
            min_samples_leaf,
            gain_accum,
            depth + 1,
            reg_lambda=reg_lambda,
            feature_indices=feature_indices,
            split_counts=split_counts,
        ),
        "right": _fit_cart_tree(
            X[~mask],
            y[~mask],
            max_depth,
            min_samples_split,
            min_samples_leaf,
            gain_accum,
            depth + 1,
            reg_lambda=reg_lambda,
            feature_indices=feature_indices,
            split_counts=split_counts,
        ),
    }


def _count_tree_splits(node: dict[str, Any], counts: dict[int, int]) -> None:
    """Recursively accumulate internal split counts per feature index."""
    if node.get("leaf", True):
        return
    fidx = int(node["feature_idx"])
    counts[fidx] = counts.get(fidx, 0) + 1
    _count_tree_splits(node["left"], counts)
    _count_tree_splits(node["right"], counts)


def _predict_cart_tree(node: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Vectorized prediction for a serialized CART regression tree."""
    n = X.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if node["leaf"]:
        return np.full(n, float(node["value"]), dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    mask = X[:, int(node["feature_idx"])] <= float(node["threshold"])
    if np.any(mask):
        out[mask] = _predict_cart_tree(node["left"], X[mask])
    if np.any(~mask):
        out[~mask] = _predict_cart_tree(node["right"], X[~mask])
    return out


@dataclass
class GradientBoostedTreesRegressor:
    """Gradient-boosted CART trees via functional gradient descent on squared error."""

    n_estimators: int = 100
    learning_rate: float = 0.1
    max_depth: int = 3
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    reg_lambda: float = 0.0
    subsample: float = 1.0
    colsample_bytree: float = 1.0
    random_state: int | None = None

    init_prediction_: float = field(default=0.0, init=False)
    trees_: list[dict[str, Any]] = field(default_factory=list, init=False)
    train_mse_history_: list[float] = field(default_factory=list, init=False)
    feature_importances_: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), init=False
    )
    split_feature_counts_: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64), init=False
    )
    is_fitted_: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be >= 1.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if self.max_depth < 1:
            raise ValueError("max_depth must be >= 1.")
        if self.min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2.")
        if self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1.")
        if self.reg_lambda < 0.0:
            raise ValueError("reg_lambda must be >= 0.")
        if not (0.0 < self.subsample <= 1.0):
            raise ValueError("subsample must be in (0.0, 1.0].")
        if not (0.0 < self.colsample_bytree <= 1.0):
            raise ValueError("colsample_bytree must be in (0.0, 1.0].")

    def fit(self, X: np.ndarray, y: np.ndarray) -> GradientBoostedTreesRegressor:
        """Fit additive CART trees to squared-error negative gradients."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError("X must be 2-dimensional.")
        n, p = X_arr.shape
        if n == 0 or len(y_arr) != n:
            raise ValueError("X and y must be non-empty with matching row counts.")

        init_val = float(np.mean(y_arr))
        pred = np.full(n, init_val, dtype=np.float64)
        trees: list[dict[str, Any]] = []
        mse_hist: list[float] = []
        gain_accum = np.zeros(p, dtype=np.float64)
        split_counts = np.zeros(p, dtype=np.int64)

        use_stochastic = (self.subsample < 1.0) or (self.colsample_bytree < 1.0)
        rng = np.random.default_rng(42 if self.random_state is None else self.random_state) if use_stochastic else None
        n_sub_rows = max(2, int(round(self.subsample * n))) if self.subsample < 1.0 else n
        n_sub_cols = max(1, int(round(self.colsample_bytree * p))) if self.colsample_bytree < 1.0 else p

        for _ in range(self.n_estimators):
            neg_grad = y_arr - pred
            if self.subsample < 1.0 and rng is not None:
                row_idx = rng.choice(n, size=n_sub_rows, replace=False)
                X_fit = X_arr[row_idx]
                g_fit = neg_grad[row_idx]
            else:
                X_fit = X_arr
                g_fit = neg_grad

            if self.colsample_bytree < 1.0 and rng is not None:
                feat_idx = np.sort(rng.choice(p, size=n_sub_cols, replace=False))
            else:
                feat_idx = None

            tree = _fit_cart_tree(
                X_fit,
                g_fit,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                gain_accum=gain_accum,
                reg_lambda=self.reg_lambda,
                feature_indices=feat_idx,
                split_counts=split_counts,
            )
            update = _predict_cart_tree(tree, X_arr)
            pred = pred + self.learning_rate * update
            trees.append(tree)
            mse_hist.append(float(np.mean((y_arr - pred) ** 2)))

        total_gain = float(np.sum(gain_accum))
        if total_gain > 0.0:
            importances = gain_accum / total_gain
        else:
            importances = np.zeros(p, dtype=np.float64)

        self.init_prediction_ = init_val
        self.trees_ = trees
        self.train_mse_history_ = mse_hist
        self.feature_importances_ = importances
        self.split_feature_counts_ = split_counts
        self.is_fitted_ = True
        return self

    def split_diagnostics(self, feature_names: list[str] | None = None) -> dict[str, Any]:
        """Quantify feature split diversity and concentration across fitted trees."""
        if not self.is_fitted_:
            raise RuntimeError("GradientBoostedTreesRegressor must be fitted before split_diagnostics().")
        counts = self.split_feature_counts_
        if len(counts) == 0:
            raw_counts: dict[int, int] = {}
            for tree in self.trees_:
                _count_tree_splits(tree, raw_counts)
            p = max(len(self.feature_importances_), (max(raw_counts) + 1) if raw_counts else 0)
            counts = np.zeros(p, dtype=np.int64)
            for fidx, cnt in raw_counts.items():
                if fidx < p:
                    counts[fidx] = cnt
        total_splits = int(np.sum(counts))
        distinct_features = int(np.sum(counts > 0))
        if total_splits > 0:
            shares = counts.astype(np.float64) / float(total_splits)
            top1_idx = int(np.argmax(counts))
            top1_share = float(shares[top1_idx])
            hhi = float(np.sum(shares ** 2))
            nonzero = shares[shares > 0]
            entropy = float(-np.sum(nonzero * np.log(nonzero)))
            effective_features = float(np.exp(entropy))
        else:
            top1_idx = -1
            top1_share = 0.0
            hhi = 0.0
            effective_features = 0.0
        top1_name = (
            feature_names[top1_idx]
            if (feature_names is not None and 0 <= top1_idx < len(feature_names))
            else (f"feature_{top1_idx}" if top1_idx >= 0 else "none")
        )
        return {
            "total_splits": total_splits,
            "distinct_split_features": distinct_features,
            "top1_feature_idx": top1_idx,
            "top1_feature_name": top1_name,
            "top1_split_share": top1_share,
            "split_hhi": hhi,
            "effective_split_features": effective_features,
        }

    def staged_predict(self, X: np.ndarray) -> np.ndarray:
        """Return cumulative predictions of shape ``(n_estimators, n_samples)``."""
        if not self.is_fitted_:
            raise RuntimeError("GradientBoostedTreesRegressor must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        n = X_arr.shape[0]
        if n == 0:
            return np.empty((len(self.trees_), 0), dtype=np.float64)
        staged = np.empty((len(self.trees_), n), dtype=np.float64)
        pred = np.full(n, self.init_prediction_, dtype=np.float64)
        for idx, tree in enumerate(self.trees_):
            pred = pred + self.learning_rate * _predict_cart_tree(tree, X_arr)
            staged[idx] = pred
        return staged

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values using all boosting stages."""
        if not self.is_fitted_:
            raise RuntimeError("GradientBoostedTreesRegressor must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        n = X_arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float64)
        pred = np.full(n, self.init_prediction_, dtype=np.float64)
        for tree in self.trees_:
            pred = pred + self.learning_rate * _predict_cart_tree(tree, X_arr)
        return pred

    def to_dict(self) -> dict[str, Any]:
        """Serialize full ensemble of CART trees to JSON-compatible dict."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted GradientBoostedTreesRegressor.")
        return {
            "model_type": "gbdt",
            "params": {
                "n_estimators": int(self.n_estimators),
                "learning_rate": float(self.learning_rate),
                "max_depth": int(self.max_depth),
                "min_samples_split": int(self.min_samples_split),
                "min_samples_leaf": int(self.min_samples_leaf),
                "reg_lambda": float(self.reg_lambda),
                "subsample": float(self.subsample),
                "colsample_bytree": float(self.colsample_bytree),
                "random_state": None if self.random_state is None else int(self.random_state),
            },
            "init_prediction": float(self.init_prediction_),
            "trees": self.trees_,
            "diagnostics": {
                "train_mse_history": [float(v) for v in self.train_mse_history_],
                "train_rmse_history": [float(np.sqrt(v)) for v in self.train_mse_history_],
                "feature_importances": [float(v) for v in self.feature_importances_.tolist()],
                "split_feature_counts": [int(v) for v in self.split_feature_counts_.tolist()],
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GradientBoostedTreesRegressor:
        """Reconstruct a fitted GBDT estimator from serialized dict."""
        params = payload["params"]
        raw_rs = params.get("random_state", None)
        obj = cls(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            min_samples_split=int(params["min_samples_split"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            reg_lambda=float(params.get("reg_lambda", 0.0)),
            subsample=float(params.get("subsample", 1.0)),
            colsample_bytree=float(params.get("colsample_bytree", 1.0)),
            random_state=None if raw_rs is None else int(raw_rs),
        )
        obj.init_prediction_ = float(payload["init_prediction"])
        obj.trees_ = list(payload["trees"])
        diag = payload.get("diagnostics", {})
        obj.train_mse_history_ = [float(v) for v in diag.get("train_mse_history", [])]
        obj.feature_importances_ = np.asarray(diag.get("feature_importances", []), dtype=np.float64)
        if "split_feature_counts" in diag:
            obj.split_feature_counts_ = np.asarray(diag["split_feature_counts"], dtype=np.int64)
        else:
            raw_counts: dict[int, int] = {}
            for tree in obj.trees_:
                _count_tree_splits(tree, raw_counts)
            p = max(len(obj.feature_importances_), (max(raw_counts) + 1) if raw_counts else 0)
            counts = np.zeros(p, dtype=np.int64)
            for fidx, cnt in raw_counts.items():
                if fidx < p:
                    counts[fidx] = cnt
            obj.split_feature_counts_ = counts
        obj.is_fitted_ = True
        return obj


@dataclass
class TrainedModelBundle:
    """Self-contained model artifact combining preprocessor, estimator, and metadata."""

    name: str
    preprocessor: QuoteFeaturePreprocessor | EngineeredFeaturePreprocessor
    estimator: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Transform quote-time features and generate USD/mile rate predictions."""
        X = self.preprocessor.transform(df)
        return self.estimator.predict(X)

    def predict_with_escalation_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate predictions alongside Week 1 pricing-desk escalation guardrails."""
        preds = self.predict(df)
        regimes = (
            pickup_regime(df)
            if "hours_to_pickup" in df.columns
            else pd.Series(["unknown"] * len(df), index=df.index)
        )
        missing_count = np.zeros(len(df), dtype=int)
        for col in QUOTE_TIME_FEATURES:
            if col in df.columns:
                missing_count += df[col].isna().to_numpy(dtype=int)
            else:
                missing_count += 1

        escalate = (regimes.to_numpy() == "urgent") | (missing_count >= 3)
        reasons: list[str] = []
        for reg, n_miss in zip(regimes.to_numpy(), missing_count):
            if reg == "urgent" and n_miss >= 3:
                reasons.append("urgent_and_sparse_features")
            elif reg == "urgent":
                reasons.append("urgent_pickup_lt_2h")
            elif n_miss >= 3:
                reasons.append("sparse_quote_features_ge_3_missing")
            elif reg == "unknown":
                reasons.append("unknown_lead_time_median_imputed")
            else:
                reasons.append("auto_quote_ok")

        return pd.DataFrame(
            {
                "predicted_rate_usd_per_mile": preds,
                "pickup_regime": regimes.to_numpy(),
                "n_missing_quote_features": missing_count,
                "escalate_to_pricing_desk": escalate,
                "fallback_reason": reasons,
            },
            index=df.index,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete bundle to a portable JSON dictionary."""
        return {
            "schema_version": MODEL_SCHEMA_VERSION,
            "name": self.name,
            "metadata": self.metadata,
            "preprocessor": self.preprocessor.to_dict(),
            "estimator": self.estimator.to_dict(),
        }

    def save(self, path: str | Path) -> Path:
        """Write serialized JSON artifact to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TrainedModelBundle:
        """Load bundle from parsed JSON dictionary."""
        prep_payload = payload["preprocessor"]
        if prep_payload.get("preprocessor_type") == PREPROCESSOR_TYPE_ENGINEERED:
            preprocessor: QuoteFeaturePreprocessor | EngineeredFeaturePreprocessor = (
                EngineeredFeaturePreprocessor.from_dict(prep_payload)
            )
        else:
            preprocessor = QuoteFeaturePreprocessor.from_dict(prep_payload)

        est_payload = payload["estimator"]
        model_type = est_payload["model_type"]
        if model_type == "gd_ridge":
            estimator: Any = GradientDescentRidgeRegressor.from_dict(est_payload)
        elif model_type == "huber_gd":
            estimator = HuberGradientDescentRegressor.from_dict(est_payload)
        elif model_type == "gbdt":
            estimator = GradientBoostedTreesRegressor.from_dict(est_payload)
        elif model_type in {"mlp", "linear_residual_gbdt", "stacked_ensemble"}:
            from src.advanced_models import deserialize_advanced_estimator

            estimator = deserialize_advanced_estimator(est_payload)
        else:
            raise ValueError(f"Unsupported model_type in artifact: {model_type!r}")
        return cls(
            name=str(payload["name"]),
            preprocessor=preprocessor,
            estimator=estimator,
            metadata=dict(payload.get("metadata", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> TrainedModelBundle:
        """Read and deserialize a saved JSON model artifact."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
