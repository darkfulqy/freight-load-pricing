"""Week 4 pure-NumPy advanced tabular architectures: MLP, Linear-Residual GBDT, and OOF Stacking.

All models strictly obey the repository's zero-external-ML-dependency contract
(NumPy + Python stdlib only), deterministic seeding, zero-leakage fitting, and
portable JSON serialization compatible with ``TrainedModelBundle``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.models import (
    GradientBoostedTreesRegressor,
    GradientDescentRidgeRegressor,
    HuberGradientDescentRegressor,
)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Overflow-safe logistic sigmoid."""
    z_clip = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _activate(z: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Compute activation output and exact elementwise derivative d(act)/dz."""
    if name == "silu":
        sig = _sigmoid(z)
        act = z * sig
        dact = sig * (1.0 + z * (1.0 - sig))
        return act, dact
    if name == "tanh":
        act = np.tanh(z)
        dact = 1.0 - act * act
        return act, dact
    if name == "relu":
        act = np.maximum(0.0, z)
        dact = (z > 0.0).astype(np.float64)
        return act, dact
    raise ValueError(f"Unsupported activation: {name!r}. Choose from 'silu', 'tanh', 'relu'.")


def project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}.

    Implements Duchi et al. (2008) O(K log K) exact projection.
    """
    arr = np.asarray(v, dtype=np.float64).ravel()
    k = len(arr)
    if k == 0:
        return np.empty(0, dtype=np.float64)
    if k == 1:
        return np.ones(1, dtype=np.float64)
    u = np.sort(arr)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, k + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1])
    theta = float(cssv[rho] / float(rho + 1))
    w = np.maximum(arr - theta, 0.0)
    s = float(np.sum(w))
    return w / s if s > 0.0 else np.full(k, 1.0 / float(k), dtype=np.float64)


def _solve_simplex_weights(
    Z: np.ndarray,
    y: np.ndarray,
    l2_to_equal: float = 1.0,
    max_iter: int = 800,
    tol: float = 1e-10,
) -> np.ndarray:
    """Minimize 0.5/n * ||Z w - y||^2 + 0.5 * l2 * ||w - 1/K||^2 subject to w in simplex."""
    n, k = Z.shape
    w_equal = np.full(k, 1.0 / float(k), dtype=np.float64)
    if k == 1:
        return w_equal
    gram = (Z.T @ Z) / float(n)
    rhs = (Z.T @ y) / float(n)
    eigvals = np.linalg.eigvalsh(gram)
    lip = float(max(eigvals[-1], 0.0)) + float(l2_to_equal)
    step = 1.0 / max(lip, 1e-8)

    w = w_equal.copy()
    for _ in range(max_iter):
        grad = gram @ w - rhs + l2_to_equal * (w - w_equal)
        w_next = project_to_simplex(w - step * grad)
        if float(np.max(np.abs(w_next - w))) < tol:
            w = w_next
            break
        w = w_next
    return w


def _solve_ridge_meta(
    Z: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 50.0,
) -> tuple[np.ndarray, float]:
    """Closed-form L2-regularized linear meta-learner (unpenalized intercept)."""
    n, k = Z.shape
    z_mean = np.mean(Z, axis=0)
    y_mean = float(np.mean(y))
    Zc = Z - z_mean
    yc = y - y_mean
    # Shrink weights toward zero with scaled penalty n * l2_reg matching GD Ridge convention
    A = (Zc.T @ Zc) / float(n) + float(l2_reg) * np.eye(k, dtype=np.float64)
    b = (Zc.T @ yc) / float(n)
    w = np.linalg.solve(A, b)
    intercept = y_mean - float(z_mean @ w)
    return w.astype(np.float64), float(intercept)


@dataclass
class MLPRegressor:
    """Pure-NumPy tabular MLP with AdamW, cosine LR, dropout, optional linear skip & early stopping.

    When ``val_fraction > 0``, early stopping uses strictly the chronological tail of
    the training matrix ``X`` (never touching any outer validation or holdout fold).
    """

    hidden_dims: tuple[int, ...] = (32, 16)
    activation: str = "silu"
    loss: str = "mse"
    huber_delta: float = 2.0
    learning_rate: float = 0.005
    weight_decay: float = 0.2
    dropout: float = 0.2
    batch_size: int = 128
    max_epochs: int = 120
    early_stopping_patience: int = 15
    val_fraction: float = 0.15
    use_skip: bool = False
    cosine_lr: bool = True
    max_grad_norm: float = 5.0
    seed: int = 42

    weights_: list[np.ndarray] = field(default_factory=list, init=False)
    biases_: list[np.ndarray] = field(default_factory=list, init=False)
    skip_weights_: np.ndarray | None = field(default=None, init=False)
    train_loss_history_: list[float] = field(default_factory=list, init=False)
    val_loss_history_: list[float] = field(default_factory=list, init=False)
    best_epoch_: int = field(default=0, init=False)
    n_params_: int = field(default=0, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.hidden_dims = tuple(int(h) for h in self.hidden_dims)
        if not self.hidden_dims or any(h < 1 for h in self.hidden_dims):
            raise ValueError("hidden_dims must be a non-empty tuple of positive integers.")
        if self.activation not in {"silu", "tanh", "relu"}:
            raise ValueError(f"Unsupported activation: {self.activation!r}.")
        if self.loss not in {"mse", "huber"}:
            raise ValueError(f"Unsupported loss: {self.loss!r}.")
        if self.huber_delta <= 0.0:
            raise ValueError("huber_delta must be > 0.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be >= 0.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0.0, 1.0).")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be >= 1.")
        if not (0.0 <= self.val_fraction < 0.5):
            raise ValueError("val_fraction must be in [0.0, 0.5).")

    def _init_params(self, input_dim: int, y_mean: float, rng: np.random.Generator) -> None:
        dims = [input_dim, *self.hidden_dims, 1]
        weights: list[np.ndarray] = []
        biases: list[np.ndarray] = []
        for idx in range(len(dims) - 1):
            fan_in, fan_out = dims[idx], dims[idx + 1]
            if idx == len(dims) - 2:
                # Small output weight init keeps initial predictions tightly centered near y_mean
                scale = 0.1 / np.sqrt(float(fan_in))
                b = np.array([float(y_mean)], dtype=np.float64)
            else:
                if self.activation in {"relu", "silu"}:
                    scale = np.sqrt(2.0 / float(fan_in))
                else:
                    scale = np.sqrt(2.0 / float(fan_in + fan_out))
                b = np.zeros(fan_out, dtype=np.float64)
            W = rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float64)
            weights.append(W)
            biases.append(b)
        self.weights_ = weights
        self.biases_ = biases
        self.skip_weights_ = np.zeros(input_dim, dtype=np.float64) if self.use_skip else None
        self.n_params_ = int(
            sum(W.size for W in weights)
            + sum(b.size for b in biases)
            + (input_dim if self.use_skip else 0)
        )

    def _data_loss_and_grad_pred(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Exact empirical data loss (MSE or Huber) and dL/dy_pred."""
        n = len(y_true)
        resid = y_pred - y_true
        if self.loss == "mse":
            loss_val = float(0.5 * np.mean(resid ** 2))
            grad_pred = resid / float(n)
            return loss_val, grad_pred
        abs_r = np.abs(resid)
        d = float(self.huber_delta)
        quad = abs_r <= d
        elem_loss = np.where(quad, 0.5 * resid ** 2, d * (abs_r - 0.5 * d))
        loss_val = float(np.mean(elem_loss))
        grad_pred = np.clip(resid, -d, d) / float(n)
        return loss_val, grad_pred

    def _loss_and_grads(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, list[np.ndarray], list[np.ndarray], np.ndarray | None]:
        """Exact analytical forward and backward pass for empirical data loss."""
        n = X.shape[0]
        n_hidden = len(self.hidden_dims)
        h_inputs: list[np.ndarray] = [X]
        dact_cache: list[np.ndarray] = []
        drop_masks: list[np.ndarray | None] = []

        h = X
        for layer_idx in range(n_hidden):
            z = h @ self.weights_[layer_idx] + self.biases_[layer_idx]
            a, dact = _activate(z, self.activation)
            dact_cache.append(dact)
            if training and self.dropout > 0.0:
                if rng is None:
                    raise ValueError("rng must be provided when training with dropout > 0.")
                keep_prob = 1.0 - self.dropout
                mask = (rng.random(a.shape) < keep_prob).astype(np.float64) / keep_prob
                h = a * mask
                drop_masks.append(mask)
            else:
                h = a
                drop_masks.append(None)
            h_inputs.append(h)

        out = (h @ self.weights_[-1] + self.biases_[-1]).ravel()
        if self.use_skip and self.skip_weights_ is not None:
            out = out + X @ self.skip_weights_

        loss_val, d_out_1d = self._data_loss_and_grad_pred(out, y)
        d_out = d_out_1d.reshape(n, 1)

        grad_W: list[np.ndarray] = [np.empty_like(W) for W in self.weights_]
        grad_b: list[np.ndarray] = [np.empty_like(b) for b in self.biases_]

        grad_W[-1] = h_inputs[-1].T @ d_out
        grad_b[-1] = np.sum(d_out, axis=0)
        grad_skip = (X.T @ d_out_1d) if (self.use_skip and self.skip_weights_ is not None) else None

        dh = d_out @ self.weights_[-1].T
        for layer_idx in range(n_hidden - 1, -1, -1):
            mask = drop_masks[layer_idx]
            da = dh * mask if mask is not None else dh
            dz = da * dact_cache[layer_idx]
            grad_W[layer_idx] = h_inputs[layer_idx].T @ dz
            grad_b[layer_idx] = np.sum(dz, axis=0)
            if layer_idx > 0:
                dh = dz @ self.weights_[layer_idx].T

        return loss_val, grad_W, grad_b, grad_skip

    def _clone_weights(self) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray | None]:
        return (
            [W.copy() for W in self.weights_],
            [b.copy() for b in self.biases_],
            None if self.skip_weights_ is None else self.skip_weights_.copy(),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLPRegressor:
        """Train tabular MLP via mini-batch AdamW with optional chronological early stopping."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError("X must be 2-dimensional.")
        n, p = X_arr.shape
        if n == 0 or len(y_arr) != n:
            raise ValueError("X and y must be non-empty with matching row counts.")

        rng = np.random.default_rng(self.seed)

        # Chronological tail early-stopping split strictly inside the training fold
        use_es = self.val_fraction > 0.0 and n >= 40
        if use_es:
            n_val = max(8, int(round(n * self.val_fraction)))
            n_tr = n - n_val
            X_tr, y_tr = X_arr[:n_tr], y_arr[:n_tr]
            X_val, y_val = X_arr[n_tr:], y_arr[n_tr:]
        else:
            X_tr, y_tr = X_arr, y_arr
            X_val, y_val = None, None
            n_tr = n

        self._init_params(p, float(np.mean(y_tr)), rng)

        # AdamW state
        m_W = [np.zeros_like(W) for W in self.weights_]
        v_W = [np.zeros_like(W) for W in self.weights_]
        m_b = [np.zeros_like(b) for b in self.biases_]
        v_b = [np.zeros_like(b) for b in self.biases_]
        m_skip = np.zeros_like(self.skip_weights_) if self.skip_weights_ is not None else None
        v_skip = np.zeros_like(self.skip_weights_) if self.skip_weights_ is not None else None

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        train_hist: list[float] = []
        val_hist: list[float] = []

        best_val = float("inf")
        best_state = self._clone_weights()
        best_epoch = 0
        no_improve = 0

        for epoch in range(1, self.max_epochs + 1):
            if self.cosine_lr and self.max_epochs > 1:
                cos_factor = 0.5 * (1.0 + np.cos(np.pi * float(epoch - 1) / float(self.max_epochs)))
                lr_t = self.learning_rate * (0.1 + 0.9 * float(cos_factor))
            else:
                lr_t = self.learning_rate

            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, self.batch_size):
                batch_idx = perm[start : start + self.batch_size]
                Xb = X_tr[batch_idx]
                yb = y_tr[batch_idx]
                _, gW, gb, gskip = self._loss_and_grads(Xb, yb, training=True, rng=rng)

                # Global gradient norm clipping for numerical stability
                sq_norm = sum(float(np.sum(g * g)) for g in gW) + sum(float(np.sum(g * g)) for g in gb)
                if gskip is not None:
                    sq_norm += float(np.sum(gskip * gskip))
                grad_norm = float(np.sqrt(sq_norm))
                if self.max_grad_norm > 0.0 and grad_norm > self.max_grad_norm:
                    scale = self.max_grad_norm / grad_norm
                    gW = [g * scale for g in gW]
                    gb = [g * scale for g in gb]
                    if gskip is not None:
                        gskip = gskip * scale

                step += 1
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step

                for i in range(len(self.weights_)):
                    # Decoupled weight decay (AdamW) on weights only, never biases
                    if self.weight_decay > 0.0:
                        self.weights_[i] *= 1.0 - lr_t * self.weight_decay
                    m_W[i] = beta1 * m_W[i] + (1.0 - beta1) * gW[i]
                    v_W[i] = beta2 * v_W[i] + (1.0 - beta2) * (gW[i] * gW[i])
                    self.weights_[i] -= lr_t * (m_W[i] / bc1) / (np.sqrt(v_W[i] / bc2) + eps)

                    m_b[i] = beta1 * m_b[i] + (1.0 - beta1) * gb[i]
                    v_b[i] = beta2 * v_b[i] + (1.0 - beta2) * (gb[i] * gb[i])
                    self.biases_[i] -= lr_t * (m_b[i] / bc1) / (np.sqrt(v_b[i] / bc2) + eps)

                if self.skip_weights_ is not None and gskip is not None and m_skip is not None and v_skip is not None:
                    if self.weight_decay > 0.0:
                        self.skip_weights_ *= 1.0 - lr_t * self.weight_decay
                    m_skip = beta1 * m_skip + (1.0 - beta1) * gskip
                    v_skip = beta2 * v_skip + (1.0 - beta2) * (gskip * gskip)
                    self.skip_weights_ -= lr_t * (m_skip / bc1) / (np.sqrt(v_skip / bc2) + eps)

            # Eval losses in deterministic eval mode (no dropout)
            tr_pred = self._forward_eval(X_tr)
            tr_loss, _ = self._data_loss_and_grad_pred(tr_pred, y_tr)
            train_hist.append(float(tr_loss))

            if use_es and X_val is not None and y_val is not None:
                val_pred = self._forward_eval(X_val)
                val_loss, _ = self._data_loss_and_grad_pred(val_pred, y_val)
                val_hist.append(float(val_loss))
                if val_loss < best_val - 1e-7:
                    best_val = float(val_loss)
                    best_state = self._clone_weights()
                    best_epoch = epoch
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.early_stopping_patience:
                        break
            else:
                best_epoch = epoch

        if use_es and best_epoch > 0:
            self.weights_, self.biases_, self.skip_weights_ = best_state

        self.train_loss_history_ = train_hist
        self.val_loss_history_ = val_hist
        self.best_epoch_ = int(best_epoch)
        self.is_fitted_ = True
        return self

    def _forward_eval(self, X: np.ndarray) -> np.ndarray:
        h = X
        for layer_idx in range(len(self.hidden_dims)):
            z = h @ self.weights_[layer_idx] + self.biases_[layer_idx]
            h, _ = _activate(z, self.activation)
        out = (h @ self.weights_[-1] + self.biases_[-1]).ravel()
        if self.use_skip and self.skip_weights_ is not None:
            out = out + X @ self.skip_weights_
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Deterministic inference (eval mode, dropout disabled)."""
        if not self.is_fitted_:
            raise RuntimeError("MLPRegressor must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        return self._forward_eval(X_arr)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted MLP weights and training diagnostics to JSON-compatible dict."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted MLPRegressor.")
        return {
            "model_type": "mlp",
            "params": {
                "hidden_dims": [int(h) for h in self.hidden_dims],
                "activation": self.activation,
                "loss": self.loss,
                "huber_delta": float(self.huber_delta),
                "learning_rate": float(self.learning_rate),
                "weight_decay": float(self.weight_decay),
                "dropout": float(self.dropout),
                "batch_size": int(self.batch_size),
                "max_epochs": int(self.max_epochs),
                "early_stopping_patience": int(self.early_stopping_patience),
                "val_fraction": float(self.val_fraction),
                "use_skip": bool(self.use_skip),
                "cosine_lr": bool(self.cosine_lr),
                "max_grad_norm": float(self.max_grad_norm),
                "seed": int(self.seed),
            },
            "weights": [W.tolist() for W in self.weights_],
            "biases": [b.tolist() for b in self.biases_],
            "skip_weights": None if self.skip_weights_ is None else self.skip_weights_.tolist(),
            "diagnostics": {
                "best_epoch": int(self.best_epoch_),
                "n_params": int(self.n_params_),
                "train_loss_history": [float(v) for v in self.train_loss_history_],
                "val_loss_history": [float(v) for v in self.val_loss_history_],
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MLPRegressor:
        """Reconstruct a fitted MLPRegressor from serialized dict."""
        params = payload["params"]
        obj = cls(
            hidden_dims=tuple(int(h) for h in params["hidden_dims"]),
            activation=str(params["activation"]),
            loss=str(params["loss"]),
            huber_delta=float(params["huber_delta"]),
            learning_rate=float(params["learning_rate"]),
            weight_decay=float(params["weight_decay"]),
            dropout=float(params["dropout"]),
            batch_size=int(params["batch_size"]),
            max_epochs=int(params["max_epochs"]),
            early_stopping_patience=int(params["early_stopping_patience"]),
            val_fraction=float(params["val_fraction"]),
            use_skip=bool(params["use_skip"]),
            cosine_lr=bool(params.get("cosine_lr", True)),
            max_grad_norm=float(params.get("max_grad_norm", 5.0)),
            seed=int(params["seed"]),
        )
        obj.weights_ = [np.asarray(W, dtype=np.float64) for W in payload["weights"]]
        obj.biases_ = [np.asarray(b, dtype=np.float64) for b in payload["biases"]]
        raw_skip = payload.get("skip_weights")
        obj.skip_weights_ = None if raw_skip is None else np.asarray(raw_skip, dtype=np.float64)
        diag = payload.get("diagnostics", {})
        obj.best_epoch_ = int(diag.get("best_epoch", 0))
        obj.n_params_ = int(diag.get("n_params", 0))
        obj.train_loss_history_ = [float(v) for v in diag.get("train_loss_history", [])]
        obj.val_loss_history_ = [float(v) for v in diag.get("val_loss_history", [])]
        obj.is_fitted_ = True
        return obj


@dataclass
class LinearResidualGBDTRegressor:
    """Two-stage hybrid: L2 Ridge captures global linear signal, stochastic GBDT fits residuals.

    Specifically addresses Week 3's GBDT feature_idx=4 collapse by removing the linear
    lead-time and quote-quality trend before boosting trees on residual interactions.
    """

    ridge_params: dict[str, Any] = field(
        default_factory=lambda: {"l2_reg": 3.0, "learning_rate": 0.05, "max_iter": 3000, "tol": 1e-8}
    )
    gbdt_params: dict[str, Any] = field(
        default_factory=lambda: {
            "n_estimators": 20,
            "learning_rate": 0.02,
            "max_depth": 2,
            "min_samples_split": 80,
            "min_samples_leaf": 40,
            "reg_lambda": 50.0,
            "subsample": 0.8,
            "colsample_bytree": 0.5,
            "random_state": 42,
        }
    )
    residual_scale: float = 1.0

    ridge_: GradientDescentRidgeRegressor | None = field(default=None, init=False)
    gbdt_: GradientBoostedTreesRegressor | None = field(default=None, init=False)
    stage1_train_rmse_: float = field(default=0.0, init=False)
    stage2_train_rmse_: float = field(default=0.0, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearResidualGBDTRegressor:
        """Fit Stage-1 Ridge then Stage-2 stochastic GBDT on Stage-1 residuals."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        ridge = GradientDescentRidgeRegressor(**self.ridge_params).fit(X_arr, y_arr)
        pred_stage1 = ridge.predict(X_arr)
        residuals = y_arr - pred_stage1

        gbdt = GradientBoostedTreesRegressor(**self.gbdt_params).fit(X_arr, residuals)
        pred_stage2 = pred_stage1 + self.residual_scale * gbdt.predict(X_arr)

        self.ridge_ = ridge
        self.gbdt_ = gbdt
        self.stage1_train_rmse_ = float(np.sqrt(np.mean((y_arr - pred_stage1) ** 2)))
        self.stage2_train_rmse_ = float(np.sqrt(np.mean((y_arr - pred_stage2) ** 2)))
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Combine Stage-1 linear prediction with Stage-2 residual tree correction."""
        if not self.is_fitted_ or self.ridge_ is None or self.gbdt_ is None:
            raise RuntimeError("LinearResidualGBDTRegressor must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        return self.ridge_.predict(X_arr) + self.residual_scale * self.gbdt_.predict(X_arr)

    def split_diagnostics(self, feature_names: list[str] | None = None) -> dict[str, Any]:
        """Expose Stage-2 residual GBDT split diversity diagnostics."""
        if not self.is_fitted_ or self.gbdt_ is None:
            raise RuntimeError("LinearResidualGBDTRegressor must be fitted first.")
        return self.gbdt_.split_diagnostics(feature_names=feature_names)

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted_ or self.ridge_ is None or self.gbdt_ is None:
            raise RuntimeError("Cannot serialize an unfitted LinearResidualGBDTRegressor.")
        return {
            "model_type": "linear_residual_gbdt",
            "params": {
                "ridge_params": dict(self.ridge_params),
                "gbdt_params": dict(self.gbdt_params),
                "residual_scale": float(self.residual_scale),
            },
            "stage1_ridge": self.ridge_.to_dict(),
            "stage2_gbdt": self.gbdt_.to_dict(),
            "diagnostics": {
                "stage1_train_rmse": float(self.stage1_train_rmse_),
                "stage2_train_rmse": float(self.stage2_train_rmse_),
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LinearResidualGBDTRegressor:
        params = payload["params"]
        obj = cls(
            ridge_params=dict(params["ridge_params"]),
            gbdt_params=dict(params["gbdt_params"]),
            residual_scale=float(params.get("residual_scale", 1.0)),
        )
        obj.ridge_ = GradientDescentRidgeRegressor.from_dict(payload["stage1_ridge"])
        obj.gbdt_ = GradientBoostedTreesRegressor.from_dict(payload["stage2_gbdt"])
        diag = payload.get("diagnostics", {})
        obj.stage1_train_rmse_ = float(diag.get("stage1_train_rmse", 0.0))
        obj.stage2_train_rmse_ = float(diag.get("stage2_train_rmse", 0.0))
        obj.is_fitted_ = True
        return obj


def build_estimator_from_spec(spec: dict[str, Any]) -> Any:
    """Instantiate an unfitted estimator from a declarative spec dict."""
    mtype = spec["model_type"]
    params = dict(spec.get("params", {}))
    if mtype == "gd_ridge":
        return GradientDescentRidgeRegressor(**params)
    if mtype == "huber_gd":
        return HuberGradientDescentRegressor(**params)
    if mtype == "gbdt":
        return GradientBoostedTreesRegressor(**params)
    if mtype == "mlp":
        if "hidden_dims" in params and isinstance(params["hidden_dims"], list):
            params["hidden_dims"] = tuple(int(h) for h in params["hidden_dims"])
        return MLPRegressor(**params)
    if mtype == "linear_residual_gbdt":
        return LinearResidualGBDTRegressor(**params)
    raise ValueError(f"Unsupported base estimator spec model_type: {mtype!r}")


def deserialize_any_estimator(payload: dict[str, Any]) -> Any:
    """Deserialize any Week 2, Week 3, or Week 4 estimator payload."""
    mtype = payload["model_type"]
    if mtype == "gd_ridge":
        return GradientDescentRidgeRegressor.from_dict(payload)
    if mtype == "huber_gd":
        return HuberGradientDescentRegressor.from_dict(payload)
    if mtype == "gbdt":
        return GradientBoostedTreesRegressor.from_dict(payload)
    return deserialize_advanced_estimator(payload)


def _make_inner_expanding_indices(
    n_rows: int,
    n_splits: int = 3,
    min_train_frac: float = 0.40,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build strictly chronological inner expanding-window index splits on pre-ordered X."""
    min_train = max(30, int(round(n_rows * min_train_frac)))
    rem = n_rows - min_train
    if rem < n_splits * 10:
        # Fallback for small unit-test matrices: contiguous K-fold inside X
        fold_size = max(1, n_rows // max(2, n_splits))
        splits: list[tuple[np.ndarray, np.ndarray]] = []
        all_idx = np.arange(n_rows, dtype=int)
        for k in range(max(2, n_splits)):
            start = k * fold_size
            end = n_rows if k == max(2, n_splits) - 1 else min(n_rows, (k + 1) * fold_size)
            va = all_idx[start:end]
            tr = np.concatenate([all_idx[:start], all_idx[end:]])
            if len(tr) > 0 and len(va) > 0:
                splits.append((tr, va))
        return splits

    block = rem // n_splits
    splits = []
    for k in range(n_splits):
        train_end = min_train + k * block
        val_end = n_rows if k == n_splits - 1 else train_end + block
        tr = np.arange(0, train_end, dtype=int)
        va = np.arange(train_end, val_end, dtype=int)
        splits.append((tr, va))
    return splits


@dataclass
class StackedEnsembleRegressor:
    """Zero-leakage Out-of-Fold Stacked Ensemble across diverse tabular model families.

    Inner expanding-window OOF predictions are generated strictly inside the training fold
    ``(X, y)`` to fit the meta-learner (either simplex-constrained convex blend or L2 Ridge),
    and all base estimators are then refit on 100% of ``(X, y)`` for inference.
    """

    base_specs: list[dict[str, Any]]
    meta_mode: str = "convex_simplex"
    meta_l2: float = 1.0
    n_inner_splits: int = 3
    inner_min_train_frac: float = 0.40

    base_names_: list[str] = field(default_factory=list, init=False)
    base_estimators_: list[Any] = field(default_factory=list, init=False)
    meta_weights_: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64), init=False)
    meta_intercept_: float = field(default=0.0, init=False)
    oof_pred_corr_: list[list[float]] = field(default_factory=list, init=False)
    oof_resid_corr_: list[list[float]] = field(default_factory=list, init=False)
    base_oof_rmse_: dict[str, float] = field(default_factory=dict, init=False)
    meta_oof_rmse_: float = field(default=0.0, init=False)
    n_oof_rows_: int = field(default=0, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if len(self.base_specs) < 2:
            raise ValueError("StackedEnsembleRegressor requires at least 2 base_specs.")
        if self.meta_mode not in {"convex_simplex", "ridge", "equal"}:
            raise ValueError(f"Unsupported meta_mode: {self.meta_mode!r}.")
        if self.meta_l2 < 0.0:
            raise ValueError("meta_l2 must be >= 0.")

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        inner_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> StackedEnsembleRegressor:
        """Fit meta-learner on strictly inner-CV OOF predictions, then refit base models."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n = X_arr.shape[0]
        k = len(self.base_specs)
        names = [str(spec.get("name", f"base_{i}")) for i, spec in enumerate(self.base_specs)]

        splits = (
            inner_splits
            if inner_splits is not None
            else _make_inner_expanding_indices(n, n_splits=self.n_inner_splits, min_train_frac=self.inner_min_train_frac)
        )

        oof_preds_chunks: list[np.ndarray] = []
        oof_y_chunks: list[np.ndarray] = []
        for tr_idx, va_idx in splits:
            Z_va = np.empty((len(va_idx), k), dtype=np.float64)
            for j, spec in enumerate(self.base_specs):
                est = build_estimator_from_spec(spec)
                est.fit(X_arr[tr_idx], y_arr[tr_idx])
                Z_va[:, j] = est.predict(X_arr[va_idx])
            oof_preds_chunks.append(Z_va)
            oof_y_chunks.append(y_arr[va_idx])

        Z_oof = np.vstack(oof_preds_chunks)
        y_oof = np.concatenate(oof_y_chunks)

        if self.meta_mode == "convex_simplex":
            meta_w = _solve_simplex_weights(Z_oof, y_oof, l2_to_equal=self.meta_l2)
            meta_b = 0.0
        elif self.meta_mode == "ridge":
            meta_w, meta_b = _solve_ridge_meta(Z_oof, y_oof, l2_reg=self.meta_l2)
        else:
            meta_w = np.full(k, 1.0 / float(k), dtype=np.float64)
            meta_b = 0.0

        meta_oof_pred = meta_b + Z_oof @ meta_w
        base_oof_rmse = {
            names[j]: float(np.sqrt(np.mean((y_oof - Z_oof[:, j]) ** 2)))
            for j in range(k)
        }
        meta_oof_rmse = float(np.sqrt(np.mean((y_oof - meta_oof_pred) ** 2)))

        # Compute base-learner prediction & residual correlation matrices on OOF
        pred_corr = np.corrcoef(Z_oof.T)
        resid_mat = y_oof[:, None] - Z_oof
        resid_corr = np.corrcoef(resid_mat.T)
        pred_corr = np.nan_to_num(pred_corr, nan=0.0)
        resid_corr = np.nan_to_num(resid_corr, nan=0.0)

        # Refit all K base estimators on 100% of (X_arr, y_arr)
        fitted_bases = [build_estimator_from_spec(spec).fit(X_arr, y_arr) for spec in self.base_specs]

        self.base_names_ = names
        self.base_estimators_ = fitted_bases
        self.meta_weights_ = meta_w
        self.meta_intercept_ = float(meta_b)
        self.oof_pred_corr_ = pred_corr.tolist()
        self.oof_resid_corr_ = resid_corr.tolist()
        self.base_oof_rmse_ = base_oof_rmse
        self.meta_oof_rmse_ = meta_oof_rmse
        self.n_oof_rows_ = int(len(y_oof))
        self.is_fitted_ = True
        return self

    def predict_base_matrix(self, X: np.ndarray) -> np.ndarray:
        """Return (n_samples, K) matrix of base-learner predictions."""
        if not self.is_fitted_:
            raise RuntimeError("StackedEnsembleRegressor must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        n = X_arr.shape[0]
        k = len(self.base_estimators_)
        if n == 0:
            return np.empty((0, k), dtype=np.float64)
        Z = np.empty((n, k), dtype=np.float64)
        for j, est in enumerate(self.base_estimators_):
            Z[:, j] = est.predict(X_arr)
        return Z

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict via meta-learner combination of base estimator outputs."""
        Z = self.predict_base_matrix(X)
        if Z.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        return self.meta_intercept_ + Z @ self.meta_weights_

    def predict_with_disagreement(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ensemble predictions and unweighted cross-family base std (Week 5 hook)."""
        Z = self.predict_base_matrix(X)
        if Z.shape[0] == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        preds = self.meta_intercept_ + Z @ self.meta_weights_
        disagreement = np.std(Z, axis=1)
        return preds, disagreement

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted StackedEnsembleRegressor.")
        return {
            "model_type": "stacked_ensemble",
            "params": {
                "base_specs": self.base_specs,
                "meta_mode": self.meta_mode,
                "meta_l2": float(self.meta_l2),
                "n_inner_splits": int(self.n_inner_splits),
                "inner_min_train_frac": float(self.inner_min_train_frac),
            },
            "base_names": list(self.base_names_),
            "base_estimators": [est.to_dict() for est in self.base_estimators_],
            "meta_weights": [float(w) for w in self.meta_weights_.tolist()],
            "meta_intercept": float(self.meta_intercept_),
            "diagnostics": {
                "oof_pred_corr": self.oof_pred_corr_,
                "oof_resid_corr": self.oof_resid_corr_,
                "base_oof_rmse": dict(self.base_oof_rmse_),
                "meta_oof_rmse": float(self.meta_oof_rmse_),
                "n_oof_rows": int(self.n_oof_rows_),
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StackedEnsembleRegressor:
        params = payload["params"]
        obj = cls(
            base_specs=list(params["base_specs"]),
            meta_mode=str(params["meta_mode"]),
            meta_l2=float(params["meta_l2"]),
            n_inner_splits=int(params["n_inner_splits"]),
            inner_min_train_frac=float(params["inner_min_train_frac"]),
        )
        obj.base_names_ = [str(n) for n in payload["base_names"]]
        obj.base_estimators_ = [deserialize_any_estimator(ep) for ep in payload["base_estimators"]]
        obj.meta_weights_ = np.asarray(payload["meta_weights"], dtype=np.float64)
        obj.meta_intercept_ = float(payload["meta_intercept"])
        diag = payload.get("diagnostics", {})
        obj.oof_pred_corr_ = list(diag.get("oof_pred_corr", []))
        obj.oof_resid_corr_ = list(diag.get("oof_resid_corr", []))
        obj.base_oof_rmse_ = {str(k): float(v) for k, v in diag.get("base_oof_rmse", {}).items()}
        obj.meta_oof_rmse_ = float(diag.get("meta_oof_rmse", 0.0))
        obj.n_oof_rows_ = int(diag.get("n_oof_rows", 0))
        obj.is_fitted_ = True
        return obj


def deserialize_advanced_estimator(payload: dict[str, Any]) -> Any:
    """Deserialize Week 4 advanced estimator payloads for TrainedModelBundle."""
    mtype = payload["model_type"]
    if mtype == "mlp":
        return MLPRegressor.from_dict(payload)
    if mtype == "linear_residual_gbdt":
        return LinearResidualGBDTRegressor.from_dict(payload)
    if mtype == "stacked_ensemble":
        return StackedEnsembleRegressor.from_dict(payload)
    raise ValueError(f"Unsupported advanced model_type: {mtype!r}")
