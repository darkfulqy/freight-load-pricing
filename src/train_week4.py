"""Week 4 systematic hyperparameter tuning and advanced model training pipeline.

Strictly operates on the training partition (``n = 1,921``, ``SEED = 42``) using
walk-forward 5-window Expanding-Window CV (primary, ``gap = 0``) ordered by numeric
``load_id``. Never touches the held-out model-selection split (``valid``, ``n = 479``)
or the sealed Week 6 final holdout (``freight_load_pricing_holdout.csv``).

Run via:
    .venv/bin/python -m src.train_week4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.advanced_models import (
    LinearResidualGBDTRegressor,
    MLPRegressor,
    StackedEnsembleRegressor,
)
from src.cv import (
    MISPRICING_THRESHOLD_USD_PER_MILE,
    compute_regression_metrics,
    extract_numeric_load_id,
    make_expanding_window_splits,
)
from src.data import ID_COL, REPO_ROOT, SEED, TARGET, load_train, split_train_validation
from src.feature_engineering import SELECTED_WEEK3_GROUPS, EngineeredFeaturePreprocessor
from src.models import (
    GradientBoostedTreesRegressor,
    GradientDescentRidgeRegressor,
    HuberGradientDescentRegressor,
    TrainedModelBundle,
)
from src.train_week3 import (
    WEEK3_GBDT_PARAMS,
    WEEK3_HUBER_PARAMS,
    WEEK3_RIDGE_PARAMS,
)

DEFAULT_MODELS_DIR = REPO_ROOT / "artifacts" / "models"


def build_gbdt_search_grid() -> list[dict[str, Any]]:
    """18 structured configs targeting feature_idx=4 collapse & bias-variance trade-off."""
    return [
        # Reference Week 3 baseline config (depth=1, full features)
        {"id": "gbdt_01_w3_ref", "n_estimators": 15, "learning_rate": 0.03, "max_depth": 1, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 25.0, "subsample": 1.0, "colsample_bytree": 1.0, "random_state": SEED},
        # Depth-1 with column/row subsampling and more trees to break single-feature collapse
        {"id": "gbdt_02_d1_n30_c035", "n_estimators": 30, "learning_rate": 0.03, "max_depth": 1, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 25.0, "subsample": 0.8, "colsample_bytree": 0.35, "random_state": SEED},
        {"id": "gbdt_03_d1_n30_c055", "n_estimators": 30, "learning_rate": 0.03, "max_depth": 1, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 25.0, "subsample": 0.8, "colsample_bytree": 0.55, "random_state": SEED},
        {"id": "gbdt_04_d1_n50_c035_l50", "n_estimators": 50, "learning_rate": 0.02, "max_depth": 1, "min_samples_split": 90, "min_samples_leaf": 45, "reg_lambda": 50.0, "subsample": 0.8, "colsample_bytree": 0.35, "random_state": SEED},
        {"id": "gbdt_05_d1_n50_c055_l50", "n_estimators": 50, "learning_rate": 0.02, "max_depth": 1, "min_samples_split": 90, "min_samples_leaf": 45, "reg_lambda": 50.0, "subsample": 0.8, "colsample_bytree": 0.55, "random_state": SEED},
        {"id": "gbdt_06_d1_n50_c035_l100", "n_estimators": 50, "learning_rate": 0.03, "max_depth": 1, "min_samples_split": 90, "min_samples_leaf": 45, "reg_lambda": 100.0, "subsample": 0.8, "colsample_bytree": 0.35, "random_state": SEED},
        {"id": "gbdt_07_d1_n30_c035_m25", "n_estimators": 30, "learning_rate": 0.02, "max_depth": 1, "min_samples_split": 50, "min_samples_leaf": 25, "reg_lambda": 50.0, "subsample": 0.8, "colsample_bytree": 0.35, "random_state": SEED},
        {"id": "gbdt_08_d1_n50_c055_l100", "n_estimators": 50, "learning_rate": 0.03, "max_depth": 1, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 100.0, "subsample": 1.0, "colsample_bytree": 0.55, "random_state": SEED},
        {"id": "gbdt_09_d1_n30_full_l50", "n_estimators": 30, "learning_rate": 0.03, "max_depth": 1, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 50.0, "subsample": 1.0, "colsample_bytree": 1.0, "random_state": SEED},
        # Depth-2 interaction trees with aggressive leaf & L2 regularization + column subsampling
        {"id": "gbdt_10_d2_n30_c035_l25", "n_estimators": 30, "learning_rate": 0.02, "max_depth": 2, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 25.0, "subsample": 0.8, "colsample_bytree": 0.35, "random_state": SEED},
        {"id": "gbdt_11_d2_n30_c035_l50", "n_estimators": 30, "learning_rate": 0.02, "max_depth": 2, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 50.0, "subsample": 0.8, "colsample_bytree": 0.35, "random_state": SEED},
        {"id": "gbdt_12_d2_n30_c055_l50", "n_estimators": 30, "learning_rate": 0.02, "max_depth": 2, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 50.0, "subsample": 0.8, "colsample_bytree": 0.55, "random_state": SEED},
        {"id": "gbdt_13_d2_n30_c035_l100", "n_estimators": 30, "learning_rate": 0.03, "max_depth": 2, "min_samples_split": 90, "min_samples_leaf": 45, "reg_lambda": 100.0, "subsample": 0.8, "colsample_bytree": 0.35, "random_state": SEED},
        {"id": "gbdt_14_d2_n50_c035_l100", "n_estimators": 50, "learning_rate": 0.02, "max_depth": 2, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 100.0, "subsample": 0.8, "colsample_bytree": 0.35, "random_state": SEED},
        {"id": "gbdt_15_d2_n50_c055_l100", "n_estimators": 50, "learning_rate": 0.02, "max_depth": 2, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 100.0, "subsample": 0.8, "colsample_bytree": 0.55, "random_state": SEED},
        {"id": "gbdt_16_d2_n30_c055_m25_l100", "n_estimators": 30, "learning_rate": 0.02, "max_depth": 2, "min_samples_split": 50, "min_samples_leaf": 25, "reg_lambda": 100.0, "subsample": 0.8, "colsample_bytree": 0.55, "random_state": SEED},
        {"id": "gbdt_17_d2_n30_full_l50", "n_estimators": 30, "learning_rate": 0.02, "max_depth": 2, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 50.0, "subsample": 1.0, "colsample_bytree": 1.0, "random_state": SEED},
        {"id": "gbdt_18_d2_n50_c035_l50", "n_estimators": 50, "learning_rate": 0.02, "max_depth": 2, "min_samples_split": 90, "min_samples_leaf": 45, "reg_lambda": 50.0, "subsample": 0.8, "colsample_bytree": 0.35, "random_state": SEED},
    ]


def build_mlp_search_grid() -> list[dict[str, Any]]:
    """16 structured pure-NumPy MLP configs spanning width, depth, activation, skip, decay & loss."""
    base = {
        "batch_size": 128,
        "max_epochs": 120,
        "early_stopping_patience": 15,
        "val_fraction": 0.15,
        "cosine_lr": True,
        "max_grad_norm": 5.0,
        "seed": SEED,
    }
    grid = [
        {"id": "mlp_01_h16_silu_wd020", "hidden_dims": (16,), "activation": "silu", "loss": "mse", "learning_rate": 0.005, "weight_decay": 0.20, "dropout": 0.2, "use_skip": False},
        {"id": "mlp_02_h16_silu_wd050", "hidden_dims": (16,), "activation": "silu", "loss": "mse", "learning_rate": 0.005, "weight_decay": 0.50, "dropout": 0.2, "use_skip": False},
        {"id": "mlp_03_h16_silu_skip_wd020", "hidden_dims": (16,), "activation": "silu", "loss": "mse", "learning_rate": 0.003, "weight_decay": 0.20, "dropout": 0.2, "use_skip": True},
        {"id": "mlp_04_h16_silu_skip_wd050", "hidden_dims": (16,), "activation": "silu", "loss": "mse", "learning_rate": 0.003, "weight_decay": 0.50, "dropout": 0.2, "use_skip": True},
        {"id": "mlp_05_h16_tanh_wd020", "hidden_dims": (16,), "activation": "tanh", "loss": "mse", "learning_rate": 0.005, "weight_decay": 0.20, "dropout": 0.2, "use_skip": False},
        {"id": "mlp_06_h16_tanh_skip_wd050", "hidden_dims": (16,), "activation": "tanh", "loss": "mse", "learning_rate": 0.003, "weight_decay": 0.50, "dropout": 0.2, "use_skip": True},
        {"id": "mlp_07_h32_silu_wd005", "hidden_dims": (32,), "activation": "silu", "loss": "mse", "learning_rate": 0.005, "weight_decay": 0.05, "dropout": 0.0, "use_skip": False},
        {"id": "mlp_08_h32_silu_wd020", "hidden_dims": (32,), "activation": "silu", "loss": "mse", "learning_rate": 0.005, "weight_decay": 0.20, "dropout": 0.2, "use_skip": False},
        {"id": "mlp_09_h32_silu_wd050", "hidden_dims": (32,), "activation": "silu", "loss": "mse", "learning_rate": 0.005, "weight_decay": 0.50, "dropout": 0.2, "use_skip": False},
        {"id": "mlp_10_h32_silu_skip_wd050", "hidden_dims": (32,), "activation": "silu", "loss": "mse", "learning_rate": 0.003, "weight_decay": 0.50, "dropout": 0.2, "use_skip": True},
        {"id": "mlp_11_h32_tanh_wd050", "hidden_dims": (32,), "activation": "tanh", "loss": "mse", "learning_rate": 0.005, "weight_decay": 0.50, "dropout": 0.2, "use_skip": False},
        {"id": "mlp_12_h32_16_silu_wd020", "hidden_dims": (32, 16), "activation": "silu", "loss": "mse", "learning_rate": 0.005, "weight_decay": 0.20, "dropout": 0.2, "use_skip": False},
        {"id": "mlp_13_h32_16_silu_wd050", "hidden_dims": (32, 16), "activation": "silu", "loss": "mse", "learning_rate": 0.005, "weight_decay": 0.50, "dropout": 0.2, "use_skip": False},
        {"id": "mlp_14_h32_16_silu_skip_wd050", "hidden_dims": (32, 16), "activation": "silu", "loss": "mse", "learning_rate": 0.003, "weight_decay": 0.50, "dropout": 0.2, "use_skip": True},
        {"id": "mlp_15_h16_silu_huber_wd050", "hidden_dims": (16,), "activation": "silu", "loss": "huber", "learning_rate": 0.005, "weight_decay": 0.50, "dropout": 0.2, "use_skip": False},
        {"id": "mlp_16_h32_16_tanh_skip_huber", "hidden_dims": (32, 16), "activation": "tanh", "loss": "huber", "learning_rate": 0.003, "weight_decay": 0.50, "dropout": 0.2, "use_skip": True},
    ]
    return [{**base, **cfg} for cfg in grid]


def build_hybrid_search_grid() -> list[dict[str, Any]]:
    """8 structured Stage-2 residual GBDT configs fitted on W3 GD Ridge residuals."""
    return [
        {"id": "hyb_01_d1_n15_c05_l40", "n_estimators": 15, "learning_rate": 0.02, "max_depth": 1, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 40.0, "subsample": 0.8, "colsample_bytree": 0.5, "random_state": SEED},
        {"id": "hyb_02_d1_n15_c05_l100", "n_estimators": 15, "learning_rate": 0.02, "max_depth": 1, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 100.0, "subsample": 0.8, "colsample_bytree": 0.5, "random_state": SEED},
        {"id": "hyb_03_d1_n30_c05_l100", "n_estimators": 30, "learning_rate": 0.02, "max_depth": 1, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 100.0, "subsample": 0.8, "colsample_bytree": 0.5, "random_state": SEED},
        {"id": "hyb_04_d1_n15_c08_l100", "n_estimators": 15, "learning_rate": 0.03, "max_depth": 1, "min_samples_split": 60, "min_samples_leaf": 30, "reg_lambda": 100.0, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": SEED},
        {"id": "hyb_05_d2_n15_c05_l40", "n_estimators": 15, "learning_rate": 0.02, "max_depth": 2, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 40.0, "subsample": 0.8, "colsample_bytree": 0.5, "random_state": SEED},
        {"id": "hyb_06_d2_n15_c05_l100", "n_estimators": 15, "learning_rate": 0.02, "max_depth": 2, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 100.0, "subsample": 0.8, "colsample_bytree": 0.5, "random_state": SEED},
        {"id": "hyb_07_d2_n30_c05_l100", "n_estimators": 30, "learning_rate": 0.02, "max_depth": 2, "min_samples_split": 120, "min_samples_leaf": 60, "reg_lambda": 100.0, "subsample": 0.8, "colsample_bytree": 0.5, "random_state": SEED},
        {"id": "hyb_08_d2_n15_c08_m30_l100", "n_estimators": 15, "learning_rate": 0.02, "max_depth": 2, "min_samples_split": 60, "min_samples_leaf": 30, "reg_lambda": 100.0, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": SEED},
    ]


def build_stacker_search_grid() -> list[dict[str, Any]]:
    """6 tuned meta-learner configs plus 1 equal-weight blend reference."""
    return [
        {"id": "stack_01_simplex_l2_0", "meta_mode": "convex_simplex", "meta_l2": 0.0},
        {"id": "stack_02_simplex_l2_1", "meta_mode": "convex_simplex", "meta_l2": 1.0},
        {"id": "stack_03_simplex_l2_10", "meta_mode": "convex_simplex", "meta_l2": 10.0},
        {"id": "stack_04_ridge_l2_10", "meta_mode": "ridge", "meta_l2": 10.0},
        {"id": "stack_05_ridge_l2_50", "meta_mode": "ridge", "meta_l2": 50.0},
        {"id": "stack_06_ridge_l2_200", "meta_mode": "ridge", "meta_l2": 200.0},
        {"id": "stack_07_equal_blend_ref", "meta_mode": "equal", "meta_l2": 0.0},
    ]


def _sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` ordered by ascending numeric ``load_id``."""
    order = np.argsort(extract_numeric_load_id(df[ID_COL]), kind="mergesort")
    return df.iloc[order].reset_index(drop=True)


def _precompute_fold_matrices(
    train_df: pd.DataFrame,
    splits: list[Any],
) -> list[dict[str, Any]]:
    """Fit ``EngineeredFeaturePreprocessor`` strictly inside each training fold once."""
    folds: list[dict[str, Any]] = []
    for sp in splits:
        tr = train_df.iloc[sp.train_idx]
        va = train_df.iloc[sp.valid_idx]
        prep = EngineeredFeaturePreprocessor(feature_groups=SELECTED_WEEK3_GROUPS)
        y_tr = tr[TARGET].to_numpy(dtype=np.float64)
        y_va = va[TARGET].to_numpy(dtype=np.float64)
        X_tr = prep.fit_transform(tr, y_tr)
        X_va = prep.transform(va)
        folds.append(
            {
                "fold": int(sp.fold),
                "X_tr": X_tr,
                "y_tr": y_tr,
                "X_va": X_va,
                "y_va": y_va,
                "feature_names": list(prep.feature_names_),
            }
        )
    return folds


def _summarize_fold_metrics(
    fold_metrics: list[dict[str, float]],
    y_oof: np.ndarray,
    pred_oof: np.ndarray,
) -> dict[str, Any]:
    pooled = compute_regression_metrics(y_oof, pred_oof, threshold=MISPRICING_THRESHOLD_USD_PER_MILE)
    keys = ("rmse", "mae", "r2", "p90_abs_err", "bias")
    fold_summary = {
        f"{k}_mean": float(np.mean([m[k] for m in fold_metrics]))
        for k in keys
    }
    fold_summary.update(
        {
            f"{k}_std": float(np.std([m[k] for m in fold_metrics], ddof=1)) if len(fold_metrics) > 1 else 0.0
            for k in keys
        }
    )
    return {"fold_summary": fold_summary, "pooled_oof": pooled}


def _evaluate_estimator_grid_on_folds(
    folds: list[dict[str, Any]],
    build_fn: Any,
    extra_fn: Any | None = None,
) -> dict[str, Any]:
    """Run one candidate config across precomputed leak-free CV folds."""
    t0 = time.perf_counter()
    fold_metrics: list[dict[str, float]] = []
    oof_y: list[np.ndarray] = []
    oof_pred: list[np.ndarray] = []
    extras: list[dict[str, Any]] = []

    for fd in folds:
        est = build_fn()
        est.fit(fd["X_tr"], fd["y_tr"])
        preds = est.predict(fd["X_va"])
        fold_metrics.append(compute_regression_metrics(fd["y_va"], preds))
        oof_y.append(fd["y_va"])
        oof_pred.append(preds)
        if extra_fn is not None:
            extras.append(extra_fn(est, fd))

    elapsed = time.perf_counter() - t0
    summary = _summarize_fold_metrics(fold_metrics, np.concatenate(oof_y), np.concatenate(oof_pred))
    summary["runtime_sec"] = float(elapsed)
    if extras:
        summary["fold_extras"] = extras
    return summary


def run_week4_tuning_pipeline(
    *,
    output_dir: str | Path = DEFAULT_MODELS_DIR,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Execute full Week 4 train-only hyperparameter search and export 4 frozen bundles."""
    t_pipeline_start = time.perf_counter()
    full_df = load_train()
    train_df, _ = split_train_validation(full_df, valid_frac=0.2, seed=SEED)
    train_chrono = _sort_chronologically(train_df)

    # Primary CV: 5-window Expanding-Window CV (gap=0) strictly on train (n=1,921)
    exp_splits = make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=0)
    folds = _precompute_fold_matrices(train_df, exp_splits)
    feature_names = folds[0]["feature_names"]

    # Reference Week 3 champion & GBDT baseline on the exact same folds
    w3_ridge_cv = _evaluate_estimator_grid_on_folds(
        folds, lambda: GradientDescentRidgeRegressor(**WEEK3_RIDGE_PARAMS)
    )
    w3_gbdt_cv = _evaluate_estimator_grid_on_folds(
        folds,
        lambda: GradientBoostedTreesRegressor(**WEEK3_GBDT_PARAMS),
        extra_fn=lambda est, fd: est.split_diagnostics(feature_names=fd["feature_names"]),
    )

    # 1. Grid Search: W4 Tuned Stochastic GBDT (18 configs)
    t_gbdt_start = time.perf_counter()
    gbdt_results: list[dict[str, Any]] = []
    for cfg in build_gbdt_search_grid():
        params = {k: v for k, v in cfg.items() if k != "id"}
        res = _evaluate_estimator_grid_on_folds(
            folds,
            lambda p=params: GradientBoostedTreesRegressor(**p),
            extra_fn=lambda est, fd: est.split_diagnostics(feature_names=fd["feature_names"]),
        )
        mean_distinct = float(np.mean([e["distinct_split_features"] for e in res["fold_extras"]]))
        mean_top1 = float(np.mean([e["top1_split_share"] for e in res["fold_extras"]]))
        gbdt_results.append(
            {
                "id": cfg["id"],
                "params": params,
                "exp_cv_rmse": res["fold_summary"]["rmse_mean"],
                "exp_cv_rmse_std": res["fold_summary"]["rmse_std"],
                "exp_cv_mae": res["fold_summary"]["mae_mean"],
                "exp_cv_r2": res["fold_summary"]["r2_mean"],
                "pooled_oof_p90": res["pooled_oof"]["p90_abs_err"],
                "pooled_oof_bias": res["pooled_oof"]["bias"],
                "mean_distinct_split_features": mean_distinct,
                "mean_top1_split_share": mean_top1,
                "runtime_sec": res["runtime_sec"],
            }
        )
    gbdt_results.sort(key=lambda r: r["exp_cv_rmse"])
    # Pick best config that genuinely breaks single-feature collapse (distinct >= 5, top1 < 0.60)
    decollapsed_gbdt = [
        r for r in gbdt_results
        if r["id"] != "gbdt_01_w3_ref"
        and r["mean_distinct_split_features"] >= 5.0
        and r["mean_top1_split_share"] < 0.60
    ]
    best_gbdt_row = decollapsed_gbdt[0] if decollapsed_gbdt else gbdt_results[0]
    best_gbdt_params = dict(best_gbdt_row["params"])
    gbdt_grid_elapsed = time.perf_counter() - t_gbdt_start

    # 2. Grid Search: W4 Regularized Tabular MLP (16 configs)
    t_mlp_start = time.perf_counter()
    mlp_results: list[dict[str, Any]] = []
    for cfg in build_mlp_search_grid():
        params = {k: v for k, v in cfg.items() if k != "id"}
        res = _evaluate_estimator_grid_on_folds(
            folds,
            lambda p=params: MLPRegressor(**p),
            extra_fn=lambda est, _fd: {"best_epoch": est.best_epoch_, "n_params": est.n_params_},
        )
        mean_epoch = float(np.mean([e["best_epoch"] for e in res["fold_extras"]]))
        n_params = int(res["fold_extras"][0]["n_params"])
        mlp_results.append(
            {
                "id": cfg["id"],
                "params": {
                    **params,
                    "hidden_dims": list(params["hidden_dims"]),
                },
                "exp_cv_rmse": res["fold_summary"]["rmse_mean"],
                "exp_cv_rmse_std": res["fold_summary"]["rmse_std"],
                "exp_cv_mae": res["fold_summary"]["mae_mean"],
                "exp_cv_r2": res["fold_summary"]["r2_mean"],
                "pooled_oof_p90": res["pooled_oof"]["p90_abs_err"],
                "pooled_oof_bias": res["pooled_oof"]["bias"],
                "mean_best_epoch": mean_epoch,
                "n_params": n_params,
                "runtime_sec": res["runtime_sec"],
            }
        )
    mlp_results.sort(key=lambda r: r["exp_cv_rmse"])
    best_mlp_row = mlp_results[0]
    best_mlp_params = dict(best_mlp_row["params"])
    best_mlp_params["hidden_dims"] = tuple(int(h) for h in best_mlp_params["hidden_dims"])
    mlp_grid_elapsed = time.perf_counter() - t_mlp_start

    # 3. Grid Search: W4 Linear-Residual GBDT Hybrid (8 configs)
    t_hyb_start = time.perf_counter()
    hybrid_results: list[dict[str, Any]] = []
    for cfg in build_hybrid_search_grid():
        g_params = {k: v for k, v in cfg.items() if k != "id"}
        res = _evaluate_estimator_grid_on_folds(
            folds,
            lambda gp=g_params: LinearResidualGBDTRegressor(
                ridge_params=dict(WEEK3_RIDGE_PARAMS),
                gbdt_params=gp,
                residual_scale=1.0,
            ),
            extra_fn=lambda est, fd: est.split_diagnostics(feature_names=fd["feature_names"]),
        )
        mean_distinct = float(np.mean([e["distinct_split_features"] for e in res["fold_extras"]]))
        mean_top1 = float(np.mean([e["top1_split_share"] for e in res["fold_extras"]]))
        hybrid_results.append(
            {
                "id": cfg["id"],
                "params": {"ridge_params": dict(WEEK3_RIDGE_PARAMS), "gbdt_params": g_params, "residual_scale": 1.0},
                "exp_cv_rmse": res["fold_summary"]["rmse_mean"],
                "exp_cv_rmse_std": res["fold_summary"]["rmse_std"],
                "exp_cv_mae": res["fold_summary"]["mae_mean"],
                "exp_cv_r2": res["fold_summary"]["r2_mean"],
                "pooled_oof_p90": res["pooled_oof"]["p90_abs_err"],
                "pooled_oof_bias": res["pooled_oof"]["bias"],
                "mean_distinct_split_features": mean_distinct,
                "mean_top1_split_share": mean_top1,
                "runtime_sec": res["runtime_sec"],
            }
        )
    hybrid_results.sort(key=lambda r: r["exp_cv_rmse"])
    best_hybrid_row = hybrid_results[0]
    best_hybrid_params = dict(best_hybrid_row["params"])
    hybrid_grid_elapsed = time.perf_counter() - t_hyb_start

    # 4. Grid Search: W4 Zero-Leakage Nested OOF Stacked Ensemble (6 tuned + 1 equal ref)
    t_stack_start = time.perf_counter()
    stack_base_specs = [
        {"name": "w3_gd_ridge", "model_type": "gd_ridge", "params": dict(WEEK3_RIDGE_PARAMS)},
        {"name": "w3_huber_gd", "model_type": "huber_gd", "params": dict(WEEK3_HUBER_PARAMS)},
        {"name": "w4_gbdt_tuned", "model_type": "gbdt", "params": dict(best_gbdt_params)},
        {
            "name": "w4_mlp_tuned",
            "model_type": "mlp",
            "params": {**best_mlp_params, "hidden_dims": list(best_mlp_params["hidden_dims"])},
        },
    ]

    # Precompute strictly inner-CV OOF matrices & refit base predictions once per outer fold!
    # This is mathematically 100% identical to running StackedEnsembleRegressor inside each outer fold,
    # while avoiding redundant 7x refitting of the exact same base models across meta_mode/meta_l2 grid.
    from src.advanced_models import (
        _make_inner_expanding_indices,
        _solve_ridge_meta,
        _solve_simplex_weights,
        build_estimator_from_spec,
    )

    outer_stack_cache: list[dict[str, Any]] = []
    for fd in folds:
        X_tr, y_tr = fd["X_tr"], fd["y_tr"]
        X_va, y_va = fd["X_va"], fd["y_va"]
        k = len(stack_base_specs)
        inner_splits = _make_inner_expanding_indices(len(y_tr), n_splits=3, min_train_frac=0.40)

        oof_Z_chunks: list[np.ndarray] = []
        oof_y_chunks: list[np.ndarray] = []
        for in_tr, in_va in inner_splits:
            Z_in = np.empty((len(in_va), k), dtype=np.float64)
            for j, spec in enumerate(stack_base_specs):
                est = build_estimator_from_spec(spec).fit(X_tr[in_tr], y_tr[in_tr])
                Z_in[:, j] = est.predict(X_tr[in_va])
            oof_Z_chunks.append(Z_in)
            oof_y_chunks.append(y_tr[in_va])

        Z_va = np.empty((len(y_va), k), dtype=np.float64)
        for j, spec in enumerate(stack_base_specs):
            est = build_estimator_from_spec(spec).fit(X_tr, y_tr)
            Z_va[:, j] = est.predict(X_va)

        outer_stack_cache.append(
            {
                "Z_inner_oof": np.vstack(oof_Z_chunks),
                "y_inner_oof": np.concatenate(oof_y_chunks),
                "Z_va": Z_va,
                "y_va": y_va,
            }
        )

    stack_results: list[dict[str, Any]] = []
    for cfg in build_stacker_search_grid():
        t_cfg = time.perf_counter()
        fold_metrics: list[dict[str, float]] = []
        oof_y_list: list[np.ndarray] = []
        oof_p_list: list[np.ndarray] = []
        fold_weights: list[list[float]] = []

        for fc in outer_stack_cache:
            Z_in, y_in = fc["Z_inner_oof"], fc["y_inner_oof"]
            if cfg["meta_mode"] == "convex_simplex":
                mw = _solve_simplex_weights(Z_in, y_in, l2_to_equal=float(cfg["meta_l2"]))
                mb = 0.0
            elif cfg["meta_mode"] == "ridge":
                mw, mb = _solve_ridge_meta(Z_in, y_in, l2_reg=float(cfg["meta_l2"]))
            else:
                mw = np.full(len(stack_base_specs), 1.0 / float(len(stack_base_specs)), dtype=np.float64)
                mb = 0.0
            preds = mb + fc["Z_va"] @ mw
            fold_metrics.append(compute_regression_metrics(fc["y_va"], preds))
            oof_y_list.append(fc["y_va"])
            oof_p_list.append(preds)
            fold_weights.append([float(v) for v in mw.tolist()])

        summ = _summarize_fold_metrics(fold_metrics, np.concatenate(oof_y_list), np.concatenate(oof_p_list))
        stack_results.append(
            {
                "id": cfg["id"],
                "params": {"meta_mode": cfg["meta_mode"], "meta_l2": float(cfg["meta_l2"])},
                "exp_cv_rmse": summ["fold_summary"]["rmse_mean"],
                "exp_cv_rmse_std": summ["fold_summary"]["rmse_std"],
                "exp_cv_mae": summ["fold_summary"]["mae_mean"],
                "exp_cv_r2": summ["fold_summary"]["r2_mean"],
                "pooled_oof_p90": summ["pooled_oof"]["p90_abs_err"],
                "pooled_oof_bias": summ["pooled_oof"]["bias"],
                "mean_meta_weights": {
                    stack_base_specs[j]["name"]: float(np.mean([fw[j] for fw in fold_weights]))
                    for j in range(len(stack_base_specs))
                },
                "runtime_sec": float(time.perf_counter() - t_cfg),
            }
        )
    stack_results.sort(key=lambda r: r["exp_cv_rmse"])
    tuned_stack_rows = [r for r in stack_results if r["params"]["meta_mode"] != "equal"]
    best_stack_row = tuned_stack_rows[0]
    stack_grid_elapsed = time.perf_counter() - t_stack_start

    # 5. Refit all 4 tuned Week 4 winning models on full chronological train (n=1,921)
    y_train_chrono = train_chrono[TARGET].to_numpy(dtype=np.float64)

    def _fit_bundle(name: str, estimator: Any, extra_meta: dict[str, Any]) -> TrainedModelBundle:
        prep = EngineeredFeaturePreprocessor(feature_groups=SELECTED_WEEK3_GROUPS)
        X_train = prep.fit_transform(train_chrono, y_train_chrono)
        estimator.fit(X_train, y_train_chrono)
        return TrainedModelBundle(
            name=name,
            preprocessor=prep,
            estimator=estimator,
            metadata={
                "week": 4,
                "n_train": int(len(train_chrono)),
                "seed": SEED,
                "feature_groups": list(SELECTED_WEEK3_GROUPS),
                "n_encoded_features": int(X_train.shape[1]),
                "holdout_sealed": True,
                **extra_meta,
            },
        )

    gbdt_bundle = _fit_bundle(
        "w4_gbdt_tuned_v1",
        GradientBoostedTreesRegressor(**best_gbdt_params),
        {
            "selected_grid_id": best_gbdt_row["id"],
            "exp_cv_rmse": best_gbdt_row["exp_cv_rmse"],
        },
    )
    mlp_bundle = _fit_bundle(
        "w4_mlp_tuned_v1",
        MLPRegressor(**best_mlp_params),
        {
            "selected_grid_id": best_mlp_row["id"],
            "exp_cv_rmse": best_mlp_row["exp_cv_rmse"],
        },
    )
    hybrid_bundle = _fit_bundle(
        "w4_ridge_gbdt_hybrid_v1",
        LinearResidualGBDTRegressor(**best_hybrid_params),
        {
            "selected_grid_id": best_hybrid_row["id"],
            "exp_cv_rmse": best_hybrid_row["exp_cv_rmse"],
        },
    )
    stack_bundle = _fit_bundle(
        "w4_stacked_ensemble_v1",
        StackedEnsembleRegressor(
            base_specs=stack_base_specs,
            meta_mode=str(best_stack_row["params"]["meta_mode"]),
            meta_l2=float(best_stack_row["params"]["meta_l2"]),
            n_inner_splits=3,
            inner_min_train_frac=0.40,
        ),
        {
            "selected_grid_id": best_stack_row["id"],
            "exp_cv_rmse": best_stack_row["exp_cv_rmse"],
        },
    )

    # Full-train GBDT split collapse audit (Week 3 vs Week 4 Tuned vs Hybrid Stage-2)
    w3_gbdt_full = _fit_bundle("w3_gbdt_ref_audit", GradientBoostedTreesRegressor(**WEEK3_GBDT_PARAMS), {})
    collapse_audit = {
        "w3_gbdt_regularized": w3_gbdt_full.estimator.split_diagnostics(feature_names=feature_names),
        "w4_gbdt_tuned": gbdt_bundle.estimator.split_diagnostics(feature_names=feature_names),
        "w4_ridge_gbdt_hybrid_stage2": hybrid_bundle.estimator.split_diagnostics(feature_names=feature_names),
    }

    stack_est: StackedEnsembleRegressor = stack_bundle.estimator
    mlp_est: MLPRegressor = mlp_bundle.estimator

    out_dir = Path(output_dir)
    artifact_paths: dict[str, str] = {}
    if save_artifacts:
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname, bundle in [
            ("w4_gbdt_tuned_v1.json", gbdt_bundle),
            ("w4_mlp_tuned_v1.json", mlp_bundle),
            ("w4_ridge_gbdt_hybrid_v1.json", hybrid_bundle),
            ("w4_stacked_ensemble_v1.json", stack_bundle),
        ]:
            saved = bundle.save(out_dir / fname)
            artifact_paths[bundle.name] = str(saved.relative_to(REPO_ROOT))

    total_elapsed = time.perf_counter() - t_pipeline_start
    summary: dict[str, Any] = {
        "pipeline": "week4_hyperparameter_tuning",
        "train_only_strict": True,
        "valid_touched": False,
        "holdout_sealed": True,
        "n_train": int(len(train_df)),
        "n_encoded_features": int(len(feature_names)),
        "primary_cv": "expanding_window_5splits_gap0_numeric_load_id",
        "references": {
            "w3_gd_ridge_enriched": {
                "exp_cv_rmse": w3_ridge_cv["fold_summary"]["rmse_mean"],
                "exp_cv_rmse_std": w3_ridge_cv["fold_summary"]["rmse_std"],
                "exp_cv_mae": w3_ridge_cv["fold_summary"]["mae_mean"],
                "exp_cv_r2": w3_ridge_cv["fold_summary"]["r2_mean"],
                "pooled_oof_p90": w3_ridge_cv["pooled_oof"]["p90_abs_err"],
                "pooled_oof_bias": w3_ridge_cv["pooled_oof"]["bias"],
            },
            "w3_gbdt_regularized": {
                "exp_cv_rmse": w3_gbdt_cv["fold_summary"]["rmse_mean"],
                "exp_cv_rmse_std": w3_gbdt_cv["fold_summary"]["rmse_std"],
                "exp_cv_mae": w3_gbdt_cv["fold_summary"]["mae_mean"],
                "exp_cv_r2": w3_gbdt_cv["fold_summary"]["r2_mean"],
                "pooled_oof_p90": w3_gbdt_cv["pooled_oof"]["p90_abs_err"],
                "pooled_oof_bias": w3_gbdt_cv["pooled_oof"]["bias"],
            },
        },
        "grids": {
            "gbdt_tuned": {
                "n_configs": len(gbdt_results),
                "grid_runtime_sec": float(gbdt_grid_elapsed),
                "selected": best_gbdt_row,
                "leaderboard": gbdt_results,
            },
            "mlp_tuned": {
                "n_configs": len(mlp_results),
                "grid_runtime_sec": float(mlp_grid_elapsed),
                "selected": best_mlp_row,
                "leaderboard": mlp_results,
            },
            "ridge_gbdt_hybrid": {
                "n_configs": len(hybrid_results),
                "grid_runtime_sec": float(hybrid_grid_elapsed),
                "selected": best_hybrid_row,
                "leaderboard": hybrid_results,
            },
            "stacked_ensemble": {
                "n_configs": len(stack_results),
                "grid_runtime_sec": float(stack_grid_elapsed),
                "selected": best_stack_row,
                "leaderboard": stack_results,
            },
        },
        "diagnostics": {
            "gbdt_collapse_audit": collapse_audit,
            "mlp_full_train_curve": {
                "best_epoch": int(mlp_est.best_epoch_),
                "n_params": int(mlp_est.n_params_),
                "train_loss_history": [float(v) for v in mlp_est.train_loss_history_],
                "val_loss_history": [float(v) for v in mlp_est.val_loss_history_],
            },
            "stacked_ensemble_full_train": {
                "base_names": list(stack_est.base_names_),
                "meta_mode": stack_est.meta_mode,
                "meta_l2": float(stack_est.meta_l2),
                "meta_weights": {
                    stack_est.base_names_[i]: float(stack_est.meta_weights_[i])
                    for i in range(len(stack_est.base_names_))
                },
                "meta_intercept": float(stack_est.meta_intercept_),
                "base_inner_oof_rmse": dict(stack_est.base_oof_rmse_),
                "meta_inner_oof_rmse": float(stack_est.meta_oof_rmse_),
                "oof_pred_corr": stack_est.oof_pred_corr_,
                "oof_resid_corr": stack_est.oof_resid_corr_,
            },
        },
        "runtime_total_sec": float(total_elapsed),
        "artifacts": artifact_paths,
    }

    if save_artifacts:
        summary_path = out_dir / "week4_tuning_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["artifacts"]["week4_tuning_summary"] = str(summary_path.relative_to(REPO_ROOT))

    return summary


def format_week4_tuning_text(summary: dict[str, Any]) -> str:
    """Render concise console table of Week 4 tuning results (strictly train-CV)."""
    lines = [
        "=== WEEK 4 SYSTEMATIC HYPERPARAMETER TUNING (TRAIN-ONLY EXPANDING CV) ===",
        f"Total runtime: {summary['runtime_total_sec']:.2f}s | valid_touched={summary['valid_touched']} | holdout_sealed={summary['holdout_sealed']}",
        "",
        f"{'Model / Family':28s} {'Selected ID':28s} {'Exp-CV RMSE':>12s} {'Exp-CV MAE':>11s} {'OOF P90':>9s} {'Grid Sec':>9s}",
        "-" * 102,
    ]
    refs = summary["references"]
    lines.append(
        f"{'W3 GD Ridge (Champion)':28s} {'w3_l2_3.0':28s} {refs['w3_gd_ridge_enriched']['exp_cv_rmse']:12.4f} "
        f"{refs['w3_gd_ridge_enriched']['exp_cv_mae']:11.4f} {refs['w3_gd_ridge_enriched']['pooled_oof_p90']:9.4f} {'--':>9s}"
    )
    lines.append(
        f"{'W3 Reg. GBDT (Baseline)':28s} {'w3_d1_n15':28s} {refs['w3_gbdt_regularized']['exp_cv_rmse']:12.4f} "
        f"{refs['w3_gbdt_regularized']['exp_cv_mae']:11.4f} {refs['w3_gbdt_regularized']['pooled_oof_p90']:9.4f} {'--':>9s}"
    )
    for label, key in [
        ("W4 Tuned Stochastic GBDT", "gbdt_tuned"),
        ("W4 Regularized MLP", "mlp_tuned"),
        ("W4 Ridge+GBDT Hybrid", "ridge_gbdt_hybrid"),
        ("W4 OOF Stacked Ensemble", "stacked_ensemble"),
    ]:
        g = summary["grids"][key]
        sel = g["selected"]
        lines.append(
            f"{label:28s} {sel['id']:28s} {sel['exp_cv_rmse']:12.4f} "
            f"{sel['exp_cv_mae']:11.4f} {sel['pooled_oof_p90']:9.4f} {g['grid_runtime_sec']:8.2f}s"
        )
    lines.append("")
    ca = summary["diagnostics"]["gbdt_collapse_audit"]
    lines.append("GBDT Feature Collapse Audit (Full Train Refit):")
    for k, d in ca.items():
        lines.append(
            f"  {k:30s}: splits={d['total_splits']:3d} distinct={d['distinct_split_features']:2d} "
            f"top1={d['top1_feature_name']} ({d['top1_split_share']*100:.1f}%) eff_feats={d['effective_split_features']:.2f}"
        )
    st = summary["diagnostics"]["stacked_ensemble_full_train"]
    lines.append(f"Stacked Ensemble Meta ({st['meta_mode']}, l2={st['meta_l2']}): weights={st['meta_weights']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Week 4 train-only hyperparameter tuning & export models.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    summary = run_week4_tuning_pipeline(output_dir=args.output_dir, save_artifacts=not args.no_save)
    print(format_week4_tuning_text(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
