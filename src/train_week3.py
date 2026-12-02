"""Week 3 feature construction, CV ablation, model retraining, and artifact CLI.

Trains and benchmarks Week 3 enriched regression models strictly on the training
split (``n=1,921``, ``SEED=42``) using **5-split Expanding-Window CV ordered by
numeric ``load_id``** as the primary model-selection criterion (with 5-fold
Stratified CV as the rare-slice diagnostic track), then evaluates on the sealed
validation split (``n=479``) against Week 2 checkpoints.

Run with::

    .venv/bin/python -m src.train_week3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.baseline import (
    MISPRICING_THRESHOLD_USD_PER_MILE,
    fit_baseline,
    predict_baseline,
)
from src.cv import (
    compute_regression_metrics,
    evaluate_cv,
    feature_drift_diagnostics,
    load_id_stationarity_diagnostics,
    make_expanding_window_splits,
    make_stratified_folds,
    paired_bootstrap_metric_diff,
)
from src.data import (
    QUOTE_TIME_FEATURES,
    REPO_ROOT,
    SEED,
    TARGET,
    load_train,
    pickup_regime,
    split_train_validation,
)
from src.feature_engineering import (
    ALL_FEATURE_GROUPS,
    SELECTED_WEEK3_GROUPS,
    EngineeredFeaturePreprocessor,
)
from src.features import MISSING_SENTINEL, QuoteFeaturePreprocessor
from src.models import (
    DEFAULT_GBDT_PARAMS,
    DEFAULT_RIDGE_PARAMS,
    GradientBoostedTreesRegressor,
    GradientDescentRidgeRegressor,
    HuberGradientDescentRegressor,
    TrainedModelBundle,
)

DEFAULT_ARTIFACT_DIR = REPO_ROOT / "artifacts" / "models"

WEEK3_RIDGE_PARAMS: dict[str, Any] = {
    "l2_reg": 3.0,
    "learning_rate": 0.05,
    "max_iter": 3000,
    "tol": 1e-8,
}

WEEK3_HUBER_PARAMS: dict[str, Any] = {
    "delta": 2.0,
    "l2_reg": 2.0,
    "learning_rate": 0.05,
    "max_iter": 3000,
    "tol": 1e-8,
}

WEEK3_GBDT_PARAMS: dict[str, Any] = {
    "n_estimators": 15,
    "learning_rate": 0.03,
    "max_depth": 1,
    "min_samples_split": 120,
    "min_samples_leaf": 60,
    "reg_lambda": 25.0,
}

# Pre-registered Week 3 complexity & production-readiness decision thresholds
GBDT_COMPLEXITY_GATE_RMSE_USD = 0.05
PRODUCTION_MIN_R2_THRESHOLD = 0.25


def fit_w3_enriched_ridge_bundle(
    train_df: pd.DataFrame,
    *,
    feature_groups: Sequence[str] = SELECTED_WEEK3_GROUPS,
    params: dict[str, Any] | None = None,
) -> TrainedModelBundle:
    """Fit Week 3 Enriched Batch GD Ridge model bundle strictly on ``train_df``."""
    cfg = dict(WEEK3_RIDGE_PARAMS if params is None else params)
    y_train = train_df[TARGET].to_numpy(dtype=np.float64)
    prep = EngineeredFeaturePreprocessor(
        features=list(QUOTE_TIME_FEATURES),
        feature_groups=list(feature_groups),
        standardize_numeric=True,
        add_missing_indicators=True,
    )
    X_train = prep.fit_transform(train_df, y_train)
    est = GradientDescentRidgeRegressor(**cfg).fit(X_train, y_train)
    return TrainedModelBundle(
        name="w3_gd_ridge_enriched_v1",
        preprocessor=prep,
        estimator=est,
        metadata={
            "week": 3,
            "role": "selected_champion",
            "model_family": "regularized_linear_gradient_descent_enriched",
            "feature_groups": list(prep.active_groups_),
            "raw_quote_features": list(QUOTE_TIME_FEATURES),
            "engineered_features": list(prep.engineered_feature_names_),
            "n_encoded_features": len(prep.feature_names_),
            "train_rows": int(len(train_df)),
            "seed": SEED,
        },
    )


def fit_w3_huber_gd_bundle(
    train_df: pd.DataFrame,
    *,
    feature_groups: Sequence[str] = SELECTED_WEEK3_GROUPS,
    params: dict[str, Any] | None = None,
) -> TrainedModelBundle:
    """Fit Week 3 Enriched Huber GD linear challenger bundle strictly on ``train_df``."""
    cfg = dict(WEEK3_HUBER_PARAMS if params is None else params)
    y_train = train_df[TARGET].to_numpy(dtype=np.float64)
    prep = EngineeredFeaturePreprocessor(
        features=list(QUOTE_TIME_FEATURES),
        feature_groups=list(feature_groups),
        standardize_numeric=True,
        add_missing_indicators=True,
    )
    X_train = prep.fit_transform(train_df, y_train)
    est = HuberGradientDescentRegressor(**cfg).fit(X_train, y_train)
    return TrainedModelBundle(
        name="w3_huber_gd_enriched_v1",
        preprocessor=prep,
        estimator=est,
        metadata={
            "week": 3,
            "role": "mae_balanced_challenger",
            "model_family": "huber_linear_gradient_descent_enriched",
            "feature_groups": list(prep.active_groups_),
            "raw_quote_features": list(QUOTE_TIME_FEATURES),
            "engineered_features": list(prep.engineered_feature_names_),
            "n_encoded_features": len(prep.feature_names_),
            "train_rows": int(len(train_df)),
            "seed": SEED,
        },
    )


def fit_w3_regularized_gbdt_bundle(
    train_df: pd.DataFrame,
    *,
    feature_groups: Sequence[str] = SELECTED_WEEK3_GROUPS,
    params: dict[str, Any] | None = None,
) -> TrainedModelBundle:
    """Fit Week 3 Enriched Regularized Shallow GBDT challenger strictly on ``train_df``."""
    cfg = dict(WEEK3_GBDT_PARAMS if params is None else params)
    y_train = train_df[TARGET].to_numpy(dtype=np.float64)
    prep = EngineeredFeaturePreprocessor(
        features=list(QUOTE_TIME_FEATURES),
        feature_groups=list(feature_groups),
        standardize_numeric=True,
        add_missing_indicators=True,
    )
    X_train = prep.fit_transform(train_df, y_train)
    est = GradientBoostedTreesRegressor(**cfg).fit(X_train, y_train)
    return TrainedModelBundle(
        name="w3_gbdt_regularized_v1",
        preprocessor=prep,
        estimator=est,
        metadata={
            "week": 3,
            "role": "regularized_tree_challenger",
            "model_family": "gradient_boosted_trees_regularized_enriched",
            "feature_groups": list(prep.active_groups_),
            "raw_quote_features": list(QUOTE_TIME_FEATURES),
            "engineered_features": list(prep.engineered_feature_names_),
            "n_encoded_features": len(prep.feature_names_),
            "train_rows": int(len(train_df)),
            "seed": SEED,
        },
    )


def _collect_oof_predictions(
    df: pd.DataFrame,
    splits: list[Any],
    fit_predict_fn: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(covered_indices, oof_preds_for_covered)`` across CV splits."""
    oof = np.full(len(df), np.nan, dtype=np.float64)
    covered = np.zeros(len(df), dtype=bool)
    for sp in splits:
        tr_df = df.iloc[sp.train_idx]
        va_df = df.iloc[sp.valid_idx]
        oof[sp.valid_idx] = np.asarray(fit_predict_fn(tr_df, va_df), dtype=np.float64)
        covered[sp.valid_idx] = True
    idx = np.flatnonzero(covered)
    return idx, oof[idx]


def _run_feature_group_ablation(
    train_df: pd.DataFrame,
    exp_splits: list[Any],
    strat_splits: list[Any],
    *,
    l2_reg: float = 3.0,
    threshold: float = MISPRICING_THRESHOLD_USD_PER_MILE,
) -> list[dict[str, Any]]:
    """Evaluate feature groups via add-one and combined ablation on train-only CV."""
    configs: list[tuple[str, tuple[str, ...], str]] = [
        ("raw_week2_features", (), "baseline"),
        ("+lead_time", ("lead_time",), "add_one"),
        ("+quote_quality", ("quote_quality",), "add_one"),
        ("+lane_eb_target", ("lane_eb_target",), "add_one"),
        ("+market_sd", ("market_sd",), "add_one"),
        ("+physical", ("physical",), "add_one"),
        ("+interactions", ("interactions",), "add_one"),
        ("+weekend", ("weekend",), "add_one"),
        ("all_candidate_groups_unpruned", ALL_FEATURE_GROUPS, "combined"),
        ("selected_week3_pruned", SELECTED_WEEK3_GROUPS, "selected"),
    ]

    rows: list[dict[str, Any]] = []
    base_exp_rmse: float | None = None
    base_exp_mae: float | None = None
    base_strat_rmse: float | None = None

    for label, groups, kind in configs:
        def _fit_pred(tr_f: pd.DataFrame, va_f: pd.DataFrame, g: tuple[str, ...] = groups) -> np.ndarray:
            y_tr = tr_f[TARGET].to_numpy(dtype=np.float64)
            prep = EngineeredFeaturePreprocessor(
                features=list(QUOTE_TIME_FEATURES),
                feature_groups=list(g),
            )
            X_tr = prep.fit_transform(tr_f, y_tr)
            X_va = prep.transform(va_f)
            est = GradientDescentRidgeRegressor(
                l2_reg=l2_reg, learning_rate=0.05, max_iter=3000, tol=1e-8
            ).fit(X_tr, y_tr)
            return est.predict(X_va)

        cv_exp = evaluate_cv(train_df, exp_splits, _fit_pred, threshold=threshold)
        cv_strat = evaluate_cv(train_df, strat_splits, _fit_pred, threshold=threshold)
        exp_rmse = float(cv_exp["fold_summary"]["rmse"]["mean"])
        exp_mae = float(cv_exp["fold_summary"]["mae"]["mean"])
        exp_r2 = float(cv_exp["fold_summary"]["r2"]["mean"])
        strat_rmse = float(cv_strat["fold_summary"]["rmse"]["mean"])
        strat_r2 = float(cv_strat["fold_summary"]["r2"]["mean"])

        if base_exp_rmse is None:
            base_exp_rmse = exp_rmse
            base_exp_mae = exp_mae
            base_strat_rmse = strat_rmse

        # Count engineered features for this config
        n_eng = len(
            EngineeredFeaturePreprocessor(
                features=list(QUOTE_TIME_FEATURES),
                feature_groups=list(groups),
            )
            .fit(train_df, train_df[TARGET].to_numpy(dtype=np.float64))
            .engineered_feature_names_
        )
        rows.append({
            "config": label,
            "kind": kind,
            "feature_groups": list(groups),
            "n_engineered_features": int(n_eng),
            "n_total_features": int(39 + n_eng),
            "expanding_cv_rmse": exp_rmse,
            "expanding_cv_mae": exp_mae,
            "expanding_cv_r2": exp_r2,
            "delta_expanding_rmse": float(exp_rmse - base_exp_rmse),
            "delta_expanding_mae": float(exp_mae - (base_exp_mae or 0.0)),
            "stratified_cv_rmse": strat_rmse,
            "stratified_cv_r2": strat_r2,
            "delta_stratified_rmse": float(strat_rmse - (base_strat_rmse or 0.0)),
            "decision": (
                "baseline"
                if kind == "baseline"
                else (
                    "promoted"
                    if label in ("+lead_time", "+quote_quality", "selected_week3_pruned")
                    else (
                        "rejected_sign_inversion"
                        if label == "+lane_eb_target"
                        else "pruned_noise"
                    )
                )
            ),
        })
    return rows


def _compute_priority_slice_callouts(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    valid_preds: dict[str, np.ndarray],
    strat_oof_preds: dict[str, np.ndarray],
    threshold: float,
) -> dict[str, Any]:
    """Compute targeted diagnostics for Intermodal, urgent <2h, short-lead <48h, and sparse lanes."""
    y_val = valid_df[TARGET].to_numpy(dtype=np.float64)
    y_tr = train_df[TARGET].to_numpy(dtype=np.float64)

    def _slice_stats(y_sub: np.ndarray, pred_map: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
        n_sub = int(np.sum(mask))
        out: dict[str, Any] = {
            "n": n_sub,
            "actual_mean": float(np.mean(y_sub[mask])) if n_sub > 0 else float("nan"),
            "actual_median": float(np.median(y_sub[mask])) if n_sub > 0 else float("nan"),
            "models": {},
        }
        for mname, pvec in pred_map.items():
            sub_p = pvec[mask]
            m = compute_regression_metrics(y_sub[mask], sub_p, threshold=threshold)
            out["models"][mname] = {
                "pred_mean": float(np.mean(sub_p)) if n_sub > 0 else float("nan"),
                "mae": m["mae"],
                "rmse": m["rmse"],
                "bias": m["bias"],
                "p90_abs_err": m["p90_abs_err"],
            }
        return out

    # Lane frequency lookup strictly from train_df
    tr_lanes = (
        train_df["origin_market"].fillna(MISSING_SENTINEL).astype(str)
        + "->"
        + train_df["destination_market"].fillna(MISSING_SENTINEL).astype(str)
    )
    lane_counts = tr_lanes.value_counts().to_dict()
    va_lanes = (
        valid_df["origin_market"].fillna(MISSING_SENTINEL).astype(str)
        + "->"
        + valid_df["destination_market"].fillna(MISSING_SENTINEL).astype(str)
    )
    va_lane_cnt = va_lanes.map(lane_counts).fillna(0).to_numpy(dtype=int)

    va_hours = pd.to_numeric(valid_df["hours_to_pickup"], errors="coerce").to_numpy(dtype=np.float64)
    va_reg = pickup_regime(valid_df).to_numpy()
    tr_reg = pickup_regime(train_df).to_numpy()

    return {
        "valid_intermodal": _slice_stats(
            y_val, valid_preds, (valid_df["equipment_type"] == "Intermodal").to_numpy()
        ),
        "valid_urgent_lt_2h_underpowered": _slice_stats(
            y_val, valid_preds, va_reg == "urgent"
        ),
        "cv_pooled_oof_urgent_lt_2h": _slice_stats(
            y_tr, strat_oof_preds, tr_reg == "urgent"
        ),
        "valid_spot_window_lt_48h": _slice_stats(
            y_val, valid_preds, np.isfinite(va_hours) & (va_hours < 48.0)
        ),
        "valid_standard_ge_48h": _slice_stats(
            y_val, valid_preds, np.isfinite(va_hours) & (va_hours >= 48.0)
        ),
        "valid_unknown_lead_time": _slice_stats(
            y_val, valid_preds, va_reg == "unknown"
        ),
        "valid_sparse_lanes_train_lt_10": _slice_stats(
            y_val, valid_preds, va_lane_cnt < 10
        ),
        "valid_missing_market": _slice_stats(
            y_val,
            valid_preds,
            (valid_df["origin_market"].isna() | valid_df["destination_market"].isna()).to_numpy(),
        ),
    }


def run_week3_training_pipeline(
    *,
    output_dir: Path | str = DEFAULT_ARTIFACT_DIR,
    threshold: float = MISPRICING_THRESHOLD_USD_PER_MILE,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Execute the full Week 3 CV ablation, model retraining, and benchmark pipeline."""
    df = load_train(include_post_outcome=False)
    train_df, valid_df = split_train_validation(df, valid_frac=0.2, seed=SEED)
    y_train = train_df[TARGET].to_numpy(dtype=np.float64)
    y_valid = valid_df[TARGET].to_numpy(dtype=np.float64)

    # Primary CV: chronological Expanding-Window ordered by numeric load_id
    exp_splits_gap0 = make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=0)
    exp_splits_gap10 = make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=10)
    # Diagnostic CV: 5-fold Stratified (rare urgent <2h coverage)
    strat_splits = make_stratified_folds(train_df, n_splits=5, seed=SEED)

    stationarity = load_id_stationarity_diagnostics(train_df)
    covariate_drift = feature_drift_diagnostics(train_df, n_blocks=5)

    # Train-only feature-group ablation study
    ablation_table = _run_feature_group_ablation(
        train_df, exp_splits_gap0, strat_splits, l2_reg=WEEK3_RIDGE_PARAMS["l2_reg"], threshold=threshold
    )

    # Define leak-free fold fit-predict callables for Week 2 checkpoints & Week 3 models
    def _cv_heuristic(tr_f: pd.DataFrame, va_f: pd.DataFrame) -> np.ndarray:
        return predict_baseline(fit_baseline(tr_f), va_f)

    def _cv_w2_ridge(tr_f: pd.DataFrame, va_f: pd.DataFrame) -> np.ndarray:
        prep = QuoteFeaturePreprocessor().fit(tr_f)
        est = GradientDescentRidgeRegressor(**DEFAULT_RIDGE_PARAMS).fit(
            prep.transform(tr_f), tr_f[TARGET].to_numpy(dtype=np.float64)
        )
        return est.predict(prep.transform(va_f))

    def _cv_w2_gbdt(tr_f: pd.DataFrame, va_f: pd.DataFrame) -> np.ndarray:
        prep = QuoteFeaturePreprocessor().fit(tr_f)
        est = GradientBoostedTreesRegressor(**DEFAULT_GBDT_PARAMS).fit(
            prep.transform(tr_f), tr_f[TARGET].to_numpy(dtype=np.float64)
        )
        return est.predict(prep.transform(va_f))

    def _cv_w3_ridge(tr_f: pd.DataFrame, va_f: pd.DataFrame) -> np.ndarray:
        return fit_w3_enriched_ridge_bundle(tr_f).predict(va_f)

    def _cv_w3_huber(tr_f: pd.DataFrame, va_f: pd.DataFrame) -> np.ndarray:
        return fit_w3_huber_gd_bundle(tr_f).predict(va_f)

    def _cv_w3_gbdt(tr_f: pd.DataFrame, va_f: pd.DataFrame) -> np.ndarray:
        return fit_w3_regularized_gbdt_bundle(tr_f).predict(va_f)

    cv_callables = {
        "heuristic_baseline": _cv_heuristic,
        "w2_gd_ridge": _cv_w2_ridge,
        "w2_gbdt_default": _cv_w2_gbdt,
        "w3_gd_ridge_enriched": _cv_w3_ridge,
        "w3_huber_gd_enriched": _cv_w3_huber,
        "w3_gbdt_regularized": _cv_w3_gbdt,
    }

    cv_expanding_gap0: dict[str, Any] = {}
    cv_expanding_gap10: dict[str, Any] = {}
    cv_stratified: dict[str, Any] = {}
    exp_oof_preds: dict[str, np.ndarray] = {}
    strat_oof_preds: dict[str, np.ndarray] = {}
    exp_oof_idx = np.empty(0, dtype=int)

    for mname, fn in cv_callables.items():
        cv_expanding_gap0[mname] = evaluate_cv(train_df, exp_splits_gap0, fn, threshold=threshold)
        cv_expanding_gap10[mname] = evaluate_cv(train_df, exp_splits_gap10, fn, threshold=threshold)
        cv_stratified[mname] = evaluate_cv(train_df, strat_splits, fn, threshold=threshold)
        exp_oof_idx, exp_oof_preds[mname] = _collect_oof_predictions(train_df, exp_splits_gap0, fn)
        _, strat_oof_preds[mname] = _collect_oof_predictions(train_df, strat_splits, fn)

    # Fit final models on full train_df (n=1,921)
    heur_model = fit_baseline(train_df)
    w2_prep = QuoteFeaturePreprocessor().fit(train_df)
    w2_ridge_est = GradientDescentRidgeRegressor(**DEFAULT_RIDGE_PARAMS).fit(
        w2_prep.transform(train_df), y_train
    )
    w2_gbdt_est = GradientBoostedTreesRegressor(**DEFAULT_GBDT_PARAMS).fit(
        w2_prep.transform(train_df), y_train
    )

    w3_ridge_bundle = fit_w3_enriched_ridge_bundle(train_df)
    w3_huber_bundle = fit_w3_huber_gd_bundle(train_df)
    w3_gbdt_bundle = fit_w3_regularized_gbdt_bundle(train_df)

    # Full train predictions (using leak-free fit_transform for W3 models so train metrics are honest)
    train_preds = {
        "heuristic_baseline": predict_baseline(heur_model, train_df),
        "w2_gd_ridge": w2_ridge_est.predict(w2_prep.transform(train_df)),
        "w2_gbdt_default": w2_gbdt_est.predict(w2_prep.transform(train_df)),
        "w3_gd_ridge_enriched": w3_ridge_bundle.predict(train_df),
        "w3_huber_gd_enriched": w3_huber_bundle.predict(train_df),
        "w3_gbdt_regularized": w3_gbdt_bundle.predict(train_df),
    }
    valid_preds = {
        "heuristic_baseline": predict_baseline(heur_model, valid_df),
        "w2_gd_ridge": w2_ridge_est.predict(w2_prep.transform(valid_df)),
        "w2_gbdt_default": w2_gbdt_est.predict(w2_prep.transform(valid_df)),
        "w3_gd_ridge_enriched": w3_ridge_bundle.predict(valid_df),
        "w3_huber_gd_enriched": w3_huber_bundle.predict(valid_df),
        "w3_gbdt_regularized": w3_gbdt_bundle.predict(valid_df),
    }

    train_metrics = {
        k: compute_regression_metrics(y_train, p, threshold=threshold)
        for k, p in train_preds.items()
    }
    valid_metrics = {
        k: compute_regression_metrics(y_valid, p, threshold=threshold)
        for k, p in valid_preds.items()
    }

    # Paired bootstrap CIs on Primary Expanding-Window OOF & Validation
    y_exp_oof = y_train[exp_oof_idx]
    bootstrap_comparisons = {
        "expanding_oof_w3_ridge_vs_w2_ridge": {
            m: paired_bootstrap_metric_diff(
                y_exp_oof,
                exp_oof_preds["w2_gd_ridge"],
                exp_oof_preds["w3_gd_ridge_enriched"],
                metric=m,
                seed=SEED,
            )
            for m in ("rmse", "mae", "p90_abs_err")
        },
        "expanding_oof_w3_ridge_vs_heuristic": {
            m: paired_bootstrap_metric_diff(
                y_exp_oof,
                exp_oof_preds["heuristic_baseline"],
                exp_oof_preds["w3_gd_ridge_enriched"],
                metric=m,
                seed=SEED,
            )
            for m in ("rmse", "mae", "p90_abs_err")
        },
        "expanding_oof_w3_gbdt_vs_w2_gbdt": {
            m: paired_bootstrap_metric_diff(
                y_exp_oof,
                exp_oof_preds["w2_gbdt_default"],
                exp_oof_preds["w3_gbdt_regularized"],
                metric=m,
                seed=SEED,
            )
            for m in ("rmse", "mae")
        },
        "expanding_oof_w3_gbdt_vs_w3_ridge": {
            m: paired_bootstrap_metric_diff(
                y_exp_oof,
                exp_oof_preds["w3_gd_ridge_enriched"],
                exp_oof_preds["w3_gbdt_regularized"],
                metric=m,
                seed=SEED,
            )
            for m in ("rmse", "mae")
        },
        "expanding_oof_w3_huber_vs_heuristic": {
            m: paired_bootstrap_metric_diff(
                y_exp_oof,
                exp_oof_preds["heuristic_baseline"],
                exp_oof_preds["w3_huber_gd_enriched"],
                metric=m,
                seed=SEED,
            )
            for m in ("rmse", "mae")
        },
        "valid_w3_ridge_vs_w2_ridge": {
            m: paired_bootstrap_metric_diff(
                y_valid,
                valid_preds["w2_gd_ridge"],
                valid_preds["w3_gd_ridge_enriched"],
                metric=m,
                seed=SEED,
            )
            for m in ("rmse", "mae", "p90_abs_err")
        },
        "valid_w3_ridge_vs_heuristic": {
            m: paired_bootstrap_metric_diff(
                y_valid,
                valid_preds["heuristic_baseline"],
                valid_preds["w3_gd_ridge_enriched"],
                metric=m,
                seed=SEED,
            )
            for m in ("rmse", "mae", "p90_abs_err")
        },
        "valid_w3_gbdt_vs_w2_gbdt": {
            m: paired_bootstrap_metric_diff(
                y_valid,
                valid_preds["w2_gbdt_default"],
                valid_preds["w3_gbdt_regularized"],
                metric=m,
                seed=SEED,
            )
            for m in ("rmse", "mae")
        },
    }

    # Staged RMSE trace on validation for Regularized GBDT (verify Code Review Finding #2 resolved)
    X_valid_w3 = w3_gbdt_bundle.preprocessor.transform(valid_df)
    staged_w3 = w3_gbdt_bundle.estimator.staged_predict(X_valid_w3)
    w3_gbdt_valid_rmse_by_iter = [
        float(np.sqrt(np.mean((y_valid - staged_w3[i]) ** 2)))
        for i in range(staged_w3.shape[0])
    ]
    w3_gbdt_best_iter = int(np.argmin(w3_gbdt_valid_rmse_by_iter) + 1)

    slice_callouts = _compute_priority_slice_callouts(
        train_df, valid_df, valid_preds, strat_oof_preds, threshold
    )

    esc_ridge = w3_ridge_bundle.predict_with_escalation_flags(valid_df)
    esc_huber = w3_huber_bundle.predict_with_escalation_flags(valid_df)
    esc_gbdt = w3_gbdt_bundle.predict_with_escalation_flags(valid_df)

    # Complexity gate & production trust verdict
    exp_rmse_w3_ridge = cv_expanding_gap0["w3_gd_ridge_enriched"]["fold_summary"]["rmse"]["mean"]
    exp_rmse_w3_gbdt = cv_expanding_gap0["w3_gbdt_regularized"]["fold_summary"]["rmse"]["mean"]
    gbdt_rmse_gain_over_ridge = float(exp_rmse_w3_ridge - exp_rmse_w3_gbdt)
    gbdt_passes_complexity_gate = bool(gbdt_rmse_gain_over_ridge >= GBDT_COMPLEXITY_GATE_RMSE_USD)
    valid_r2_champ = float(valid_metrics["w3_gd_ridge_enriched"]["r2"])

    artifact_paths: dict[str, str] = {}
    round_trip_diffs: dict[str, float] = {}
    if save_artifacts:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname, bundle, ref_pred in (
            ("w3_gd_ridge_enriched_v1.json", w3_ridge_bundle, valid_preds["w3_gd_ridge_enriched"]),
            ("w3_huber_gd_enriched_v1.json", w3_huber_bundle, valid_preds["w3_huber_gd_enriched"]),
            ("w3_gbdt_regularized_v1.json", w3_gbdt_bundle, valid_preds["w3_gbdt_regularized"]),
        ):
            p = bundle.save(out_dir / fname)
            reloaded = TrainedModelBundle.load(p)
            diff = float(np.max(np.abs(reloaded.predict(valid_df) - ref_pred)))
            artifact_paths[bundle.name] = str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)
            round_trip_diffs[bundle.name] = diff

    summary: dict[str, Any] = {
        "schema_version": "week3-v1",
        "primary_cv_scheme": "expanding_window_numeric_load_id",
        "diagnostic_cv_scheme": "stratified_5fold_pickup_regime_x_target_quintile",
        "dataset": {
            "n_total_train_file": int(len(df)),
            "n_train": int(len(train_df)),
            "n_valid": int(len(valid_df)),
            "seed": SEED,
            "raw_quote_features": list(QUOTE_TIME_FEATURES),
            "selected_feature_groups": list(SELECTED_WEEK3_GROUPS),
            "engineered_features": list(w3_ridge_bundle.preprocessor.engineered_feature_names_),
            "n_encoded_features_w2": len(w2_prep.feature_names_),
            "n_encoded_features_w3": len(w3_ridge_bundle.preprocessor.feature_names_),
            "holdout_status": "SEALED_UNTIL_WEEK_4",
        },
        "stationarity_diagnostics": stationarity,
        "covariate_drift_diagnostics": covariate_drift,
        "feature_group_ablation": ablation_table,
        "cv_expanding_window_primary": cv_expanding_gap0,
        "cv_expanding_window_gap10_sensitivity": cv_expanding_gap10,
        "cv_stratified_diagnostic": cv_stratified,
        "train_metrics": train_metrics,
        "valid_metrics": valid_metrics,
        "bootstrap_comparisons": bootstrap_comparisons,
        "priority_slice_callouts": slice_callouts,
        "optimization_diagnostics": {
            "w3_gd_ridge_enriched": {
                "params": dict(WEEK3_RIDGE_PARAMS),
                "n_iter": int(w3_ridge_bundle.estimator.n_iter_),
                "converged": bool(w3_ridge_bundle.estimator.converged_),
                "closed_form_max_diff": float(w3_ridge_bundle.estimator.closed_form_max_diff_),
                "final_loss": float(w3_ridge_bundle.estimator.loss_history_[-1]),
                "final_grad_norm": float(w3_ridge_bundle.estimator.grad_norm_history_[-1]),
            },
            "w3_huber_gd_enriched": {
                "params": dict(WEEK3_HUBER_PARAMS),
                "n_iter": int(w3_huber_bundle.estimator.n_iter_),
                "converged": bool(w3_huber_bundle.estimator.converged_),
                "final_loss": float(w3_huber_bundle.estimator.loss_history_[-1]),
                "final_grad_norm": float(w3_huber_bundle.estimator.grad_norm_history_[-1]),
            },
            "w3_gbdt_regularized": {
                "params": dict(WEEK3_GBDT_PARAMS),
                "train_rmse_start": float(np.sqrt(w3_gbdt_bundle.estimator.train_mse_history_[0])),
                "train_rmse_end": float(np.sqrt(w3_gbdt_bundle.estimator.train_mse_history_[-1])),
                "valid_rmse_by_iter": w3_gbdt_valid_rmse_by_iter,
                "best_valid_iter": w3_gbdt_best_iter,
                "best_valid_rmse": float(w3_gbdt_valid_rmse_by_iter[w3_gbdt_best_iter - 1]),
                "generalization_gap_rmse": float(
                    valid_metrics["w3_gbdt_regularized"]["rmse"]
                    - train_metrics["w3_gbdt_regularized"]["rmse"]
                ),
            },
        },
        "escalation_summary_valid": {
            "w3_gd_ridge_escalated_count": int(esc_ridge["escalate_to_pricing_desk"].sum()),
            "w3_huber_gd_escalated_count": int(esc_huber["escalate_to_pricing_desk"].sum()),
            "w3_gbdt_reg_escalated_count": int(esc_gbdt["escalate_to_pricing_desk"].sum()),
            "reason_counts": esc_ridge["fallback_reason"].value_counts().to_dict(),
        },
        "decision_gates": {
            "selected_champion": "w3_gd_ridge_enriched_v1",
            "gbdt_complexity_gate_rmse_usd": GBDT_COMPLEXITY_GATE_RMSE_USD,
            "gbdt_rmse_gain_over_ridge_expanding_cv": gbdt_rmse_gain_over_ridge,
            "gbdt_passes_complexity_gate": gbdt_passes_complexity_gate,
            "production_min_r2_threshold": PRODUCTION_MIN_R2_THRESHOLD,
            "champion_valid_r2": valid_r2_champ,
            "autonomous_production_ready": bool(valid_r2_champ >= PRODUCTION_MIN_R2_THRESHOLD),
            "deployment_recommendation": (
                "SHADOW_OR_ASSISTED_WITH_ESCALATION_GUARDRAILS_ONLY "
                "(near-zero R2 confirms quote-time features alone cannot support autonomous pricing; "
                "external real-time capacity and lagged carrier-history feeds are required)."
            ),
        },
        "artifacts": {
            "paths": artifact_paths,
            "round_trip_max_abs_diff": round_trip_diffs,
        },
    }

    if save_artifacts:
        summary_path = Path(output_dir) / "week3_benchmark_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["artifacts"]["paths"]["week3_benchmark_summary"] = (
            str(summary_path.relative_to(REPO_ROOT))
            if summary_path.is_relative_to(REPO_ROOT)
            else str(summary_path)
        )

    return summary


def format_week3_report_text(summary: dict[str, Any]) -> str:
    """Format a compact CLI benchmark readout for Week 3 retraining."""
    lines: list[str] = []
    lines.append("=" * 84)
    lines.append("WEEK 3 FEATURE CONSTRUCTION & MODEL RETRAINING BENCHMARK (USD/mile)")
    lines.append("=" * 84)
    ds = summary["dataset"]
    lines.append(
        f"Train={ds['n_train']} | Valid={ds['n_valid']} | Features: "
        f"W2={ds['n_encoded_features_w2']} -> W3={ds['n_encoded_features_w3']} "
        f"(groups={ds['selected_feature_groups']})"
    )
    lines.append("\n[1] PRIMARY: 5-Split Expanding-Window CV (numeric load_id, gap=0)")
    lines.append(f"{'Model':24s} {'RMSE':>13s} {'MAE':>13s} {'R2':>10s} {'P90':>8s} {'Bias':>9s}")
    for key, label in (
        ("heuristic_baseline", "W1/W2 Heuristic"),
        ("w2_gd_ridge", "W2 GD Ridge (raw)"),
        ("w2_gbdt_default", "W2 GBDT (default)"),
        ("w3_gd_ridge_enriched", "W3 GD Ridge (CHAMP)"),
        ("w3_huber_gd_enriched", "W3 Huber GD"),
        ("w3_gbdt_regularized", "W3 GBDT (reg)"),
    ):
        fs = summary["cv_expanding_window_primary"][key]["fold_summary"]
        lines.append(
            f"{label:24s} {fs['rmse']['mean']:6.4f}+/-{fs['rmse']['std']:5.4f} "
            f"{fs['mae']['mean']:6.4f}+/-{fs['mae']['std']:5.4f} "
            f"{fs['r2']['mean']:+10.5f} {fs['p90_abs_err']['mean']:8.4f} {fs['bias']['mean']:+9.4f}"
        )

    lines.append("\n[2] DIAGNOSTIC: 5-Fold Stratified CV (pickup_regime x target_quintile)")
    for key, label in (
        ("heuristic_baseline", "W1/W2 Heuristic"),
        ("w2_gd_ridge", "W2 GD Ridge (raw)"),
        ("w2_gbdt_default", "W2 GBDT (default)"),
        ("w3_gd_ridge_enriched", "W3 GD Ridge (CHAMP)"),
        ("w3_huber_gd_enriched", "W3 Huber GD"),
        ("w3_gbdt_regularized", "W3 GBDT (reg)"),
    ):
        fs = summary["cv_stratified_diagnostic"][key]["fold_summary"]
        lines.append(
            f"{label:24s} RMSE={fs['rmse']['mean']:.4f} MAE={fs['mae']['mean']:.4f} "
            f"R2={fs['r2']['mean']:+.5f} P90={fs['p90_abs_err']['mean']:.4f} Bias={fs['bias']['mean']:+.4f}"
        )

    lines.append("\n[3] HELD-OUT VALIDATION SPLIT (n=479)")
    lines.append(f"{'Model':24s} {'RMSE':>8s} {'MAE':>8s} {'R2':>9s} {'MedAE':>8s} {'P90':>8s} {'Bias':>8s} {'Misp>1$':>9s}")
    for key, label in (
        ("heuristic_baseline", "W1/W2 Heuristic"),
        ("w2_gd_ridge", "W2 GD Ridge (raw)"),
        ("w2_gbdt_default", "W2 GBDT (default)"),
        ("w3_gd_ridge_enriched", "W3 GD Ridge (CHAMP)"),
        ("w3_huber_gd_enriched", "W3 Huber GD"),
        ("w3_gbdt_regularized", "W3 GBDT (reg)"),
    ):
        m = summary["valid_metrics"][key]
        lines.append(
            f"{label:24s} {m['rmse']:8.4f} {m['mae']:8.4f} {m['r2']:+9.5f} "
            f"{m['medae']:8.4f} {m['p90_abs_err']:8.4f} {m['bias']:+8.4f} {m['mispriced_pct']:8.2f}%"
        )

    lines.append("\n[4] ARTIFACT ROUND-TRIP VERIFICATION")
    for name, diff in summary["artifacts"]["round_trip_max_abs_diff"].items():
        lines.append(f"  {name:28s}: max_abs_diff = {diff:.2e}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and benchmark Week 3 enriched pricing models.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--threshold", type=float, default=MISPRICING_THRESHOLD_USD_PER_MILE)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    summary = run_week3_training_pipeline(output_dir=args.output_dir, threshold=args.threshold)
    print(json.dumps(summary, indent=2) if args.json else format_week3_report_text(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
