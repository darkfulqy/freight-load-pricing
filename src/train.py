"""Week 2 model training, dual-track CV evaluation, and artifact export CLI.

Trains two default-hyperparameter models strictly on the Week 1 training split
(``n=1,921``, ``SEED=42``) using only ``QUOTE_TIME_FEATURES``:
1. Regularized linear regression via batch gradient descent (``gd_ridge``)
2. Gradient-boosted decision trees via functional gradient descent (``gbdt``)

Evaluates both models alongside the Week 1 heuristic baseline across:
- 5-Fold Stratified CV on ``train`` (primary model diagnostic)
- 5-Split Expanding-Window CV ordered by ``load_id`` on ``train`` (temporal check)
- Held-out Week 1 validation split (``n=479``, untouched during fitting)

Holdout data remains strictly sealed until Week 4.

Usage
-----
    python -m src.train
    python -m src.train --json
    python -m src.train --output-dir artifacts/models
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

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
    load_id_stationarity_diagnostics,
    make_expanding_window_splits,
    make_stratified_folds,
)
from src.data import (
    QUOTE_TIME_FEATURES,
    REPO_ROOT,
    SEED,
    TARGET,
    load_train,
    split_train_validation,
)
from src.features import QuoteFeaturePreprocessor
from src.models import (
    DEFAULT_GBDT_PARAMS,
    DEFAULT_RIDGE_PARAMS,
    GradientBoostedTreesRegressor,
    GradientDescentRidgeRegressor,
    TrainedModelBundle,
)

DEFAULT_ARTIFACT_DIR = REPO_ROOT / "artifacts" / "models"


def fit_gd_ridge_bundle(
    train_df: pd.DataFrame,
    params: dict[str, Any] | None = None,
) -> TrainedModelBundle:
    """Fit default batch-GD Ridge bundle strictly on ``train_df``."""
    cfg = dict(DEFAULT_RIDGE_PARAMS)
    if params:
        cfg.update(params)
    prep = QuoteFeaturePreprocessor(
        features=tuple(QUOTE_TIME_FEATURES),
        standardize_numeric=True,
        add_missing_indicators=True,
    )
    X_tr = prep.fit_transform(train_df)
    y_tr = train_df[TARGET].to_numpy(dtype=np.float64)
    est = GradientDescentRidgeRegressor(**cfg).fit(X_tr, y_tr)
    return TrainedModelBundle(
        name="gd_ridge",
        preprocessor=prep,
        estimator=est,
        metadata={
            "week": 2,
            "seed": SEED,
            "n_train": int(len(train_df)),
            "n_encoded_features": int(X_tr.shape[1]),
            "quote_time_features": list(QUOTE_TIME_FEATURES),
            "hyperparameter_regime": "default",
            "optimization": "batch_gradient_descent_parameter_space",
        },
    )


def fit_gbdt_bundle(
    train_df: pd.DataFrame,
    params: dict[str, Any] | None = None,
) -> TrainedModelBundle:
    """Fit default functional-GD GBDT bundle strictly on ``train_df``."""
    cfg = dict(DEFAULT_GBDT_PARAMS)
    if params:
        cfg.update(params)
    prep = QuoteFeaturePreprocessor(
        features=tuple(QUOTE_TIME_FEATURES),
        standardize_numeric=True,
        add_missing_indicators=True,
    )
    X_tr = prep.fit_transform(train_df)
    y_tr = train_df[TARGET].to_numpy(dtype=np.float64)
    est = GradientBoostedTreesRegressor(**cfg).fit(X_tr, y_tr)
    return TrainedModelBundle(
        name="gbdt",
        preprocessor=prep,
        estimator=est,
        metadata={
            "week": 2,
            "seed": SEED,
            "n_train": int(len(train_df)),
            "n_encoded_features": int(X_tr.shape[1]),
            "quote_time_features": list(QUOTE_TIME_FEATURES),
            "hyperparameter_regime": "default",
            "optimization": "functional_gradient_descent_cart_trees",
        },
    )


def _top_ridge_weights(bundle: TrainedModelBundle, top_k: int = 10) -> list[dict[str, Any]]:
    est = bundle.estimator
    assert isinstance(est, GradientDescentRidgeRegressor)
    names = bundle.preprocessor.feature_names_
    order = np.argsort(np.abs(est.weights_))[::-1][:top_k]
    return [
        {"feature": names[int(i)], "weight": float(est.weights_[int(i)])}
        for i in order
    ]


def _top_gbdt_importances(bundle: TrainedModelBundle, top_k: int = 10) -> list[dict[str, Any]]:
    est = bundle.estimator
    assert isinstance(est, GradientBoostedTreesRegressor)
    names = bundle.preprocessor.feature_names_
    order = np.argsort(est.feature_importances_)[::-1][:top_k]
    return [
        {"feature": names[int(i)], "importance": float(est.feature_importances_[int(i)])}
        for i in order
    ]


def _staged_gbdt_curve(
    bundle: TrainedModelBundle,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute train and validation RMSE/MAE at every boosting iteration 1..M."""
    est = bundle.estimator
    assert isinstance(est, GradientBoostedTreesRegressor)
    X_tr = bundle.preprocessor.transform(train_df)
    X_va = bundle.preprocessor.transform(valid_df)
    y_tr = train_df[TARGET].to_numpy(dtype=np.float64)
    y_va = valid_df[TARGET].to_numpy(dtype=np.float64)

    tr_staged = est.staged_predict(X_tr)
    va_staged = est.staged_predict(X_va)

    tr_rmse = [float(np.sqrt(np.mean((tr_staged[m] - y_tr) ** 2))) for m in range(len(tr_staged))]
    va_rmse = [float(np.sqrt(np.mean((va_staged[m] - y_va) ** 2))) for m in range(len(va_staged))]
    tr_mae = [float(np.mean(np.abs(tr_staged[m] - y_tr))) for m in range(len(tr_staged))]
    va_mae = [float(np.mean(np.abs(va_staged[m] - y_va))) for m in range(len(va_staged))]

    best_rmse_iter = int(np.argmin(va_rmse)) + 1
    best_mae_iter = int(np.argmin(va_mae)) + 1
    return {
        "n_estimators": len(tr_staged),
        "best_valid_rmse_iter": best_rmse_iter,
        "best_valid_rmse": float(va_rmse[best_rmse_iter - 1]),
        "best_valid_mae_iter": best_mae_iter,
        "best_valid_mae": float(va_mae[best_mae_iter - 1]),
        "final_train_rmse": float(tr_rmse[-1]),
        "final_valid_rmse": float(va_rmse[-1]),
        "final_train_mae": float(tr_mae[-1]),
        "final_valid_mae": float(va_mae[-1]),
        "train_rmse": tr_rmse,
        "valid_rmse": va_rmse,
        "train_mae": tr_mae,
        "valid_mae": va_mae,
    }


def run_training_pipeline(
    output_dir: str | Path | None = DEFAULT_ARTIFACT_DIR,
    threshold: float = MISPRICING_THRESHOLD_USD_PER_MILE,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Execute full Week 2 CV, final training, validation evaluation, and artifact export."""
    df = load_train(include_post_outcome=False)
    train_df, valid_df = split_train_validation(df, seed=SEED)

    y_train = train_df[TARGET].to_numpy(dtype=np.float64)
    y_valid = valid_df[TARGET].to_numpy(dtype=np.float64)

    # 1. Stationarity audit along load_id on train split
    stationarity = load_id_stationarity_diagnostics(train_df)

    # 2. Dual-track CV strictly on train_df (n=1,921)
    strat_splits = make_stratified_folds(train_df, n_splits=5, seed=SEED)
    exp_splits = make_expanding_window_splits(train_df, n_splits=5, min_train_frac=0.35, gap=0)

    def _fit_pred_heuristic(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        return predict_baseline(fit_baseline(tr), va)

    def _fit_pred_ridge(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        return fit_gd_ridge_bundle(tr).predict(va)

    def _fit_pred_gbdt(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        return fit_gbdt_bundle(tr).predict(va)

    cv_stratified = {
        "heuristic_baseline": evaluate_cv(train_df, strat_splits, _fit_pred_heuristic, threshold),
        "gd_ridge": evaluate_cv(train_df, strat_splits, _fit_pred_ridge, threshold),
        "gbdt": evaluate_cv(train_df, strat_splits, _fit_pred_gbdt, threshold),
    }
    cv_expanding = {
        "heuristic_baseline": evaluate_cv(train_df, exp_splits, _fit_pred_heuristic, threshold),
        "gd_ridge": evaluate_cv(train_df, exp_splits, _fit_pred_ridge, threshold),
        "gbdt": evaluate_cv(train_df, exp_splits, _fit_pred_gbdt, threshold),
    }

    # 3. Fit final default models on full train_df (n=1,921)
    heuristic_model = fit_baseline(train_df)
    ridge_bundle = fit_gd_ridge_bundle(train_df)
    gbdt_bundle = fit_gbdt_bundle(train_df)

    # 4. Evaluate on train_df (in-sample diagnostics) and untouched valid_df (n=479)
    const_median_val = float(np.median(y_train))
    const_mean_val = float(np.mean(y_train))

    preds_train = {
        "constant_median": np.full(len(train_df), const_median_val, dtype=np.float64),
        "constant_mean": np.full(len(train_df), const_mean_val, dtype=np.float64),
        "heuristic_baseline": predict_baseline(heuristic_model, train_df),
        "gd_ridge": ridge_bundle.predict(train_df),
        "gbdt": gbdt_bundle.predict(train_df),
    }
    preds_valid = {
        "constant_median": np.full(len(valid_df), const_median_val, dtype=np.float64),
        "constant_mean": np.full(len(valid_df), const_mean_val, dtype=np.float64),
        "heuristic_baseline": predict_baseline(heuristic_model, valid_df),
        "gd_ridge": ridge_bundle.predict(valid_df),
        "gbdt": gbdt_bundle.predict(valid_df),
    }

    train_metrics = {
        name: compute_regression_metrics(y_train, pred, threshold=threshold)
        for name, pred in preds_train.items()
    }
    valid_metrics = {
        name: compute_regression_metrics(y_valid, pred, threshold=threshold)
        for name, pred in preds_valid.items()
    }

    # 5. Staged boosting trajectory & GD convergence diagnostics
    gbdt_staged = _staged_gbdt_curve(gbdt_bundle, train_df, valid_df)
    ridge_diag = ridge_bundle.estimator.to_dict()["diagnostics"]

    # 6. Save artifacts and verify exact round-trip prediction parity
    artifact_paths: dict[str, str] = {}
    roundtrip_max_abs_diff: dict[str, float] = {}
    if save_artifacts and output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        ridge_path = ridge_bundle.save(out_path / "gd_ridge_v1.json")
        gbdt_path = gbdt_bundle.save(out_path / "gbdt_v1.json")

        reloaded_ridge = TrainedModelBundle.load(ridge_path)
        reloaded_gbdt = TrainedModelBundle.load(gbdt_path)
        roundtrip_max_abs_diff["gd_ridge"] = float(
            np.max(np.abs(reloaded_ridge.predict(valid_df) - preds_valid["gd_ridge"]))
        )
        roundtrip_max_abs_diff["gbdt"] = float(
            np.max(np.abs(reloaded_gbdt.predict(valid_df) - preds_valid["gbdt"]))
        )
        try:
            artifact_paths["gd_ridge"] = str(ridge_path.relative_to(REPO_ROOT))
            artifact_paths["gbdt"] = str(gbdt_path.relative_to(REPO_ROOT))
        except ValueError:
            artifact_paths["gd_ridge"] = str(ridge_path)
            artifact_paths["gbdt"] = str(gbdt_path)

    report: dict[str, Any] = {
        "split": {
            "seed": SEED,
            "n_total": int(len(df)),
            "n_train": int(len(train_df)),
            "n_valid": int(len(valid_df)),
            "features_used": list(QUOTE_TIME_FEATURES),
            "n_encoded_features": int(len(ridge_bundle.preprocessor.feature_names_)),
        },
        "stationarity_audit": stationarity,
        "default_hyperparameters": {
            "gd_ridge": dict(DEFAULT_RIDGE_PARAMS),
            "gbdt": dict(DEFAULT_GBDT_PARAMS),
        },
        "cv_stratified_5fold": cv_stratified,
        "cv_expanding_window_5split": cv_expanding,
        "train_metrics": train_metrics,
        "valid_metrics": valid_metrics,
        "gd_ridge_diagnostics": {
            "intercept": float(ridge_bundle.estimator.intercept_),
            "n_iter": int(ridge_diag["n_iter"]),
            "converged": bool(ridge_diag["converged"]),
            "initial_loss": float(ridge_diag["initial_loss"]),
            "final_loss": float(ridge_diag["final_loss"]),
            "initial_grad_norm": float(ridge_diag["initial_grad_norm"]),
            "final_grad_norm": float(ridge_diag["final_grad_norm"]),
            "closed_form_max_diff": float(ridge_diag["closed_form_max_diff"]),
            "top_weights": _top_ridge_weights(ridge_bundle, top_k=10),
        },
        "gbdt_diagnostics": {
            "init_prediction": float(gbdt_bundle.estimator.init_prediction_),
            "best_valid_rmse_iter": int(gbdt_staged["best_valid_rmse_iter"]),
            "best_valid_rmse": float(gbdt_staged["best_valid_rmse"]),
            "best_valid_mae_iter": int(gbdt_staged["best_valid_mae_iter"]),
            "best_valid_mae": float(gbdt_staged["best_valid_mae"]),
            "final_train_rmse": float(gbdt_staged["final_train_rmse"]),
            "final_valid_rmse": float(gbdt_staged["final_valid_rmse"]),
            "generalization_gap_rmse": float(
                gbdt_staged["final_valid_rmse"] - gbdt_staged["final_train_rmse"]
            ),
            "top_feature_importances": _top_gbdt_importances(gbdt_bundle, top_k=10),
        },
        "artifacts": {
            "paths": artifact_paths,
            "roundtrip_max_abs_diff": roundtrip_max_abs_diff,
        },
    }

    if save_artifacts and output_dir is not None:
        summary_path = Path(output_dir) / "week2_benchmark_summary.json"
        summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        try:
            report["artifacts"]["paths"]["summary"] = str(summary_path.relative_to(REPO_ROOT))
        except ValueError:
            report["artifacts"]["paths"]["summary"] = str(summary_path)

    return report


def format_report_text(report: dict[str, Any]) -> str:
    """Format a compact metric-first CLI summary table."""
    sp = report["split"]
    lines = [
        "=== Week 2 Baseline Modeling Benchmark (USD/mile) ===",
        f"Split: train n={sp['n_train']} | valid n={sp['n_valid']} | seed={sp['seed']} "
        f"| quote features={len(sp['features_used'])} -> {sp['n_encoded_features']} encoded cols",
        "",
        "Validation Metrics (n=479, untouched during fitting):",
        f"  {'Model':<22} {'MAE':>8} {'RMSE':>8} {'R2':>8} {'MedAE':>8} {'P90':>8} {'Bias':>8} {'Misp>1$':>8}",
    ]
    for name in ("constant_median", "constant_mean", "heuristic_baseline", "gd_ridge", "gbdt"):
        m = report["valid_metrics"][name]
        lines.append(
            f"  {name:<22} {m['mae']:8.4f} {m['rmse']:8.4f} {m['r2']:+8.4f} "
            f"{m['medae']:8.4f} {m['p90_abs_err']:8.4f} {m['bias']:+8.4f} {m['mispriced_pct']:7.2f}%"
        )

    lines.append("")
    lines.append("5-Fold Stratified CV on Train (n=1,921, fold mean +/- std):")
    for name in ("heuristic_baseline", "gd_ridge", "gbdt"):
        fs = report["cv_stratified_5fold"][name]["fold_summary"]
        lines.append(
            f"  {name:<22} MAE={fs['mae']['mean']:.4f}+/-{fs['mae']['std']:.4f} | "
            f"RMSE={fs['rmse']['mean']:.4f}+/-{fs['rmse']['std']:.4f} | "
            f"R2={fs['r2']['mean']:+.4f}+/-{fs['r2']['std']:.4f}"
        )

    lines.append("")
    lines.append("5-Split Expanding-Window CV (load_id ordered, fold mean +/- std):")
    for name in ("heuristic_baseline", "gd_ridge", "gbdt"):
        fs = report["cv_expanding_window_5split"][name]["fold_summary"]
        lines.append(
            f"  {name:<22} MAE={fs['mae']['mean']:.4f}+/-{fs['mae']['std']:.4f} | "
            f"RMSE={fs['rmse']['mean']:.4f}+/-{fs['rmse']['std']:.4f} | "
            f"R2={fs['r2']['mean']:+.4f}+/-{fs['r2']['std']:.4f}"
        )

    rd = report["gd_ridge_diagnostics"]
    gd = report["gbdt_diagnostics"]
    lines.extend([
        "",
        f"GD Ridge Convergence: iter={rd['n_iter']} (converged={rd['converged']}), "
        f"final_grad_norm={rd['final_grad_norm']:.2e}, closed_form_max_diff={rd['closed_form_max_diff']:.2e}",
        f"GBDT Overfitting Audit: train RMSE={gd['final_train_rmse']:.4f} -> valid RMSE={gd['final_valid_rmse']:.4f} "
        f"(gap={gd['generalization_gap_rmse']:+.4f}); best valid RMSE={gd['best_valid_rmse']:.4f} at iter {gd['best_valid_rmse_iter']}",
    ])
    if report["artifacts"]["paths"]:
        lines.append("Saved Artifacts: " + ", ".join(report["artifacts"]["paths"].values()))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Week 2 default models and export artifacts.")
    parser.add_argument("--json", action="store_true", help="Emit full benchmark JSON to stdout.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="Directory for saved JSON model artifacts.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=MISPRICING_THRESHOLD_USD_PER_MILE,
        help="Absolute error threshold (USD/mile) for mispriced rate.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run training and evaluation without writing artifact files.",
    )
    args = parser.parse_args(argv)
    report = run_training_pipeline(
        output_dir=args.output_dir,
        threshold=args.threshold,
        save_artifacts=not args.no_save,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
