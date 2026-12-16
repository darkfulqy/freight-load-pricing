"""Week 5 follow-up: latent rate model vs the Week 4 MLP and the recalibrated Ridge.

Form and settings are chosen on training CV only. Validation is scored after the
choice is fixed; the Week 6 holdout is not read.

Run after ``src.evaluate_week5``:
    python -m src.evaluate_week5_latent
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cv import (
    compute_regression_metrics,
    evaluate_cv,
    make_expanding_window_splits,
    make_stratified_folds,
    paired_bootstrap_metric_diff,
)
from src.data import SEED, TARGET, load_train, split_train_validation
from src.evaluate_week5 import (
    DEFAULT_FIGURES_DIR,
    DEFAULT_WEEK5_DIR,
    RECALIBRATED_RIDGE_PARAMS,
    _fit_and_evaluate_conformal_suite,
    _sort_chrono,
)
from src.advanced_models import MLPRegressor
from src.feature_engineering import EngineeredFeaturePreprocessor
from src.latent_rate import LatentRateModel
from src.models import GradientDescentRidgeRegressor, TrainedModelBundle
from src.plotstyle import BLUE, CONTEXT_GRAY, INK, ORANGE, apply_style
from src.uncertainty import compute_interval_metrics, finite_sample_conformal_quantile

ALPHAS = (0.20, 0.10)
VARIANTS = ("none", "sigma", "shift_sigma", "slope_sigma")


def winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> np.ndarray:
    return (hi - lo) + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def boot_mean_diff(d: np.ndarray, n_boot: int = 2000) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    b = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return {"observed_diff": float(d.mean()), "ci_low_95": float(lo), "ci_high_95": float(hi)}


def _fit_predict_engineered(make_est: Any) -> Any:
    def run(t: pd.DataFrame, v: pd.DataFrame) -> np.ndarray:
        t = _sort_chrono(t)
        yt = t[TARGET].to_numpy(dtype=np.float64)
        p = EngineeredFeaturePreprocessor()
        X = p.fit_transform(t, yt)
        return make_est().fit(X, yt).predict(p.transform(v))
    return run


def main() -> int:
    tr, va = split_train_validation(load_train())
    y, yv = tr[TARGET].to_numpy(dtype=float), va[TARGET].to_numpy(dtype=float)
    exp0, strat = make_expanding_window_splits(tr), make_stratified_folds(tr)
    rerun = DEFAULT_WEEK5_DIR / "w4_rerun"
    tuned = json.loads((rerun / "week4_tuning_summary.json").read_text())
    mlp_params = dict(tuned["grids"]["mlp_tuned"]["selected"]["params"])
    mlp_params["hidden_dims"] = tuple(mlp_params["hidden_dims"])

    # 1. Choose the Intermodal form on the project's primary metric (expanding-window CV).
    variants = {}
    for form in VARIANTS:
        cv = evaluate_cv(tr, exp0, lambda t, v, f=form: LatentRateModel(intermodal=f).fit(t).predict(v))
        variants[form] = cv["fold_summary"]["rmse"]["mean"]
    chosen = min(variants, key=variants.get)

    # 2. Training CV for the three contenders.
    fits = {
        "w4_mlp_tuned": _fit_predict_engineered(lambda: MLPRegressor(**mlp_params)),
        "w5_ridge_recalibrated": _fit_predict_engineered(
            lambda: GradientDescentRidgeRegressor(**RECALIBRATED_RIDGE_PARAMS)),
        "w5_latent_rate": lambda t, v: LatentRateModel(intermodal=chosen).fit(t).predict(v),
    }
    exp_rmse, exp_oof = {}, {}
    for name, fn in fits.items():
        exp_rmse[name] = evaluate_cv(tr, exp0, fn)["fold_summary"]["rmse"]["mean"]
        o = np.full(len(tr), np.nan)
        for s in exp0:
            o[s.valid_idx] = fn(tr.iloc[s.train_idx], tr.iloc[s.valid_idx])
        exp_oof[name] = o

    final = LatentRateModel(intermodal=chosen).fit(tr)
    bundles = {
        "w4_mlp_tuned": TrainedModelBundle.load(rerun / "w4_mlp_tuned_v1.json"),
        "w5_ridge_recalibrated": TrainedModelBundle.load(DEFAULT_WEEK5_DIR / "w5_ridge_recalibrated_v1.json"),
    }
    oof, oof_iv, val, val_iv = {}, {}, {}, {}
    for name, b in bundles.items():
        s = _fit_and_evaluate_conformal_suite(
            tr, va, model_name=name, fit_predict_fn=fits[name], full_predict_fn=b.predict, strat_splits=strat)
        oof[name], val[name] = s["oof_pred"], s["valid_pred"]
        oof_iv[name] = {a: s["oof_intervals"]["cv_mondrian_adaptive"][f"{a:.2f}"] for a in ALPHAS}
        val_iv[name] = {a: s["valid_intervals"]["cv_mondrian_adaptive"][f"{a:.2f}"] for a in ALPHAS}

    # 3. Latent intervals: score each row by how far out it falls in its own predicted
    #    distribution, then use the conformal quantile of those scores as the model level.
    name = "w5_latent_rate"
    models = [LatentRateModel(intermodal=chosen).fit(tr.iloc[s.train_idx]) for s in strat]
    pred, score = np.zeros(len(tr)), np.zeros(len(tr))
    for m, s in zip(models, strat):
        v = tr.iloc[s.valid_idx]
        pred[s.valid_idx] = m.predict(v)
        score[s.valid_idx] = 2 * np.abs(m.cdf(v, y[s.valid_idx]) - 0.5)
    oof[name], val[name] = pred, final.predict(va)
    oof_iv[name], val_iv[name], levels = {}, {}, {}
    for a in ALPHAS:
        lo, hi = np.zeros(len(tr)), np.zeros(len(tr))
        for m, s in zip(models, strat):  # level for a fold comes from the other folds
            lvl = finite_sample_conformal_quantile(score[s.train_idx], a)
            lo[s.valid_idx], hi[s.valid_idx] = m.predict_interval(tr.iloc[s.valid_idx], lvl)
        levels[f"{a:.2f}"] = finite_sample_conformal_quantile(score, a)
        oof_iv[name][a], val_iv[name][a] = (lo, hi), final.predict_interval(va, levels[f"{a:.2f}"])

    # 4. Scores.
    def scorecard(df: pd.DataFrame, t: np.ndarray, p: np.ndarray, iv: dict) -> dict[str, Any]:
        h = df["hours_to_pickup"].to_numpy(dtype=float)
        im = (df["equipment_type"] == "Intermodal").to_numpy()
        out = {}
        for s, k in {"overall": np.ones(len(df), bool), "intermodal": im, "spot_lt_48h": h < 48,
                     "advance_ge_120h": h >= 120, "missing_lead_time": np.isnan(h)}.items():
            out[s] = {"point": compute_regression_metrics(t[k], p[k])}
            for a in ALPHAS:
                lo, hi = iv[a]
                out[s][f"interval_{a:.2f}"] = compute_interval_metrics(t[k], p[k], lo[k], hi[k], alpha=a)
        return out

    covered = ~np.isnan(exp_oof[name])
    summary: dict[str, Any] = {
        "chosen_form": chosen, "variant_expanding_cv_rmse": variants, "expanding_cv_rmse": exp_rmse,
        "conformal_levels": levels, "coef": final.coef_.tolist(), "sigma": final.sigma_.tolist(),
        "bounds": [final.lo_, final.hi_],
        "train_oof": {n: scorecard(tr, y, oof[n], oof_iv[n]) for n in fits},
        "valid": {n: scorecard(va, yv, val[n], val_iv[n]) for n in fits},
        "baselines_valid": {
            "naive_mean": compute_regression_metrics(yv, np.full(len(yv), y.mean())),
            "naive_median": compute_regression_metrics(yv, np.full(len(yv), np.median(y)))},
        "latent_median_quote": {"valid": compute_regression_metrics(yv, final.quantile(va, 0.5))},
        "paired_vs": {},
    }
    for b in bundles:
        rm = lambda t, p0, p1, m: paired_bootstrap_metric_diff(t, p0, p1, metric=m, n_boot=2000, seed=SEED)
        summary["paired_vs"][b] = {
            "expanding_oof_rmse": rm(y[covered], exp_oof[b][covered], exp_oof[name][covered], "rmse"),
            "strat_oof_rmse": rm(y, oof[b], oof[name], "rmse"),
            "strat_oof_mae": rm(y, oof[b], oof[name], "mae"),
            "valid_rmse": rm(yv, val[b], val[name], "rmse"),
            "valid_mae": rm(yv, val[b], val[name], "mae"),
            "strat_oof_winkler90": boot_mean_diff(
                winkler(y, *oof_iv[name][0.1], 0.1) - winkler(y, *oof_iv[b][0.1], 0.1)),
            "valid_winkler90": boot_mean_diff(
                winkler(yv, *val_iv[name][0.1], 0.1) - winkler(yv, *val_iv[b][0.1], 0.1)),
        }
    # RMSE the fitted noise alone would produce: how much room is left if the model is right.
    qs = np.stack([final.quantile(tr, (i + 0.5) / 100) for i in range(100)])
    summary["model_implied_noise_rmse_train"] = float(np.sqrt(np.mean(qs.var(axis=0))))

    final.save(DEFAULT_WEEK5_DIR / "w5_latent_rate_v1.json", conformal_levels=levels)
    (DEFAULT_WEEK5_DIR / "week5_latent_summary.json").write_text(json.dumps(summary, indent=2))

    # 5. Figure.
    apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    order = np.argsort(val[name])
    x = np.arange(len(yv))
    mlo, mhi = val_iv["w4_mlp_tuned"][0.1]
    llo, lhi = val_iv[name][0.1]
    mo = np.argsort(val["w4_mlp_tuned"])
    for a_, (o, lo, hi, p, c, t) in zip(ax, [
        (mo, mlo, mhi, val["w4_mlp_tuned"], ORANGE, "A. MLP + Mondrian conformal"),
        (order, llo, lhi, val[name], BLUE, "B. Latent rate model")]):
        a_.fill_between(x, lo[o], hi[o], color=c, alpha=0.25, label="90% interval")
        a_.scatter(x, yv[o], s=8, color=CONTEXT_GRAY, label="Actual rate")
        a_.plot(x, p[o], color=INK, lw=1.5, label="Quote")
        a_.set(title=t, xlabel="Validation loads, sorted by quote", ylabel="USD/mile", ylim=(0, 12.5))
        a_.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(DEFAULT_FIGURES_DIR / "w5_05_latent_vs_mlp_intervals.png", dpi=160)
    plt.close(fig)

    print("variants", {k: round(v, 4) for k, v in variants.items()}, "->", chosen, "levels", levels)
    for split in ("train_oof", "valid"):
        for n in fits:
            for s, m in summary[split][n].items():
                i, j, p = m["interval_0.10"], m["interval_0.20"], m["point"]
                print(f"{split:9s} {n:22s} {s:17s} n={p['n']:4d} RMSE {p['rmse']:.4f} MAE {p['mae']:.4f} R2 {p['r2']:+.3f} "
                      f"bias {p['bias']:+.3f} | 90: {i['empirical_coverage']:.3f} w {i['mean_width']:.2f} Wk {i['winkler_score']:.3f}"
                      f" | 80: {j['empirical_coverage']:.3f} w {j['mean_width']:.2f}")
    print(json.dumps(summary["paired_vs"], indent=1))
    print("exp0", exp_rmse, "noise", summary["model_implied_noise_rmse_train"], "median quote", summary["latent_median_quote"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
