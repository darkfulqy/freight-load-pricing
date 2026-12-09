"""Unit tests for Week 4 pure-NumPy advanced models, stacking, and governance."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.advanced_models import (
    LinearResidualGBDTRegressor,
    MLPRegressor,
    StackedEnsembleRegressor,
    project_to_simplex,
)
from src.data import QUOTE_TIME_FEATURES, REPO_ROOT, SEED, TARGET, load_train, split_train_validation
from src.feature_audit import run_leakage_audit
from src.feature_engineering import SELECTED_WEEK3_GROUPS, EngineeredFeaturePreprocessor
from src.models import (
    GradientBoostedTreesRegressor,
    TrainedModelBundle,
)


class TestMLPRegressor(unittest.TestCase):
    def test_finite_difference_gradient_check_all_modes(self) -> None:
        rng = np.random.default_rng(123)
        X = rng.normal(0.0, 1.0, size=(10, 5))
        y = rng.normal(4.0, 1.5, size=10)
        eps = 1e-6

        for act in ("silu", "tanh"):
            for loss in ("mse", "huber"):
                for use_skip in (False, True):
                    mlp = MLPRegressor(
                        hidden_dims=(4, 3),
                        activation=act,
                        loss=loss,
                        dropout=0.0,
                        use_skip=use_skip,
                        seed=11,
                    )
                    mlp._init_params(5, float(np.mean(y)), np.random.default_rng(11))
                    if use_skip:
                        mlp.skip_weights_ = rng.normal(0.0, 0.25, size=5)
                    _, gW, gb, gskip = mlp._loss_and_grads(X, y, training=False)

                    max_err = 0.0
                    for l_idx, W in enumerate(mlp.weights_):
                        for i in range(W.shape[0]):
                            for j in range(W.shape[1]):
                                orig = W[i, j]
                                W[i, j] = orig + eps
                                lp, *_ = mlp._loss_and_grads(X, y, training=False)
                                W[i, j] = orig - eps
                                lm, *_ = mlp._loss_and_grads(X, y, training=False)
                                W[i, j] = orig
                                max_err = max(max_err, abs((lp - lm) / (2.0 * eps) - gW[l_idx][i, j]))
                    for l_idx, b in enumerate(mlp.biases_):
                        for i in range(b.shape[0]):
                            orig = b[i]
                            b[i] = orig + eps
                            lp, *_ = mlp._loss_and_grads(X, y, training=False)
                            b[i] = orig - eps
                            lm, *_ = mlp._loss_and_grads(X, y, training=False)
                            b[i] = orig
                            max_err = max(max_err, abs((lp - lm) / (2.0 * eps) - gb[l_idx][i]))
                    if use_skip and mlp.skip_weights_ is not None and gskip is not None:
                        for i in range(len(mlp.skip_weights_)):
                            orig = mlp.skip_weights_[i]
                            mlp.skip_weights_[i] = orig + eps
                            lp, *_ = mlp._loss_and_grads(X, y, training=False)
                            mlp.skip_weights_[i] = orig - eps
                            lm, *_ = mlp._loss_and_grads(X, y, training=False)
                            mlp.skip_weights_[i] = orig
                            max_err = max(max_err, abs((lp - lm) / (2.0 * eps) - gskip[i]))

                    self.assertLess(max_err, 1e-7, msg=f"Grad check failed for {act}/{loss}/skip={use_skip}")

    def test_nonlinear_signal_learning_determinism_and_round_trip(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.normal(0.0, 1.0, size=(240, 4))
        y = 3.0 + np.sin(X[:, 0]) + 0.6 * (X[:, 1] ** 2) - 0.5 * X[:, 2] + rng.normal(0.0, 0.1, size=240)

        m1 = MLPRegressor(
            hidden_dims=(16, 8),
            activation="silu",
            learning_rate=0.01,
            weight_decay=0.01,
            dropout=0.1,
            max_epochs=80,
            early_stopping_patience=15,
            val_fraction=0.15,
            use_skip=True,
            seed=SEED,
        ).fit(X, y)
        m2 = MLPRegressor(
            hidden_dims=(16, 8),
            activation="silu",
            learning_rate=0.01,
            weight_decay=0.01,
            dropout=0.1,
            max_epochs=80,
            early_stopping_patience=15,
            val_fraction=0.15,
            use_skip=True,
            seed=SEED,
        ).fit(X, y)

        p1 = m1.predict(X)
        p2 = m2.predict(X)
        np.testing.assert_allclose(p1, p2, atol=1e-12)
        rmse = float(np.sqrt(np.mean((y - p1) ** 2)))
        const_rmse = float(np.std(y))
        self.assertLess(rmse, 0.5 * const_rmse)
        self.assertEqual(len(m1.predict(np.empty((0, 4)))), 0)

        # JSON round trip
        reloaded = MLPRegressor.from_dict(json.loads(json.dumps(m1.to_dict())))
        np.testing.assert_allclose(p1, reloaded.predict(X), atol=1e-12)
        self.assertEqual(reloaded.n_params_, m1.n_params_)


class TestStochasticGBDTAndHybrid(unittest.TestCase):
    def test_colsample_breaks_dominant_feature_collapse(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 1.0, size=(300, 10))
        y = 4.0 - 1.2 * X[:, 0] + 0.35 * X[:, 1] + 0.30 * X[:, 2] + rng.normal(0.0, 0.4, size=300)

        collapsed = GradientBoostedTreesRegressor(
            n_estimators=10,
            learning_rate=0.03,
            max_depth=1,
            min_samples_leaf=20,
            reg_lambda=20.0,
            subsample=1.0,
            colsample_bytree=1.0,
        ).fit(X, y)
        diversified = GradientBoostedTreesRegressor(
            n_estimators=25,
            learning_rate=0.03,
            max_depth=1,
            min_samples_leaf=20,
            reg_lambda=20.0,
            subsample=0.8,
            colsample_bytree=0.4,
            random_state=42,
        ).fit(X, y)

        d_col = collapsed.split_diagnostics()
        d_div = diversified.split_diagnostics()
        self.assertGreater(d_div["distinct_split_features"], d_col["distinct_split_features"])
        self.assertLess(d_div["top1_split_share"], d_col["top1_split_share"])

        # Serialization round trip
        reloaded = GradientBoostedTreesRegressor.from_dict(json.loads(json.dumps(diversified.to_dict())))
        np.testing.assert_allclose(diversified.predict(X), reloaded.predict(X), atol=1e-12)
        self.assertEqual(reloaded.split_diagnostics()["distinct_split_features"], d_div["distinct_split_features"])

    def test_linear_residual_gbdt_hybrid_and_bundle_round_trip(self) -> None:
        rng = np.random.default_rng(99)
        X = rng.normal(0.0, 1.0, size=(250, 6))
        y = 3.5 + 0.8 * X[:, 0] + 0.9 * (X[:, 1] > 0.5).astype(float) + rng.normal(0.0, 0.25, size=250)

        hyb = LinearResidualGBDTRegressor(
            ridge_params={"l2_reg": 1.0, "learning_rate": 0.05, "max_iter": 1000, "tol": 1e-8},
            gbdt_params={
                "n_estimators": 20,
                "learning_rate": 0.05,
                "max_depth": 2,
                "min_samples_split": 20,
                "min_samples_leaf": 10,
                "reg_lambda": 5.0,
                "subsample": 0.8,
                "colsample_bytree": 0.6,
                "random_state": 42,
            },
        ).fit(X, y)
        self.assertLess(hyb.stage2_train_rmse_, hyb.stage1_train_rmse_)
        reloaded = LinearResidualGBDTRegressor.from_dict(json.loads(json.dumps(hyb.to_dict())))
        np.testing.assert_allclose(hyb.predict(X), reloaded.predict(X), atol=1e-12)
        self.assertGreater(hyb.split_diagnostics()["total_splits"], 0)


class TestStackedEnsemble(unittest.TestCase):
    def test_simplex_projection_exact_properties(self) -> None:
        for vec in [
            np.array([-2.0, 0.5, 1.2, 0.1]),
            np.array([0.25, 0.25, 0.25, 0.25]),
            np.array([10.0, -5.0, 0.0]),
        ]:
            w = project_to_simplex(vec)
            self.assertTrue(np.all(w >= -1e-12))
            self.assertAlmostEqual(float(np.sum(w)), 1.0, places=10)
            np.testing.assert_allclose(project_to_simplex(w), w, atol=1e-10)

    def test_stacked_ensemble_modes_disagreement_and_round_trip(self) -> None:
        rng = np.random.default_rng(2026)
        X = rng.normal(0.0, 1.0, size=(220, 8))
        y = 4.2 + 0.7 * X[:, 0] - 0.5 * X[:, 1] + 0.3 * np.tanh(X[:, 2]) + rng.normal(0.0, 0.5, size=220)

        specs = [
            {"name": "ridge", "model_type": "gd_ridge", "params": {"l2_reg": 2.0, "max_iter": 1000}},
            {"name": "huber", "model_type": "huber_gd", "params": {"delta": 1.5, "l2_reg": 2.0, "max_iter": 1000}},
            {
                "name": "gbdt",
                "model_type": "gbdt",
                "params": {"n_estimators": 10, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 15, "reg_lambda": 10.0, "colsample_bytree": 0.6, "random_state": 42},
            },
            {
                "name": "mlp",
                "model_type": "mlp",
                "params": {"hidden_dims": [8], "activation": "silu", "max_epochs": 30, "weight_decay": 0.1, "dropout": 0.0, "val_fraction": 0.15, "seed": 42},
            },
        ]

        for mode, l2 in [("convex_simplex", 0.5), ("ridge", 10.0)]:
            stack = StackedEnsembleRegressor(base_specs=specs, meta_mode=mode, meta_l2=l2, n_inner_splits=3).fit(X, y)
            preds, disagree = stack.predict_with_disagreement(X)
            self.assertEqual(preds.shape, (220,))
            self.assertEqual(disagree.shape, (220,))
            self.assertTrue(np.all(disagree >= 0.0))
            if mode == "convex_simplex":
                self.assertTrue(np.all(stack.meta_weights_ >= -1e-12))
                self.assertAlmostEqual(float(np.sum(stack.meta_weights_)), 1.0, places=8)
                self.assertAlmostEqual(stack.meta_intercept_, 0.0, places=10)
            self.assertEqual(len(stack.oof_pred_corr_), 4)

            reloaded = StackedEnsembleRegressor.from_dict(json.loads(json.dumps(stack.to_dict())))
            np.testing.assert_allclose(preds, reloaded.predict(X), atol=1e-12)


class TestWeek4BundlesAndGovernance(unittest.TestCase):
    def test_saved_week4_bundles_unseen_inputs_and_escalations(self) -> None:
        df = load_train()
        _, valid_df = split_train_validation(df, valid_frac=0.2, seed=SEED)
        models_dir = REPO_ROOT / "artifacts" / "models"

        # Stress row: all-NaN + unseen categories (on-call 3am contract)
        stress_df = pd.DataFrame(
            [
                {c: np.nan for c in QUOTE_TIME_FEATURES},
                {
                    "load_weight_lbs": 42000.0,
                    "lane_distance_miles": 850.0,
                    "hours_to_pickup": 0.5,
                    "origin_market": "UNSEEN_MARS",
                    "destination_market": "UNSEEN_MOON",
                    "equipment_type": "Rocket",
                    "day_of_week_posted": "Funday",
                    "shipper_tier": "Platinum_99",
                },
            ]
        )

        for fname in (
            "w4_gbdt_tuned_v1.json",
            "w4_mlp_tuned_v1.json",
            "w4_ridge_gbdt_hybrid_v1.json",
            "w4_stacked_ensemble_v1.json",
        ):
            fpath = models_dir / fname
            self.assertTrue(fpath.exists(), msg=f"Missing Week 4 model artifact: {fpath}")
            bundle = TrainedModelBundle.load(fpath)
            preds = bundle.predict(valid_df)
            self.assertEqual(len(preds), len(valid_df))
            self.assertTrue(np.all(np.isfinite(preds)))

            # Round-trip save & reload through temporary file
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir) / fname
                bundle.save(tmp_path)
                reloaded = TrainedModelBundle.load(tmp_path)
                np.testing.assert_allclose(preds, reloaded.predict(valid_df), atol=1e-12)

            # Stress inputs must never raise and must trigger escalation
            esc = bundle.predict_with_escalation_flags(stress_df)
            self.assertTrue(np.all(np.isfinite(esc["predicted_rate_usd_per_mile"].to_numpy())))
            self.assertTrue(bool(esc["escalate_to_pricing_desk"].iloc[0]))
            self.assertTrue(bool(esc["escalate_to_pricing_desk"].iloc[1]))

    def test_7gate_leakage_audit_still_passes_with_week4_modules(self) -> None:
        df = load_train()
        train_df, valid_df = split_train_validation(df, valid_frac=0.2, seed=SEED)
        models_dir = REPO_ROOT / "artifacts" / "models"
        champ = TrainedModelBundle.load(models_dir / "w3_gd_ridge_enriched_v1.json")
        w4_sel = json.loads((models_dir / "week4_selection_summary.json").read_text(encoding="utf-8"))
        w3_exp = w4_sel["models"]["w3_gd_ridge_enriched"]["expanding_cv_gap0"]
        audit = run_leakage_audit(
            train_df,
            valid_df,
            champion_bundle=champ,
            clean_exp_rmse=float(w3_exp["rmse_mean"]),
            clean_exp_r2=float(w3_exp["r2_mean"]),
        )
        self.assertEqual(audit["overall_status"], "PASS", msg=f"Leakage audit failed: {audit}")
        self.assertEqual(audit["n_gates_passed"], 7)


if __name__ == "__main__":
    unittest.main()
