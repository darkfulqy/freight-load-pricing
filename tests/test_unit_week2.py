"""Unit tests for Week 2 preprocessing, CV, gradient-descent models, training, and error analysis."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.cv import (
    compute_regression_metrics,
    evaluate_cv,
    load_id_stationarity_diagnostics,
    make_expanding_window_splits,
    make_stratified_folds,
)
from src.data import ID_COL, QUOTE_TIME_FEATURES, SEED, TARGET, load_train, split_train_validation
from src.error_analysis import run_error_analysis
from src.features import QuoteFeaturePreprocessor
from src.models import (
    GradientBoostedTreesRegressor,
    GradientDescentRidgeRegressor,
    TrainedModelBundle,
)
from src.train import fit_gbdt_bundle, fit_gd_ridge_bundle, run_training_pipeline


class TestQuoteFeaturePreprocessor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        df = load_train(include_post_outcome=False)
        cls.train_df, cls.valid_df = split_train_validation(df, seed=SEED)

    def test_rejects_leakage_and_timing_suspect_columns(self) -> None:
        for bad_col in ("finance_settlement_code", "carrier_bids_received", TARGET, ID_COL):
            with self.assertRaises(ValueError):
                QuoteFeaturePreprocessor(features=(*QUOTE_TIME_FEATURES, bad_col))

    def test_never_zero_fills_missing_hours_to_pickup(self) -> None:
        prep = QuoteFeaturePreprocessor(standardize_numeric=False, add_missing_indicators=True)
        prep.fit(self.train_df)
        probe = pd.DataFrame([{c: np.nan for c in QUOTE_TIME_FEATURES}])
        X = prep.transform(probe)
        h_idx = prep.feature_names_.index("hours_to_pickup")
        m_idx = prep.feature_names_.index("hours_to_pickup__is_missing")
        self.assertAlmostEqual(X[0, h_idx], prep.numeric_medians_["hours_to_pickup"], places=9)
        self.assertGreater(X[0, h_idx], 2.0)
        self.assertEqual(X[0, m_idx], 1.0)

    def test_handles_unseen_categories_empty_and_all_nan_without_mutating(self) -> None:
        prep = QuoteFeaturePreprocessor().fit(self.train_df)
        edge = pd.DataFrame([
            {
                "load_weight_lbs": 20000.0,
                "lane_distance_miles": 1200.0,
                "hours_to_pickup": 10.0,
                "origin_market": "Mars_Hub",
                "destination_market": "Lunar_Port",
                "equipment_type": "Hovercraft",
                "day_of_week_posted": "Funday",
                "shipper_tier": "Galactic",
            },
            {c: np.nan for c in QUOTE_TIME_FEATURES},
        ])
        snapshot = edge.copy(deep=True)
        X_edge = prep.transform(edge)
        self.assertEqual(X_edge.shape, (2, len(prep.feature_names_)))
        self.assertTrue(np.all(np.isfinite(X_edge)))
        pd.testing.assert_frame_equal(edge, snapshot)

        X_empty = prep.transform(edge.iloc[:0])
        self.assertEqual(X_empty.shape, (0, len(prep.feature_names_)))

    def test_preprocessor_json_roundtrip(self) -> None:
        prep = QuoteFeaturePreprocessor().fit(self.train_df)
        reloaded = QuoteFeaturePreprocessor.from_dict(prep.to_dict())
        np.testing.assert_allclose(prep.transform(self.valid_df), reloaded.transform(self.valid_df), atol=1e-12)


class TestDualTrackCV(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        df = load_train(include_post_outcome=False)
        cls.train_df, _ = split_train_validation(df, seed=SEED)

    def test_stratified_folds_cover_all_rows_and_preserve_urgent_balance(self) -> None:
        splits = make_stratified_folds(self.train_df, n_splits=5, seed=SEED)
        self.assertEqual(len(splits), 5)
        seen_valid: list[int] = []
        for sp in splits:
            self.assertEqual(len(set(sp.train_idx) & set(sp.valid_idx)), 0)
            self.assertEqual(len(sp.train_idx) + len(sp.valid_idx), len(self.train_df))
            self.assertGreaterEqual(sp.meta["valid_urgent"], 2)
            seen_valid.extend(sp.valid_idx.tolist())
        self.assertEqual(sorted(seen_valid), list(range(len(self.train_df))))

    def test_expanding_window_is_strictly_chronological_by_load_id(self) -> None:
        splits = make_expanding_window_splits(self.train_df, n_splits=5, min_train_frac=0.35, gap=10)
        self.assertEqual(len(splits), 5)
        prev_train_len = 0
        for sp in splits:
            self.assertEqual(len(set(sp.train_idx) & set(sp.valid_idx)), 0)
            self.assertGreater(len(sp.train_idx), prev_train_len)
            prev_train_len = len(sp.train_idx)
            max_tr_id = str(self.train_df.iloc[sp.train_idx][ID_COL].max())
            min_va_id = str(self.train_df.iloc[sp.valid_idx][ID_COL].min())
            self.assertLess(max_tr_id, min_va_id)

    def test_stationarity_diagnostics_and_metrics(self) -> None:
        stat = load_id_stationarity_diagnostics(self.train_df)
        self.assertEqual(stat["n_train"], len(self.train_df))
        self.assertLess(stat["max_abs_acf"], stat["bartlett_95_band"])
        m = compute_regression_metrics(np.array([2.0, 4.0, 6.0]), np.array([2.0, 5.0, 5.0]), threshold=0.5)
        self.assertAlmostEqual(m["mae"], 2.0 / 3.0, places=9)
        self.assertAlmostEqual(m["bias"], 0.0, places=9)
        self.assertAlmostEqual(m["mispriced_pct"], 200.0 / 3.0, places=9)


class TestGradientDescentModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        df = load_train(include_post_outcome=False)
        cls.train_df, cls.valid_df = split_train_validation(df, seed=SEED)

    def test_gd_ridge_converges_to_closed_form_optimum(self) -> None:
        bundle = fit_gd_ridge_bundle(self.train_df)
        est = bundle.estimator
        assert isinstance(est, GradientDescentRidgeRegressor)
        self.assertTrue(est.converged_)
        self.assertLess(est.closed_form_max_diff_, 1e-6)
        self.assertLess(est.loss_history_[-1], est.loss_history_[0])
        self.assertEqual(len(est.history_iters_), len(est.loss_history_))

    def test_gbdt_functional_gd_reduces_train_mse_monotonically(self) -> None:
        bundle = fit_gbdt_bundle(self.train_df, params={"n_estimators": 20, "learning_rate": 0.1, "max_depth": 3})
        est = bundle.estimator
        assert isinstance(est, GradientBoostedTreesRegressor)
        diffs = np.diff(est.train_mse_history_)
        self.assertTrue(np.all(diffs <= 1e-12))
        self.assertAlmostEqual(float(np.sum(est.feature_importances_)), 1.0, places=9)

    def test_artifact_save_load_parity_and_escalation(self) -> None:
        ridge = fit_gd_ridge_bundle(self.train_df)
        gbdt = fit_gbdt_bundle(self.train_df, params={"n_estimators": 10})
        with tempfile.TemporaryDirectory() as tmp:
            rp = ridge.save(Path(tmp) / "ridge.json")
            gp = gbdt.save(Path(tmp) / "gbdt.json")
            r2 = TrainedModelBundle.load(rp)
            g2 = TrainedModelBundle.load(gp)
            np.testing.assert_allclose(ridge.predict(self.valid_df), r2.predict(self.valid_df), atol=1e-12)
            np.testing.assert_allclose(gbdt.predict(self.valid_df), g2.predict(self.valid_df), atol=1e-12)

            # History iteration indices survive roundtrip without collapsing
            r2_diag = r2.estimator.to_dict()["diagnostics"]
            self.assertEqual(r2_diag["sampled_iters"][-1], r2_diag["n_iter"])

            esc = r2.predict_with_escalation_flags(self.valid_df)
            self.assertEqual(int(esc["escalate_to_pricing_desk"].sum()), 7)

    def test_end_to_end_pipeline_and_error_analysis_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "models"
            fig_dir = Path(tmp) / "figs"
            report = run_training_pipeline(output_dir=out_dir, save_artifacts=True)
            # Both GD models produce finite validation errors better than naive target std
            target_std = float(np.std(self.valid_df[TARGET].to_numpy(dtype=np.float64)))
            self.assertLess(report["valid_metrics"]["gd_ridge"]["rmse"], target_std)
            self.assertLess(report["valid_metrics"]["gbdt"]["rmse"], target_std)
            self.assertEqual(report["artifacts"]["roundtrip_max_abs_diff"]["gd_ridge"], 0.0)
            self.assertEqual(report["artifacts"]["roundtrip_max_abs_diff"]["gbdt"], 0.0)

            err = run_error_analysis(artifact_dir=out_dir, figures_dir=fig_dir, generate_plots=True)
            self.assertEqual(err["n_valid"], len(self.valid_df))
            self.assertEqual(len(err["figure_paths"]), 4)
            for p in err["figure_paths"].values():
                self.assertTrue(Path(p).is_file())


if __name__ == "__main__":
    unittest.main()
