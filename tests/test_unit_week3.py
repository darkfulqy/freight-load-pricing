"""Unit tests for Week 3 feature engineering, CV upgrades, models, and leakage audit."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.cv import (
    extract_numeric_load_id,
    feature_drift_diagnostics,
    make_expanding_window_splits,
    paired_bootstrap_metric_diff,
)
from src.data import (
    ID_COL,
    POST_OUTCOME_COLUMNS,
    QUOTE_TIME_FEATURES,
    SEED,
    TARGET,
    TIMING_SUSPECT_COLUMNS,
    load_train,
    split_train_validation,
)
from src.feature_audit import run_week3_feature_audit
from src.feature_engineering import (
    ALL_FEATURE_GROUPS,
    SELECTED_WEEK3_GROUPS,
    EngineeredFeaturePreprocessor,
)
from src.models import (
    GradientBoostedTreesRegressor,
    HuberGradientDescentRegressor,
    TrainedModelBundle,
)
from src.train_week3 import (
    fit_w3_enriched_ridge_bundle,
    fit_w3_huber_gd_bundle,
    fit_w3_regularized_gbdt_bundle,
    run_week3_training_pipeline,
)


class TestWeek3CVUpgrades(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        df = load_train(include_post_outcome=False)
        cls.train_df, cls.valid_df = split_train_validation(df, valid_frac=0.2, seed=SEED)

    def test_extract_numeric_load_id_handles_unpadded_ids(self) -> None:
        s = pd.Series(["TR-100", "TR-9", "TR-0002", "TR-20"])
        nums = extract_numeric_load_id(s)
        np.testing.assert_array_equal(nums, np.array([100, 9, 2, 20]))
        order = np.argsort(nums, kind="mergesort")
        self.assertEqual(s.iloc[order].tolist(), ["TR-0002", "TR-9", "TR-20", "TR-100"])

    def test_extract_numeric_load_id_rejects_non_numeric(self) -> None:
        with self.assertRaises(ValueError):
            extract_numeric_load_id(pd.Series(["TR-ABC"]))

    def test_expanding_splits_numeric_order_and_gap(self) -> None:
        splits = make_expanding_window_splits(self.train_df, n_splits=5, min_train_frac=0.35, gap=10)
        self.assertEqual(len(splits), 5)
        for sp in splits:
            tr_max = sp.meta["train_numeric_id_range"][1]
            va_min = sp.meta["valid_numeric_id_range"][0]
            self.assertGreater(va_min - tr_max, 10)

    def test_feature_drift_diagnostics_audits_all_quote_features(self) -> None:
        diag = feature_drift_diagnostics(self.train_df, n_blocks=5)
        self.assertEqual(diag["n_blocks"], 5)
        audited = set(diag["numeric_drift"]) | set(diag["categorical_drift"])
        self.assertEqual(audited, set(QUOTE_TIME_FEATURES))
        self.assertGreater(diag["categorical_drift"]["equipment_type"]["dominant_share_pp_range"], 0.0)

    def test_paired_bootstrap_metric_diff_deterministic(self) -> None:
        y = np.array([2.0, 4.0, 6.0, 8.0, 3.0, 5.0])
        base = np.array([4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
        cand = np.array([2.1, 3.9, 5.8, 7.9, 3.1, 4.9])
        r1 = paired_bootstrap_metric_diff(y, base, cand, metric="rmse", n_boot=200, seed=42)
        r2 = paired_bootstrap_metric_diff(y, base, cand, metric="rmse", n_boot=200, seed=42)
        self.assertEqual(r1, r2)
        self.assertLess(r1["observed_diff"], 0.0)
        self.assertLess(r1["ci_high_95"], 0.0)
        self.assertAlmostEqual(r1["prob_candidate_better"], 1.0)


class TestEngineeredFeaturePreprocessor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        df = load_train(include_post_outcome=False)
        cls.train_df, cls.valid_df = split_train_validation(df, valid_frac=0.2, seed=SEED)
        cls.y_train = cls.train_df[TARGET].to_numpy(dtype=np.float64)

    def test_rejects_forbidden_columns(self) -> None:
        for bad in (*POST_OUTCOME_COLUMNS, *TIMING_SUSPECT_COLUMNS, TARGET, ID_COL):
            with self.assertRaises(ValueError):
                EngineeredFeaturePreprocessor(features=[*QUOTE_TIME_FEATURES, bad])

    def test_no_zero_fill_for_missing_hours_to_pickup(self) -> None:
        prep = EngineeredFeaturePreprocessor(feature_groups=SELECTED_WEEK3_GROUPS).fit(self.train_df)
        probe = self.valid_df.iloc[:4].copy()
        probe["hours_to_pickup"] = np.nan
        X = prep.transform(probe)
        names = prep.feature_names_
        for flag in ("eng__is_urgent_lt_2h", "eng__is_tight_lt_12h", "eng__is_short_lt_24h", "eng__is_spot_lt_48h"):
            np.testing.assert_array_equal(X[:, names.index(flag)], np.zeros(4))
        np.testing.assert_array_equal(X[:, names.index("hours_to_pickup__is_missing")], np.ones(4))

    def test_causal_eb_strictly_past_only(self) -> None:
        prep = EngineeredFeaturePreprocessor(feature_groups=("lane_eb_target",))
        num_ids = extract_numeric_load_id(self.train_df[ID_COL])
        order = np.argsort(num_ids, kind="mergesort")
        y_pert = self.y_train.copy()
        y_pert[order[800]] += 500.0
        eb_a, _, _ = prep._compute_causal_train_eb(self.train_df, self.y_train)
        eb_b, _, _ = prep._compute_causal_train_eb(self.train_df, y_pert)
        # Rows <= 800 (including self) must be strictly untouched
        prefix = order[:801]
        np.testing.assert_allclose(
            np.nan_to_num(eb_a[prefix]), np.nan_to_num(eb_b[prefix]), atol=0.0
        )
        # Future rows > 800 reflect the updated running sum
        self.assertGreater(float(np.nanmax(np.abs(eb_a[order[801:]] - eb_b[order[801:]]))), 0.0)

    def test_unseen_all_nan_empty_and_json_round_trip(self) -> None:
        prep = EngineeredFeaturePreprocessor(feature_groups=ALL_FEATURE_GROUPS)
        prep.fit(self.train_df, self.y_train)
        reloaded = EngineeredFeaturePreprocessor.from_dict(json.loads(json.dumps(prep.to_dict())))

        X1 = prep.transform(self.valid_df)
        X2 = reloaded.transform(self.valid_df)
        np.testing.assert_allclose(X1, X2, atol=1e-12)

        # Unseen categories & all-NaN row
        unseen = pd.DataFrame([{c: np.nan for c in QUOTE_TIME_FEATURES}])
        X_nan = reloaded.transform(unseen)
        self.assertEqual(X_nan.shape, (1, len(reloaded.feature_names_)))
        self.assertTrue(np.all(np.isfinite(X_nan)))

        # Empty frame
        empty_df = self.valid_df.iloc[:0].copy()
        X_empty = reloaded.transform(empty_df)
        self.assertEqual(X_empty.shape, (0, len(reloaded.feature_names_)))


class TestWeek3ModelsAndPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        df = load_train(include_post_outcome=False)
        cls.train_df, cls.valid_df = split_train_validation(df, valid_frac=0.2, seed=SEED)
        cls.y_train = cls.train_df[TARGET].to_numpy(dtype=np.float64)

    def test_huber_gd_convergence_and_round_trip(self) -> None:
        bundle = fit_w3_huber_gd_bundle(self.train_df)
        self.assertTrue(bundle.estimator.converged_)
        self.assertIsInstance(bundle.estimator, HuberGradientDescentRegressor)
        reloaded = TrainedModelBundle.from_dict(json.loads(json.dumps(bundle.to_dict())))
        np.testing.assert_allclose(bundle.predict(self.valid_df), reloaded.predict(self.valid_df), atol=1e-12)

    def test_gbdt_l2_leaf_reg_shrinks_leaf_magnitudes(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(size=(120, 4))
        y = 3.0 + 1.5 * X[:, 0] + rng.normal(scale=0.5, size=120)
        g_unreg = GradientBoostedTreesRegressor(n_estimators=5, max_depth=1, reg_lambda=0.0).fit(X, y)
        g_reg = GradientBoostedTreesRegressor(n_estimators=5, max_depth=1, reg_lambda=50.0).fit(X, y)
        self.assertGreater(float(np.std(g_unreg.predict(X))), float(np.std(g_reg.predict(X))))
        reloaded = GradientBoostedTreesRegressor.from_dict(json.loads(json.dumps(g_reg.to_dict())))
        np.testing.assert_allclose(g_reg.predict(X), reloaded.predict(X), atol=1e-12)

    def test_w3_champion_bundle_escalations_and_round_trip(self) -> None:
        champ = fit_w3_enriched_ridge_bundle(self.train_df)
        self.assertTrue(champ.estimator.converged_)
        self.assertLess(champ.estimator.closed_form_max_diff_, 1e-6)
        esc = champ.predict_with_escalation_flags(self.valid_df)
        self.assertEqual(int(esc["escalate_to_pricing_desk"].sum()), 7)

        gbdt_reg = fit_w3_regularized_gbdt_bundle(self.train_df)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = champ.save(Path(tmp) / "champ.json")
            p2 = gbdt_reg.save(Path(tmp) / "gbdt.json")
            np.testing.assert_allclose(TrainedModelBundle.load(p1).predict(self.valid_df), champ.predict(self.valid_df), atol=1e-12)
            np.testing.assert_allclose(TrainedModelBundle.load(p2).predict(self.valid_df), gbdt_reg.predict(self.valid_df), atol=1e-12)

    def test_end_to_end_w3_pipeline_and_7gate_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            summary = run_week3_training_pipeline(output_dir=tmp_path, save_artifacts=True)
            exp_w3 = summary["cv_expanding_window_primary"]["w3_gd_ridge_enriched"]["fold_summary"]["rmse"]["mean"]
            exp_w2 = summary["cv_expanding_window_primary"]["w2_gd_ridge"]["fold_summary"]["rmse"]["mean"]
            exp_heur = summary["cv_expanding_window_primary"]["heuristic_baseline"]["fold_summary"]["rmse"]["mean"]
            self.assertTrue(np.isfinite(exp_w3) and exp_w3 > 0.0)
            self.assertTrue(np.isfinite(exp_w2) and exp_w2 > 0.0)
            self.assertTrue(np.isfinite(exp_heur) and exp_heur > 0.0)
            for diff in summary["artifacts"]["round_trip_max_abs_diff"].values():
                self.assertEqual(diff, 0.0)

            audit = run_week3_feature_audit(
                artifact_dir=tmp_path,
                figures_dir=tmp_path / "figs",
                n_repeats=5,
                generate_plots=True,
            )
            self.assertEqual(audit["leakage_audit"]["overall_status"], "PASS")
            self.assertEqual(audit["leakage_audit"]["n_gates_passed"], 7)
            self.assertEqual(len(audit["figures"]), 4)


if __name__ == "__main__":
    unittest.main()
