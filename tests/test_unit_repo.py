"""Unit tests for Week 1 freight load pricing modules.

Covers src.data, src.checks, src.eda, and src.baseline using stdlib unittest,
numpy, and pandas only, while keeping the Week 4 holdout strictly sealed.
"""

from __future__ import annotations

import math
import os
import unittest

import numpy as np
import pandas as pd

from src import baseline, checks, eda
from src.data import (
    HoldoutSealedError,
    POST_OUTCOME_COLUMNS,
    QUOTE_TIME_FEATURES,
    TARGET,
    TIMING_SUSPECT_COLUMNS,
    load_holdout,
    load_train,
    pickup_regime,
    split_train_validation,
)


class TestDataAndChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_clean = load_train(include_post_outcome=False)
        cls.df_full = load_train(include_post_outcome=True)
        cls.train, cls.valid = split_train_validation(cls.df_clean)

    def test_holdout_remains_sealed(self) -> None:
        prev = os.environ.pop("FREIGHT_UNSEAL_HOLDOUT", None)
        try:
            with self.assertRaises(HoldoutSealedError):
                load_holdout()
        finally:
            if prev is not None:
                os.environ["FREIGHT_UNSEAL_HOLDOUT"] = prev

    def test_load_train_and_deterministic_split(self) -> None:
        self.assertEqual(self.df_clean.shape, (2400, 11))
        self.assertNotIn("finance_settlement_code", self.df_clean.columns)
        self.assertEqual(len(self.train) + len(self.valid), 2400)
        self.assertIn(len(self.train), (1920, 1921))
        self.assertIn(len(self.valid), (479, 480))
        self.assertTrue(set(self.train["load_id"]).isdisjoint(set(self.valid["load_id"])))
        regimes = pickup_regime(self.valid).value_counts().to_dict()
        self.assertEqual(regimes["urgent"], 3)
        self.assertGreaterEqual(regimes["standard"], 430)
        self.assertGreaterEqual(regimes["unknown"], 35)

    def test_checks_audit_and_edge_cases(self) -> None:
        aud = checks.audit(self.df_full)["value"]
        self.assertEqual(int(aud["rows"]), 2400)
        self.assertEqual(int(aud["rows with >= 1 missing feature"]), 1065)
        self.assertEqual(int(aud["rows with >= 1 missing quote-time feature"]), 988)
        self.assertIn(len(checks.target_outside_documented_range(self.df_full)), (23, 24))

        # Constant target edge case returns 0.0 stat and p=1.0 (never NaN / false positive)
        const_df = pd.DataFrame(
            {
                "load_weight_lbs": [np.nan, 12000.0, 24000.0, 36000.0],
                "origin_market": ["Southeast", "Midwest", np.nan, "Southeast"],
                TARGET: [4.0, 4.0, 4.0, 4.0],
            }
        )
        m_assoc = checks.missingness_association_with_target(
            const_df, ["load_weight_lbs", "origin_market"], n_perm=50, seed=0
        )
        self.assertTrue((m_assoc["value"] == 0.0).all())
        self.assertTrue((m_assoc["perm_p_value"] == 1.0).all())


class TestEdaModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train, _ = split_train_validation(load_train())

    def test_correlations_and_feature_ranking(self) -> None:
        rho = eda.spearman_rank_corr(self.train["hours_to_pickup"], self.train[TARGET])
        self.assertLess(rho, 0.0)
        self.assertTrue(-1.0 <= rho <= 1.0)

        v = eda.cramers_v(self.train["origin_market"], self.train["destination_market"])
        self.assertTrue(0.0 <= v <= 1.0)

        ranked = eda.rank_price_deviation_features(self.train, n_perm=100, seed=42)
        self.assertEqual(len(ranked), 8)
        self.assertEqual(set(ranked.index), set(QUOTE_TIME_FEATURES))
        vals = ranked["eta_squared_abs_dev"].to_numpy(dtype=float)
        self.assertTrue(np.all(np.diff(vals) <= 1e-12))


class TestHeuristicBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train, cls.valid = split_train_validation(load_train())
        cls.model = baseline.fit_baseline(cls.train)

    def test_fit_predict_and_benchmark_reproducibility(self) -> None:
        preds = baseline.predict_baseline(self.model, self.valid[QUOTE_TIME_FEATURES])
        self.assertEqual(preds.shape, (len(self.valid),))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertTrue(np.all(preds > 0.0))

        bench = baseline.run_benchmark()
        self.assertEqual(int(bench["overall"]["n"]), len(self.valid))
        self.assertLess(float(bench["overall"]["mae"]), float(bench["constant_median_reference"]["mae"]))
        self.assertLess(float(bench["overall"]["rmse"]), float(bench["constant_median_reference"]["rmse"]))
        self.assertLess(
            float(bench["slices"]["urgent"]["mae"]),
            float(bench["constant_median_slices"]["urgent"]["mae"]),
        )

    def test_evaluate_baseline_math_and_strict_threshold(self) -> None:
        ev = baseline.evaluate_baseline([2.0, 4.0, 6.0, 8.0], [3.0, 4.0, 4.0, 8.0], threshold=1.0)
        self.assertEqual(ev["n"], 4)
        self.assertAlmostEqual(ev["mae"], 0.75, places=6)
        self.assertAlmostEqual(ev["rmse"], math.sqrt(5.0 / 4.0), places=6)
        # |2-3| == 1.0 is NOT strictly > 1.0; only |6-4| == 2.0 > 1.0 (25%)
        self.assertAlmostEqual(ev["mispriced_pct"], 25.0, places=6)

    def test_leakage_rejection_and_unseen_input_safety(self) -> None:
        train_full, _ = split_train_validation(load_train(include_post_outcome=True))
        for bad_col in POST_OUTCOME_COLUMNS + TIMING_SUSPECT_COLUMNS + [TARGET]:
            with self.assertRaises(ValueError):
                baseline.fit_baseline(train_full, features=QUOTE_TIME_FEATURES + [bad_col])

        edge_df = pd.DataFrame(
            [
                {col: np.nan for col in QUOTE_TIME_FEATURES},
                {
                    "load_weight_lbs": 28000.0,
                    "lane_distance_miles": 600.0,
                    "hours_to_pickup": 0.9,
                    "origin_market": "Novel_Origin",
                    "destination_market": "Novel_Dest",
                    "equipment_type": "Novel_Trailer",
                    "day_of_week_posted": "Holiday",
                    "shipper_tier": "CustomTier",
                },
            ]
        )
        preds = baseline.predict_baseline(self.model, edge_df)
        self.assertEqual(preds.shape, (2,))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertTrue(np.all(preds > 0.0))

        esc = baseline.predict_with_escalation_flags(self.model, edge_df)
        self.assertTrue(bool(esc.iloc[0]["escalate_to_pricing_desk"]))
        self.assertTrue(bool(esc.iloc[1]["escalate_to_pricing_desk"]))


if __name__ == "__main__":
    unittest.main()
