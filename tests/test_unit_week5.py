"""Unit tests for Week 5 uncertainty intervals, robustness stress tests, and fairness audit.

Uses stdlib unittest, numpy, and pandas only, while verifying:
  - Corrected v2 training dataset MD5 (not corrupted v1)
  - Week 6 holdout remains strictly sealed (HoldoutSealedError)
  - Zero forbidden packages & AST purity across Week 5 src modules
  - Exact conformal quantile math, JSON round-trip, and extreme-OOD interval monotonicity
  - Online ACI market-spike recovery and tiered abstention policy invariants
"""

from __future__ import annotations

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (
    DATA_DIR,
    HoldoutSealedError,
    REPO_ROOT,
    SEED,
    TARGET,
    TRAIN_FILE,
    load_holdout,
    load_train,
    split_train_validation,
)
from src.evaluate_week5 import OLD_V1_TRAIN_MD5, compute_file_md5
from src.feature_audit import FORBIDDEN_PACKAGES
from src.robustness import run_fairness_disparity_audit
from src.uncertainty import (
    ConformalIntervalCalibrator,
    RISK_STRATA_ORDER,
    assign_risk_stratum,
    compute_interval_metrics,
    evaluate_abstention_policy,
    finite_sample_conformal_quantile,
    run_online_aci_simulation,
)


class TestWeek5GovernanceAndData(unittest.TestCase):
    def test_v2_dataset_confirmed_and_holdout_sealed(self) -> None:
        md5 = compute_file_md5(DATA_DIR / TRAIN_FILE)
        self.assertNotEqual(md5, OLD_V1_TRAIN_MD5)
        self.assertNotEqual(os.environ.get("FREIGHT_UNSEAL_HOLDOUT"), "week4")
        with self.assertRaises(HoldoutSealedError):
            load_holdout()

    def test_week5_modules_ast_dependency_and_holdout_purity(self) -> None:
        w5_files = [
            REPO_ROOT / "src" / "uncertainty.py",
            REPO_ROOT / "src" / "robustness.py",
            REPO_ROOT / "src" / "evaluate_week5.py",
            REPO_ROOT / "src" / "latent_rate.py",
            REPO_ROOT / "src" / "evaluate_week5_latent.py",
        ]
        for path in w5_files:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_pkg = alias.name.split(".")[0]
                        self.assertNotIn(root_pkg, FORBIDDEN_PACKAGES, f"Forbidden import {root_pkg} in {path.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_pkg = node.module.split(".")[0]
                    self.assertNotIn(root_pkg, FORBIDDEN_PACKAGES, f"Forbidden import {root_pkg} in {path.name}")
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        self.assertNotEqual(node.func.id, "load_holdout", f"Holdout call in {path.name}")
                    elif isinstance(node.func, ast.Attribute):
                        self.assertNotEqual(node.func.attr, "load_holdout", f"Holdout call in {path.name}")

    def test_week4_artifacts_preserved_and_week5_artifacts_saved_separately(self) -> None:
        # Week 4 frozen artifacts must remain present and untouched
        w4_sel = REPO_ROOT / "artifacts" / "models" / "week4_selection_summary.json"
        self.assertTrue(w4_sel.exists())
        w4_data = json.loads(w4_sel.read_text(encoding="utf-8"))
        self.assertEqual(w4_data["selection_decision"]["outcome"], "RETAINED_PARSIMONIOUS_W3_GD_RIDGE_CHAMPION")

        # Week 5 isolated artifacts must exist with v2 reversal recorded
        w5_sum = REPO_ROOT / "artifacts" / "models" / "week5" / "week5_comprehensive_summary.json"
        self.assertTrue(w5_sum.exists())
        w5_data = json.loads(w5_sum.read_text(encoding="utf-8"))
        self.assertTrue(w5_data["dataset_verification"]["confirmed_v2_corrected_data"])
        self.assertEqual(
            w5_data["v2_rerun_benchmark"]["unmodified_w4_decision"]["outcome"],
            "PROMOTED_WEEK4_ADVANCED_ARCHITECTURE",
        )
        self.assertEqual(w5_data["leakage_audit_v2"]["overall_status"], "PASS")
        self.assertIn("naive_mean", w5_data["v2_rerun_benchmark"]["models"])
        self.assertIn("naive_median", w5_data["v2_rerun_benchmark"]["models"])


class TestConformalIntervalsAndRobustness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        df = load_train()
        cls.train_df, cls.valid_df = split_train_validation(df, valid_frac=0.2, seed=SEED)

    def test_finite_sample_conformal_quantile_exact(self) -> None:
        scores = np.arange(1.0, 100.0)  # n = 99
        # ceil(0.90 * 100) = 90 -> 90th smallest value = 90.0
        q90 = finite_sample_conformal_quantile(scores, alpha=0.10)
        self.assertAlmostEqual(q90, 90.0, places=9)
        q80 = finite_sample_conformal_quantile(scores, alpha=0.20)
        self.assertAlmostEqual(q80, 80.0, places=9)

    def test_risk_stratum_never_maps_missing_hours_to_advance_or_urgent(self) -> None:
        toy = pd.DataFrame(
            [
                {"equipment_type": "Intermodal", "hours_to_pickup": 150.0},
                {"equipment_type": "Dry Van", "hours_to_pickup": np.nan},
                {"equipment_type": "Reefer", "hours_to_pickup": 24.0},
                {"equipment_type": "Flatbed", "hours_to_pickup": 72.0},
                {"equipment_type": "Step Deck", "hours_to_pickup": 140.0},
            ]
        )
        strata = assign_risk_stratum(toy)
        self.assertEqual(
            strata.tolist(),
            ["intermodal", "spot_or_missing_lt", "spot_or_missing_lt", "standard_truckload", "advance_truckload"],
        )
        for s in strata:
            self.assertIn(s, RISK_STRATA_ORDER)

    def test_mondrian_conformal_roundtrip_and_extreme_ood_monotonicity(self) -> None:
        rng = np.random.default_rng(SEED)
        y_tr = self.train_df[TARGET].to_numpy(dtype=np.float64)
        pred_tr = np.clip(y_tr + rng.normal(0.0, 1.5, size=len(y_tr)), 1.0, 10.0)

        cal = ConformalIntervalCalibrator(mode="mondrian_adaptive", alphas=(0.20, 0.10), model_name="unit_test")
        cal.fit_from_residuals(self.train_df, y_tr, pred_tr)

        pred_va = np.full(len(self.valid_df), float(np.mean(y_tr)))
        lo0, hi0, hw0 = cal.predict_interval(self.valid_df, pred_va, alpha=0.10)
        self.assertTrue(np.all(hi0 >= lo0))
        self.assertTrue(np.all(lo0 >= 0.0))
        self.assertTrue(np.all(hw0 > 0.0))

        # Extreme negative OOD prediction must NEVER yield inverted intervals (hi < lo)
        extreme_pred = np.full(len(self.valid_df), -15.0)
        lo_ood, hi_ood, _ = cal.predict_interval(self.valid_df, extreme_pred, alpha=0.10)
        self.assertTrue(np.all(lo_ood >= 0.0))
        self.assertTrue(np.all(hi_ood >= lo_ood))

        # Exact JSON save/load round-trip
        with tempfile.TemporaryDirectory() as tmp:
            p = cal.save(Path(tmp) / "cal.json")
            loaded = ConformalIntervalCalibrator.load(p)
            lo1, hi1, _ = loaded.predict_interval(self.valid_df, pred_va, alpha=0.10)
            self.assertEqual(float(np.max(np.abs(lo0 - lo1))), 0.0)
            self.assertEqual(float(np.max(np.abs(hi0 - hi1))), 0.0)

    def test_online_aci_recovers_coverage_under_market_shock(self) -> None:
        rng = np.random.default_rng(SEED)
        cal_scores = np.abs(rng.normal(0.0, 1.0, size=400))
        y_pred = np.full(400, 4.0)
        # Apply persistent +$1.80/mi shock so static 90% conformal collapses
        y_shock = y_pred + 1.80 + rng.normal(0.0, 1.0, size=400)
        scales = np.ones(400)
        res = run_online_aci_simulation(cal_scores, y_shock, y_pred, scales, alpha=0.10, gamma=0.05, window=100)
        self.assertLess(res["static_metrics"]["empirical_coverage"], 0.75)
        self.assertGreater(res["aci_late_coverage"], res["static_late_coverage"] + 0.15)
        self.assertGreaterEqual(res["aci_late_coverage"], 0.85)

    def test_abstention_policy_and_fairness_audit_smoke(self) -> None:
        y_va = self.valid_df[TARGET].to_numpy(dtype=np.float64)
        pred_va = np.full(len(y_va), float(np.mean(y_va)))
        lo = np.maximum(0.0, pred_va - 2.5)
        hi = pred_va + 2.5
        ab = evaluate_abstention_policy(self.valid_df, y_va, pred_va, lo, hi)
        tiers = ab["tiers"]
        self.assertEqual(tiers[0]["n_escalated"], 0)
        self.assertGreater(tiers[1]["n_escalated"], 0)
        self.assertGreater(tiers[2]["n_escalated"], tiers[1]["n_escalated"])

        m = compute_interval_metrics(y_va, pred_va, lo, hi, alpha=0.10)
        self.assertGreaterEqual(m["empirical_coverage"], 0.0)
        self.assertLessEqual(m["empirical_coverage"], 1.0)
        self.assertGreater(m["winkler_score"], 0.0)

        fair = run_fairness_disparity_audit(
            self.valid_df,
            pred_va,
            {"dummy_global": {"0.10": (lo, hi)}},
            train_lane_counts={},
            split_name="smoke",
            n_boot=200,
            seed=SEED,
        )
        self.assertIn("equipment_type", fair["dimensions"])
        self.assertIn("shipper_tier", fair["dimensions"])
        self.assertIn("origin_market", fair["dimensions"])


if __name__ == "__main__":
    unittest.main()
