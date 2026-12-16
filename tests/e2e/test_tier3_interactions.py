"""Tier 3 E2E Cross-Feature Combination Tests (16 tests across Features 1-12).

Opaque-box interaction tests derived from Explorer 1 design and PROJECT.md contracts.
"""

from __future__ import annotations

import ast
import inspect
import math
import re
import unittest

import numpy as np
import pandas as pd

from tests.e2e import _helpers as h


class TestTier3Interactions(unittest.TestCase):
    """16 cross-feature interaction tests (T3-01 through T3-16)."""

    def test_f1_f3_problem_framing_and_timing_classification(self) -> None:
        from src.data import POST_OUTCOME_COLUMNS, QUOTE_TIME_FEATURES, TIMING_SUSPECT_COLUMNS

        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertRegex(text, r"(?i)\bsupervised\b")
        self.assertRegex(text, r"(?i)\bregression\b")
        self.assertIn("agreed_rate_per_mile", text)
        self.assertRegex(text, r"(?i)(USD|\$|dollars?)\s*(/|per)\s*mile")
        for col in QUOTE_TIME_FEATURES + TIMING_SUSPECT_COLUMNS + POST_OUTCOME_COLUMNS + ["load_id"]:
            self.assertIn(col, text, f"Missing column {col} in problem framing / timing table")
        self.assertRegex(text, r"(?is)finance_settlement_code.{0,220}(post[-\s]?outcome|leak|exclud)")
        self.assertRegex(text, r"(?is)carrier_bids_received.{0,220}(suspect|post[-\s]?posting|exclud)")

    def test_f2_f4_target_range_anomalies_reconcile_with_audit(self) -> None:
        from src.checks import audit, target_outside_documented_range

        df = h.cached_train_df(include_post_outcome=True)
        out = target_outside_documented_range(df)
        a = audit(df)["value"]
        below = int((out["agreed_rate_per_mile"] < 1.05).sum())
        above = int((out["agreed_rate_per_mile"] > 9.8).sum())
        self.assertEqual(below, int(a["target below documented min 1.05"]))
        self.assertEqual(above, int(a["target above documented max 9.8"]))
        self.assertEqual(below + above, len(out))
        self.assertEqual(len(out), h.dataset_facts().n_out_of_range)

        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertIn("24", text)
        self.assertIn("1.05", text)
        self.assertIn("10.14", text)
        self.assertRegex(text, r"(?i)(not\s+clip|unclipped|do\s+not\s+clip|retain|kept)")

    def test_f2_f9_target_distribution_and_strata_preserved_in_split(self) -> None:
        from src.data import TARGET, pickup_regime

        train, valid = h.cached_splits()
        facts = h.dataset_facts()
        self.assertEqual(len(train), facts.n_train)
        self.assertEqual(len(valid), facts.n_valid)
        self.assertTrue(set(train["load_id"]).isdisjoint(set(valid["load_id"])))
        self.assertEqual(len(set(train["load_id"]) | set(valid["load_id"])), 2400)

        self.assertAlmostEqual(float(train[TARGET].mean()), float(valid[TARGET].mean()), delta=0.05)
        self.assertAlmostEqual(float(train[TARGET].std()), float(valid[TARGET].std()), delta=0.05)
        self.assertEqual(int((pickup_regime(train) == "urgent").sum()), 12)
        self.assertEqual(int((pickup_regime(valid) == "urgent").sum()), 3)
        self.assertEqual(int((pickup_regime(train) == "unknown").sum()), facts.train_regimes["unknown"])
        self.assertEqual(int((pickup_regime(valid) == "unknown").sum()), facts.valid_regimes["unknown"])
        self.assertGreater(int((train[TARGET] > 9.8).sum()), 0)
        self.assertGreater(int((valid[TARGET] > 9.8).sum()), 0)

    def test_f3_f4_missingness_scope_9_vs_8_features_clarified(self) -> None:
        from src.checks import FEATURES, audit, missingness
        from src.data import QUOTE_TIME_FEATURES

        df = h.cached_train_df(include_post_outcome=True)
        a = audit(df)["value"]
        m = missingness(df)
        n_missing_9 = int(df[FEATURES].isna().any(axis=1).sum())
        n_missing_8 = int(df[QUOTE_TIME_FEATURES].isna().any(axis=1).sum())
        self.assertEqual(n_missing_9, int(a["rows with >= 1 missing feature"]))
        self.assertEqual(n_missing_9, 1065)
        self.assertEqual(n_missing_8, 988)
        self.assertAlmostEqual(float(m.loc["finance_settlement_code", "pct_missing"]), 11.04, places=2)

        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertIn("11.04", text)
        self.assertIn("6.08", text)
        self.assertIn("8.04", text)
        self.assertRegex(text, r"(1,065|1065)")
        self.assertRegex(text, r"(988|41\.2|41\.17)")
        self.assertRegex(text, r"(?i)not\s+zero")

    def test_f3_f5_leakage_eta_squared_reconciled_in_report(self) -> None:
        from src.checks import association_with_target
        from src.data import POST_OUTCOME_COLUMNS, split_train_validation

        train_full, _ = split_train_validation(h.cached_train_df(include_post_outcome=True))
        assoc = association_with_target(train_full, POST_OUTCOME_COLUMNS)
        eta2 = float(assoc.loc["finance_settlement_code", "value"])
        pval = float(assoc.loc["finance_settlement_code", "perm_p_value"])
        self.assertAlmostEqual(eta2, h.dataset_facts().settlement_eta2, places=4)
        self.assertLessEqual(pval, 0.001)

        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertIn("finance_settlement_code", text)
        self.assertRegex(text, r"(0\.5795|0\.58\b|57\.95%|58%)")

    def test_f3_f10_leak_and_suspect_columns_rejected_or_ignored_by_baseline(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import fit_baseline, predict_baseline
        from src.data import (
            POST_OUTCOME_COLUMNS,
            QUOTE_TIME_FEATURES,
            TARGET,
            TIMING_SUSPECT_COLUMNS,
            split_train_validation,
        )

        train, valid = h.cached_splits()
        model = fit_baseline(train)
        base_preds = predict_baseline(model, valid)

        # (a) Perturbing carrier_bids_received must yield identical predictions
        for bad_val in (0.0, 9999.0, np.nan):
            valid_mut = valid.copy()
            valid_mut["carrier_bids_received"] = bad_val
            np.testing.assert_array_equal(base_preds, predict_baseline(model, valid_mut))

        # (b) Injecting finance_settlement_code or perturbed TARGET must either raise ValueError or yield identical predictions
        train_full, valid_full = split_train_validation(h.cached_train_df(include_post_outcome=True))
        for pname in ("features", "feature_cols"):
            if pname in inspect.signature(fit_baseline).parameters:
                for bad in POST_OUTCOME_COLUMNS + TIMING_SUSPECT_COLUMNS + [TARGET]:
                    with self.assertRaises(ValueError):
                        fit_baseline(train_full, **{pname: QUOTE_TIME_FEATURES + [bad]})
        try:
            m_post = fit_baseline(train_full)
            p_post = predict_baseline(m_post, valid_full)
            np.testing.assert_allclose(base_preds, p_post, atol=1e-12)
        except ValueError:
            pass

        valid_target_mut = valid.copy()
        valid_target_mut[TARGET] = 999.0
        try:
            p_tmut = predict_baseline(model, valid_target_mut)
            np.testing.assert_allclose(base_preds, p_tmut, atol=1e-12)
        except ValueError:
            pass

        # (c) Verify fitting strictly on QUOTE_TIME_FEATURES + [TARGET] matches fitting on full train
        m_qt = fit_baseline(train[QUOTE_TIME_FEATURES + [TARGET]])
        p_qt = predict_baseline(m_qt, valid[QUOTE_TIME_FEATURES])
        np.testing.assert_allclose(base_preds, p_qt, atol=1e-12)

    def test_f4_f10_missingness_sparse_lanes_and_distance_jitter_in_baseline(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import fit_baseline, predict_baseline
        from src.data import QUOTE_TIME_FEATURES

        train, _ = h.cached_splits()
        model = fit_baseline(train)

        edge_rows = [
            {col: np.nan for col in QUOTE_TIME_FEATURES},
            {
                "load_weight_lbs": 30000.0,
                "lane_distance_miles": 1100.0,
                "hours_to_pickup": 24.0,
                "origin_market": "Texas Gulf",
                "destination_market": "Mountain West",
                "equipment_type": "Reefer",
                "day_of_week_posted": "Monday",
                "shipper_tier": "Enterprise",
            },
            {
                "load_weight_lbs": 30000.0,
                "lane_distance_miles": 1100.0,
                "hours_to_pickup": 24.0,
                "origin_market": "Northeast",
                "destination_market": "Midwest",
                "equipment_type": "Dry Van",
                "day_of_week_posted": "Tuesday",
                "shipper_tier": "Mid-Market",
            },
            {
                "load_weight_lbs": 22000.0,
                "lane_distance_miles": 500.0,
                "hours_to_pickup": 1.2,
                "origin_market": "Unknown_Zone",
                "destination_market": "Mars_Hub",
                "equipment_type": "HyperVan",
                "day_of_week_posted": "Funday",
                "shipper_tier": "Titanium",
            },
            {
                "load_weight_lbs": 28000.0,
                "lane_distance_miles": 500.0,
                "hours_to_pickup": 12.0,
                "origin_market": "Southeast",
                "destination_market": "Southeast",
                "equipment_type": "Reefer",
                "day_of_week_posted": "Monday",
                "shipper_tier": "Enterprise",
            },
            {
                "load_weight_lbs": 28000.0,
                "lane_distance_miles": 520.0,
                "hours_to_pickup": 12.0,
                "origin_market": "Southeast",
                "destination_market": "Southeast",
                "equipment_type": "Reefer",
                "day_of_week_posted": "Monday",
                "shipper_tier": "Enterprise",
            },
        ]
        preds = predict_baseline(model, pd.DataFrame(edge_rows))
        self.assertEqual(preds.shape, (6,))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertTrue(np.all(preds > 0.0))

    def test_f6_f7_notebook_plotstyle_correlations_and_train_only_discipline(self) -> None:
        nb = h.read_notebook_json()
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        all_code = "\n".join(h.cell_source_text(c) for c in code_cells)
        self.assertIn("apply_style", all_code)
        self.assertIn("src.plotstyle", all_code)
        self.assertIn("split_train_validation", all_code)
        self.assertGreaterEqual(len(h.notebook_png_outputs(nb)), 3)
        tree = ast.parse(h.strip_notebook_magics(all_code))
        self.assertEqual(h.imported_top_modules(tree) & h.FORBIDDEN_PACKAGES, set())

    def test_f7_f8_ranked_deviation_features_consistent_between_eda_and_notebook(self) -> None:
        h.ensure_project_on_syspath()
        from src.data import QUOTE_TIME_FEATURES
        from src.eda import cramers_v, rank_price_deviation_features, spearman_rank_corr

        train, _ = h.cached_splits()
        ranking = rank_price_deviation_features(train)
        self.assertEqual(len(ranking), 8)
        ranked_names = h.extract_feature_names_from_ranking(ranking)
        self.assertEqual(set(ranked_names), set(QUOTE_TIME_FEATURES))
        self.assertNotIn("finance_settlement_code", ranked_names)

        primary = h.extract_primary_ranking_series(ranking).to_numpy(dtype=float)
        self.assertTrue(np.all(np.diff(primary) <= 1e-12))

        rho = float(spearman_rank_corr(train["hours_to_pickup"], train["agreed_rate_per_mile"]))
        v = float(cramers_v(train["origin_market"], train["equipment_type"]))
        self.assertTrue(math.isfinite(rho) if not np.isnan(rho) else False)
        self.assertTrue(0.0 <= v <= 1.0)

        nb = h.read_notebook_json()
        nb_text = "\n".join(h.cell_source_text(c) + "\n" + h.cell_output_text(c) for c in nb["cells"])
        self.assertIn(ranked_names[0], nb_text)

    def test_f8_f10_baseline_strictly_quote_time_and_train_only(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import fit_baseline, predict_baseline
        from src.data import QUOTE_TIME_FEATURES, TARGET

        train, valid = h.cached_splits()
        m_full = fit_baseline(train)
        m_qt = fit_baseline(train[QUOTE_TIME_FEATURES + [TARGET]])
        p_full = predict_baseline(m_full, valid[QUOTE_TIME_FEATURES])
        p_qt = predict_baseline(m_qt, valid[QUOTE_TIME_FEATURES])
        np.testing.assert_allclose(p_full, p_qt, atol=1e-12)

    def test_f9_f10_split_and_baseline_determinism_under_row_shuffling(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import evaluate_baseline, fit_baseline, predict_baseline
        from src.data import QUOTE_TIME_FEATURES, TARGET, split_train_validation

        df = h.cached_train_df()
        t_ref, v_ref = split_train_validation(df)
        p_ref = predict_baseline(fit_baseline(t_ref), v_ref[QUOTE_TIME_FEATURES])
        m_ref = evaluate_baseline(v_ref[TARGET].to_numpy(), p_ref)

        df_shuf = df.sample(frac=1.0, random_state=99).reset_index(drop=True)
        t_shuf, v_shuf = split_train_validation(df_shuf)
        p_shuf = predict_baseline(fit_baseline(t_shuf), v_shuf[QUOTE_TIME_FEATURES])
        m_shuf = evaluate_baseline(v_shuf[TARGET].to_numpy(), p_shuf)

        np.testing.assert_allclose(p_ref, p_shuf, atol=1e-12)
        self.assertEqual(m_ref, m_shuf)

    def test_f10_f11_cli_api_metrics_reconcile_with_scorecard(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import MISPRICING_THRESHOLD_USD_PER_MILE, run_benchmark

        bench = run_benchmark()
        overall = h.extract_overall_metrics(bench)
        self.assertEqual(int(overall["n"]), h.dataset_facts().n_valid)

        rc, stdout, stderr = h.cached_baseline_cli()
        self.assertEqual(rc, 0, f"CLI failed:\n{stderr}")
        self.assertRegex(stdout, r"(?i)(usd\s*/\s*mile|\$/mile|usd\s+per\s+mile)")
        self.assertIn(f"MAE = {h.dataset_facts().baseline_mae:.4f}", stdout)

        scorecard = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        nums = h.scorecard_headline_numbers(scorecard)
        h.assert_baseline_matches_records(self, overall)
        self.assertTrue(any(abs(n - float(MISPRICING_THRESHOLD_USD_PER_MILE)) <= 1e-4 for n in nums))
        for count in ("479", "438", "38", "3"):
            self.assertIn(count, scorecard)

    def test_f4_f11_scorecard_documents_urgent_missing_and_unseen_policies(self) -> None:
        scorecard = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        self.assertRegex(scorecard, r"(?i)urgent")
        self.assertRegex(scorecard, r"(?i)(hours_to_pickup\s*<\s*2|2\.0?\s*h|n\s*=\s*3|\b3\b)")
        self.assertRegex(scorecard, r"(?i)(small\s+sample|only\s+3|3\s+validation|sample[-\s]?size|caveat|uncertain)")
        self.assertRegex(scorecard, r"(?i)(missing|unknown|n\s*=\s*38|\b38\b)")
        self.assertRegex(scorecard, r"(?i)(unseen|novel)")
        self.assertRegex(scorecard, r"(?i)(fallback|refus|abstain)")

    def test_f5_f11_cross_report_consistency_audit_and_scorecard(self) -> None:
        audit_md = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        score_md = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        for report in (audit_md, score_md):
            self.assertIn("agreed_rate_per_mile", report)
            self.assertRegex(report, r"(?i)(usd\s*/\s*mile|\$/mile|usd\s+per\s+mile)")
            self.assertIn("479", report)
            self.assertRegex(report, r"(1,921|1921)")
            self.assertIn("finance_settlement_code", report)
            self.assertIn("carrier_bids_received", report)

    def test_f10_f12_baseline_holdout_seal_and_readme_integration(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import run_benchmark

        proc1 = h.run_python(["-c", "from src.data import load_holdout; load_holdout()"])
        self.assertNotEqual(proc1.returncode, 0)
        self.assertIn("HoldoutSealedError", proc1.stderr)

        run_benchmark()

        proc2 = h.run_python(["-c", "from src.data import load_holdout; load_holdout()"])
        self.assertNotEqual(proc2.returncode, 0)
        self.assertIn("HoldoutSealedError", proc2.stderr)

        baseline_src = (h.project_root() / "src" / "baseline.py").read_text(encoding="utf-8")
        tree = ast.parse(baseline_src, filename="src/baseline.py")
        self.assertFalse(h.ast_calls_load_holdout(tree))
        self.assertFalse(h.code_opens_or_stats_holdout_csv(baseline_src))

        readme = h.read_project_text("README.md")
        self.assertIn("src.baseline", readme)
        self.assertIn("src/baseline.py", readme)
        self.assertIn("reports/03_heuristic_baseline_scorecard.md", readme)

    def test_f1_f6_f12_submission_index_and_checks_integrity(self) -> None:
        root = h.project_root()
        readme = h.read_project_text("README.md")
        for rel in (
            "reports/01_problem_framing_and_data_audit.md",
            "notebooks/01_data_exploration.ipynb",
            "src/baseline.py",
            "reports/03_heuristic_baseline_scorecard.md",
        ):
            self.assertIn(rel, readme)
            self.assertTrue((root / rel).is_file(), f"Indexed deliverable missing: {rel}")

        rc, stdout, stderr = h.cached_checks_cli()
        self.assertEqual(rc, 0, f"src.checks failed:\n{stderr}")
        self.assertIn("2400", stdout)
        self.assertIn(f"{h.dataset_facts().settlement_eta2:.4f}", stdout)


if __name__ == "__main__":
    unittest.main()
