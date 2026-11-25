"""Tier 4 E2E Real-World Acceptance Workflows (7 workflows mapping to R1-R4 & AC1-AC4)."""

from __future__ import annotations

import ast
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests.e2e import _helpers as h


class TestTier4Workflows(unittest.TestCase):
    """7 multi-step E2E acceptance workflows (T4-01 through T4-07)."""

    def test_workflow_01_task1_problem_framing_and_data_audit(self) -> None:
        # Step 1: Run python -m src.checks cleanly
        rc, stdout, stderr = h.cached_checks_cli()
        self.assertEqual(rc, 0, f"src.checks failed:\n{stderr}")
        self.assertIn("== Audit of the training file ==", stdout)
        self.assertIn("== Association with the target (train split only, no model) ==", stdout)

        # Step 2: Audit problem framing & data quality report
        report = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertFalse(h.contains_non_english_prose(report))
        self.assertRegex(report, r"(?i)\bsupervised\b")
        self.assertRegex(report, r"(?i)\bregression\b")
        self.assertIn("agreed_rate_per_mile", report)
        self.assertRegex(report, r"(?i)(USD|\$|dollars?)\s*(/|per)\s*mile")

        for token in ("2,400", "6.08", "8.04", "44.4", "24", "15", "33", "2,849", "0.5795"):
            alt = token.replace(",", "")
            self.assertTrue(
                token in report or alt in report,
                f"Expected reproduced audit metric {token!r} in report",
            )

        # Step 3: Verify risks, refusal/fallback policy, and open mentor questions
        self.assertRegex(report, r"(?i)(refus|abstain|fallback)")
        self.assertRegex(report, r"(?im)^#{1,3}.*(question|open|mentor|follow[-\s]?up)")

    def test_workflow_02_task2_eda_notebook_execution_and_ranking(self) -> None:
        h.ensure_project_on_syspath()
        from src.data import QUOTE_TIME_FEATURES
        from src.eda import rank_price_deviation_features

        # Step 1: Committed notebook hygiene & content
        nb = h.read_notebook_json()
        for idx, cell in enumerate(nb["cells"]):
            for out in cell.get("outputs", []):
                self.assertNotEqual(out.get("output_type"), "error", f"Committed cell {idx} has error")
        self.assertGreaterEqual(len(h.notebook_png_outputs(nb)), 3)

        # Step 2: Execute notebook end-to-end via nbconvert into temp file (cached)
        rc, _, stderr, executed = h.cached_nbconvert_execution()
        self.assertEqual(rc, 0, f"nbconvert failed:\n{stderr}")
        self.assertIsNotNone(executed)
        assert executed is not None
        for idx, cell in enumerate(executed["cells"]):
            for out in cell.get("outputs", []):
                self.assertNotEqual(out.get("output_type"), "error", f"Executed cell {idx} has error")

        # Step 3: Reconcile src.eda.rank_price_deviation_features with executed notebook outputs
        train, _ = h.cached_splits()
        ranking = rank_price_deviation_features(train)
        ranked_names = h.extract_feature_names_from_ranking(ranking)
        self.assertEqual(set(ranked_names), set(QUOTE_TIME_FEATURES))
        self.assertNotIn("finance_settlement_code", ranked_names)

        exec_text = "\n".join(
            h.cell_source_text(c) + "\n" + h.cell_output_text(c) for c in executed["cells"]
        )
        self.assertIn(ranked_names[0], exec_text)
        self.assertIn(ranked_names[1], exec_text)

    def test_workflow_03_task3_fresh_process_baseline_and_scorecard(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import MISPRICING_THRESHOLD_USD_PER_MILE, run_benchmark

        # Step 1: Run python -m src.baseline in subprocess
        rc, stdout, stderr = h.cached_baseline_cli()
        self.assertEqual(rc, 0, f"src.baseline CLI failed:\n{stderr}")
        self.assertRegex(stdout, r"(?i)\bmae\b")
        self.assertRegex(stdout, r"(?i)\brmse\b")
        self.assertRegex(stdout, r"(?i)(usd\s*/\s*mile|\$/mile|usd\s+per\s+mile)")
        self.assertIn("479", stdout)
        self.assertRegex(stdout, r"(?i)standard")
        self.assertRegex(stdout, r"(?i)urgent")
        self.assertRegex(stdout, r"(?i)unknown")

        # Step 2: Deterministic run_benchmark() across repeated calls
        b1 = h.extract_overall_metrics(run_benchmark())
        b2 = h.extract_overall_metrics(run_benchmark())
        self.assertEqual(b1, b2)
        self.assertEqual(int(b1["n"]), 479)

        # Step 3: Reconcile with scorecard report
        scorecard = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        nums = h.scorecard_headline_numbers(scorecard)
        self.assertTrue(any(abs(n - b1["mae"]) <= 0.02 for n in nums))
        self.assertTrue(any(abs(n - b1["rmse"]) <= 0.02 for n in nums))
        self.assertTrue(any(abs(n - b1["mispriced_pct"]) <= 0.2 for n in nums))
        self.assertTrue(any(abs(n - float(MISPRICING_THRESHOLD_USD_PER_MILE)) <= 1e-4 for n in nums))
        self.assertRegex(scorecard, r"(?i)(refus|abstain|fallback)")

    def test_workflow_04_task4_clean_room_holdout_seal_and_leakage_audit(self) -> None:
        root = h.project_root()

        # Step 1: Clean subprocess confirm HoldoutSealedError
        proc = h.run_python(["-c", "from src.data import load_holdout; load_holdout()"])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("HoldoutSealedError", proc.stderr)

        # Step 2: AST + text audit across Python files, notebook, reports, README
        for rel, tree in h.cached_ast_map().items():
            raw = (root / rel).read_text(encoding="utf-8")
            self.assertFalse(h.ast_unseals_holdout(tree, raw), f"Unseal in {rel}")
            mods = h.imported_top_modules(tree)
            self.assertEqual(mods & h.FORBIDDEN_PACKAGES, set(), f"Forbidden import in {rel}")
            if rel.startswith("src/") and rel != "src/data.py":
                self.assertFalse(h.ast_calls_load_holdout(tree), f"load_holdout in {rel}")
                self.assertFalse(h.code_opens_or_stats_holdout_csv(raw), f"Holdout CSV access in {rel}")
            if rel == "tests/test_unit_repo.py":
                self.assertFalse(h.code_opens_or_stats_holdout_csv(raw), f"Holdout CSV access in {rel}")

        nb = h.read_notebook_json()
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            code = h.cell_source_text(cell)
            tree = ast.parse(h.strip_notebook_magics(code))
            self.assertFalse(h.ast_unseals_holdout(tree, code), f"Unseal in notebook cell {idx}")
            self.assertFalse(h.ast_calls_load_holdout(tree), f"load_holdout in notebook cell {idx}")
            self.assertFalse(h.code_opens_or_stats_holdout_csv(code), f"Holdout CSV access in notebook cell {idx}")
            self.assertEqual(h.imported_top_modules(tree) & h.FORBIDDEN_PACKAGES, set())

        for md_rel in (
            "README.md",
            "reports/01_problem_framing_and_data_audit.md",
            "reports/03_heuristic_baseline_scorecard.md",
        ):
            self.assertNotRegex(
                h.read_project_text(md_rel),
                r"""(?im)^\s*(?:export\s+)?FREIGHT_UNSEAL_HOLDOUT\s*=\s*['"]?week4\b""",
            )

    def test_workflow_05_production_quote_time_unseen_batch_scoring(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import fit_baseline, predict_baseline
        from src.data import QUOTE_TIME_FEATURES

        train, _ = h.cached_splits()
        model = fit_baseline(train)

        batch = pd.DataFrame(
            [
                {
                    "load_weight_lbs": 35000.0,
                    "lane_distance_miles": 750.0,
                    "hours_to_pickup": 48.0,
                    "origin_market": "Southeast",
                    "destination_market": "Northeast",
                    "equipment_type": "Dry Van",
                    "day_of_week_posted": "Monday",
                    "shipper_tier": "Enterprise",
                },
                {
                    "load_weight_lbs": 24000.0,
                    "lane_distance_miles": 320.0,
                    "hours_to_pickup": 0.75,
                    "origin_market": "Southeast",
                    "destination_market": "Southeast",
                    "equipment_type": "Reefer",
                    "day_of_week_posted": "Wednesday",
                    "shipper_tier": "Mid-Market",
                },
                {
                    "load_weight_lbs": np.nan,
                    "lane_distance_miles": 900.0,
                    "hours_to_pickup": np.nan,
                    "origin_market": "Midwest",
                    "destination_market": "Southwest",
                    "equipment_type": "Flatbed",
                    "day_of_week_posted": "Friday",
                    "shipper_tier": "SMB",
                },
                {
                    "load_weight_lbs": 28000.0,
                    "lane_distance_miles": 1200.0,
                    "hours_to_pickup": 14.0,
                    "origin_market": "Texas Gulf",
                    "destination_market": "Mountain West",
                    "equipment_type": "Step Deck",
                    "day_of_week_posted": "Thursday",
                    "shipper_tier": "Enterprise",
                },
                {
                    "load_weight_lbs": 31000.0,
                    "lane_distance_miles": 600.0,
                    "hours_to_pickup": 10.0,
                    "origin_market": "Unseen_North",
                    "destination_market": "Midwest",
                    "equipment_type": "Tanker",
                    "day_of_week_posted": "Holiday",
                    "shipper_tier": "Platinum",
                },
                {col: np.nan for col in QUOTE_TIME_FEATURES},
                {
                    "load_weight_lbs": 29000.0,
                    "lane_distance_miles": 500.0,
                    "hours_to_pickup": 20.0,
                    "origin_market": "Southeast",
                    "destination_market": "Midwest",
                    "equipment_type": "Reefer",
                    "day_of_week_posted": "Monday",
                    "shipper_tier": "Enterprise",
                },
                {
                    "load_weight_lbs": 29000.0,
                    "lane_distance_miles": 518.0,
                    "hours_to_pickup": 20.0,
                    "origin_market": "Southeast",
                    "destination_market": "Midwest",
                    "equipment_type": "Reefer",
                    "day_of_week_posted": "Monday",
                    "shipper_tier": "Enterprise",
                },
            ]
        )[QUOTE_TIME_FEATURES]

        preds1 = predict_baseline(model, batch)
        preds2 = predict_baseline(model, batch)
        self.assertEqual(preds1.shape, (8,))
        self.assertTrue(np.all(np.isfinite(preds1)))
        self.assertTrue(np.all(preds1 > 0.0))
        np.testing.assert_array_equal(preds1, preds2)

        perm = [5, 2, 7, 0, 4, 1, 6, 3]
        preds_perm = predict_baseline(model, batch.iloc[perm].reset_index(drop=True))
        np.testing.assert_allclose(preds_perm, preds1[perm], atol=1e-12)

    def test_workflow_06_custom_freight_data_dir_holdout_absent_pipeline(self) -> None:
        synth = h.synthetic_train_dataframe(n_rows=120, seed=42)
        script = (
            "import json; "
            "from src.data import load_train, split_train_validation, QUOTE_TIME_FEATURES, TARGET; "
            "from src.checks import audit; "
            "from src.eda import rank_price_deviation_features; "
            "from src.baseline import fit_baseline, predict_baseline, evaluate_baseline; "
            "df = load_train(include_post_outcome=True); "
            "a = audit(df); "
            "tr, va = split_train_validation(load_train()); "
            "rk = rank_price_deviation_features(tr); "
            "m = fit_baseline(tr); "
            "p = predict_baseline(m, va[QUOTE_TIME_FEATURES]); "
            "ev = evaluate_baseline(va[TARGET].to_numpy(), p); "
            "print(json.dumps({'rows': len(df), 'rank_len': len(rk), 'ev': ev}))"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "freight_load_pricing_train.csv").write_text(
                synth.to_csv(index=False), encoding="utf-8"
            )
            proc = h.run_python(["-c", script], env_overrides={"FREIGHT_DATA_DIR": tmpdir})
        self.assertEqual(proc.returncode, 0, f"Isolated pipeline failed:\n{proc.stderr}")
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["rows"], 120)
        self.assertEqual(payload["rank_len"], 8)
        self.assertGreater(payload["ev"]["n"], 0)
        self.assertTrue(np.isfinite(payload["ev"]["mae"]))

    def test_workflow_07_full_submission_readiness_and_unit_suite(self) -> None:
        root = h.project_root()
        required = [
            "README.md",
            "requirements.txt",
            "reports/01_problem_framing_and_data_audit.md",
            "notebooks/01_data_exploration.ipynb",
            "src/eda.py",
            "src/baseline.py",
            "reports/03_heuristic_baseline_scorecard.md",
            "tests/test_unit_repo.py",
        ]
        for rel in required:
            p = root / rel
            self.assertTrue(p.is_file(), f"Missing submission file: {rel}")
            self.assertGreater(p.stat().st_size, 0, f"Empty submission file: {rel}")

        req_txt = h.read_project_text("requirements.txt").lower()
        for pkg in ("scipy", "scikit-learn", "sklearn", "seaborn", "pytest"):
            self.assertNotIn(pkg, req_txt)

        for md_rel in (
            "README.md",
            "reports/01_problem_framing_and_data_audit.md",
            "reports/03_heuristic_baseline_scorecard.md",
        ):
            txt = h.read_project_text(md_rel)
            self.assertFalse(h.contains_non_english_prose(txt), f"Non-English prose in {md_rel}")
            if md_rel.startswith("reports/"):
                self.assertNotRegex(txt, r"\b(TODO|TBD|FIXME|XXX)\b")

        proc = h.run_python(["-m", "unittest", "tests.test_unit_repo"])
        self.assertEqual(proc.returncode, 0, f"Unit suite failed:\n{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
