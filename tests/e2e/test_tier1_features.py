"""Tier 1 E2E Feature Coverage Tests (Features 1-12, 64 tests).

Opaque-box tests derived strictly from ORIGINAL_REQUEST.md, PROJECT.md,
freight_load_pricing/{README.md,DATA_DICTIONARY.md,notes/from_the_ml_engineer.md},
and src/{data.py,checks.py,plotstyle.py}.
"""

from __future__ import annotations

import ast
import importlib
import math
import os
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests.e2e import _helpers as h


class TestTier1Features01To06(unittest.TestCase):
    """Tier 1 happy-path tests for Features 1-6 (30 tests)."""

    # --- Feature 1: Supervised Regression Problem Statement (5 tests) ---

    def test_f01_report_exists_and_is_substantive_utf8_markdown(self) -> None:
        path = h.project_root() / "reports" / "01_problem_framing_and_data_audit.md"
        self.assertTrue(path.is_file(), f"Missing report: {path}")
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertGreaterEqual(len(text.strip()), 1500)
        headings = re.findall(r"(?m)^#{1,3}\s+\S+", text)
        self.assertGreaterEqual(len(headings), 3)

    def test_f01_supervised_regression_formulation_stated(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertRegex(text, r"(?i)\bsupervised\b")
        self.assertRegex(text, r"(?i)\bregression\b")

    def test_f01_target_variable_and_usd_per_mile_unit_defined(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertIn("agreed_rate_per_mile", text)
        self.assertRegex(text, r"(?i)(USD|\$|dollars?)\s*(/|per)\s*mile")
        self.assertRegex(text, r"(?i)(contracted|agreed|final).{0,80}rate|net\s+of\s+(platform\s+)?fee")

    def test_f01_pre_posting_prediction_context_and_business_objective(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertRegex(
            text,
            r"(?i)(before\s+(the\s+)?load\s+is\s+posted|pre[-\s]?posting|at\s+quote\s+time|quote[-\s]?time)",
        )
        self.assertRegex(text, r"(?i)shipper")
        self.assertRegex(text, r"(?i)carrier")
        self.assertRegex(text, r"(?i)quote")

    def test_f01_written_in_english_with_framing_and_audit_sections(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertFalse(h.contains_non_english_prose(text))
        self.assertRegex(text, r"(?im)^#{1,3}.*(problem|framing|objective|statement)")
        self.assertRegex(text, r"(?im)^#{1,3}.*(audit|quality|missing|leakage|coverage)")

    # --- Feature 2: Target Variable Specification & Range Audit (5 tests) ---

    def test_f02_report_documents_documented_vs_observed_range_and_counts(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertIn("1.05", text)
        self.assertRegex(text, r"\b9\.80?\b")
        self.assertRegex(text, r"\b1\.00?\b")
        self.assertIn("10.14", text)
        self.assertRegex(text, r"\b7\b")
        self.assertRegex(text, r"\b17\b")
        self.assertRegex(text, r"\b24\b")

    def test_f02_report_states_unclipped_retention_policy(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertRegex(text, r"(?i)(not\s+clip|unclipped|do\s+not\s+clip|kept|retain|without\s+clipping)")

    def test_f02_checks_target_outside_documented_range_reproduces_exact_rows(self) -> None:
        from src.checks import target_outside_documented_range

        df = h.cached_train_df(include_post_outcome=True)
        out = target_outside_documented_range(df)
        facts = h.dataset_facts()
        self.assertEqual(len(out), facts.n_out_of_range)
        self.assertEqual(list(out.columns), ["load_id", "agreed_rate_per_mile"])
        self.assertEqual(int((out["agreed_rate_per_mile"] < 1.05).sum()), facts.n_below_range)
        self.assertEqual(int((out["agreed_rate_per_mile"] > 9.8).sum()), facts.n_above_range)
        self.assertAlmostEqual(float(out["agreed_rate_per_mile"].min()), facts.target_min, places=6)
        self.assertAlmostEqual(float(out["agreed_rate_per_mile"].max()), facts.target_max, places=6)
        self.assertTrue(out["agreed_rate_per_mile"].is_monotonic_increasing)

    def test_f02_checks_cli_reports_target_range_anomalies(self) -> None:
        rc, stdout, _ = h.cached_checks_cli()
        self.assertEqual(rc, 0)
        facts = h.dataset_facts()
        self.assertRegex(stdout, rf"target below documented min 1\.05\s+{facts.n_below_range}\b")
        self.assertRegex(stdout, rf"target above documented max 9\.8\s+{facts.n_above_range}\b")

    def test_f02_report_documents_continuous_target_distribution_stats(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertRegex(text, r"(?i)continuous")
        self.assertRegex(text, r"(?i)(0\s+missing|0\.00?%|no\s+missing|zero\s+missing)")
        self.assertRegex(text, r"(3\.67|3\.68)")
        self.assertRegex(text, r"(4\.27|4\.269|right[-\s]?skew)")

    # --- Feature 3: Prediction Timing & Leakage Classification (5 tests) ---

    def test_f03_all_12_columns_form_disjoint_timing_partition(self) -> None:
        from src.data import (
            ID_COL,
            POST_OUTCOME_COLUMNS,
            QUOTE_TIME_FEATURES,
            TARGET,
            TIMING_SUSPECT_COLUMNS,
        )

        raw_cols = list(h.cached_train_df(include_post_outcome=True).columns)
        self.assertEqual(len(QUOTE_TIME_FEATURES), 8)
        self.assertEqual(TIMING_SUSPECT_COLUMNS, ["carrier_bids_received"])
        self.assertEqual(POST_OUTCOME_COLUMNS, ["finance_settlement_code"])
        groups = [
            set(QUOTE_TIME_FEATURES),
            set(TIMING_SUSPECT_COLUMNS),
            set(POST_OUTCOME_COLUMNS),
            {ID_COL, TARGET},
        ]
        total = sum(len(g) for g in groups)
        union = set().union(*groups)
        self.assertEqual(len(union), total)
        self.assertEqual(union, set(raw_cols))

    def test_f03_load_train_drops_post_outcome_by_default(self) -> None:
        df_default = h.cached_train_df(include_post_outcome=False)
        df_full = h.cached_train_df(include_post_outcome=True)
        self.assertEqual(df_default.shape, (2400, 11))
        self.assertNotIn("finance_settlement_code", df_default.columns)
        self.assertEqual(df_full.shape, (2400, 12))
        self.assertIn("finance_settlement_code", df_full.columns)

    def test_f03_report_classifies_all_12_columns_and_excludes_leak_and_suspect(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        raw_cols = list(h.cached_train_df(include_post_outcome=True).columns)
        for col in raw_cols:
            self.assertIn(col, text, f"Column {col} missing from audit report")
        self.assertRegex(text, r"(?is)finance_settlement_code.{0,220}(post[-\s]?outcome|leak|after|exclud)")
        self.assertRegex(text, r"(?is)carrier_bids_received.{0,220}(suspect|post[-\s]?posting|exclud|confirm)")

    def test_f03_report_quantifies_settlement_leakage_and_zero_bid_anomaly(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertRegex(text, r"(0\.5795|0\.58\b|57\.95%|58%)")
        self.assertRegex(text, r"(0\.0005|<\s*0\.001|0\.001)")
        self.assertRegex(text, r"\b33\b")

    def test_f03_checks_association_uses_train_split_not_full_or_valid(self) -> None:
        from src.checks import FEATURES, association_with_target
        from src.data import POST_OUTCOME_COLUMNS, split_train_validation

        df_full = h.cached_train_df(include_post_outcome=True)
        train, _ = split_train_validation(df_full)
        assoc = association_with_target(train, FEATURES + POST_OUTCOME_COLUMNS)
        facts = h.dataset_facts()
        self.assertAlmostEqual(float(assoc.loc["finance_settlement_code", "value"]), facts.settlement_eta2, places=4)
        self.assertAlmostEqual(float(assoc.loc["finance_settlement_code", "perm_p_value"]), 0.0005, places=4)
        self.assertAlmostEqual(float(assoc.loc["hours_to_pickup", "value"]), facts.hours_spearman, places=4)
        self.assertAlmostEqual(float(assoc.loc["hours_to_pickup", "perm_p_value"]), float(facts.hours_p_value), places=4)
        _, stdout, _ = h.cached_checks_cli()
        self.assertRegex(stdout, rf"finance_settlement_code\s+eta_squared\s+{facts.settlement_eta2:.4f}\b")
        self.assertRegex(stdout, rf"hours_to_pickup\s+spearman_rho\s+{facts.hours_spearman:.4f}\s+{facts.hours_p_value}\b")

    # --- Feature 4: Coverage, Missingness, Balance & Integrity Audit (5 tests) ---

    def test_f04_checks_cli_exits_zero_with_all_five_audit_sections(self) -> None:
        rc, stdout, stderr = h.cached_checks_cli()
        self.assertEqual(rc, 0)
        self.assertNotIn("Traceback", stderr)
        for header in (
            "== Audit of the training file ==",
            "== Missing values ==",
            "== Categorical balance ==",
            "== Lane distance: same-market vs cross-market ==",
            "== Association with the target (train split only, no model) ==",
        ):
            self.assertIn(header, stdout)

    def test_f04_audit_reproduces_coverage_duplicates_and_integrity_counts(self) -> None:
        from src.checks import audit

        a = audit(h.cached_train_df(include_post_outcome=True))["value"]
        self.assertEqual(a["rows"], 2400)
        self.assertEqual(a["duplicate load_id"], 0)
        self.assertEqual(a["duplicate rows ignoring load_id"], 0)
        self.assertEqual(a["rows with >= 1 missing feature"], 1065)
        self.assertEqual(a["pct rows with >= 1 missing feature"], 44.4)
        self.assertEqual(a["urgent loads (hours_to_pickup < 2)"], 15)
        self.assertEqual(a["loads with hours_to_pickup missing"], 193)
        self.assertEqual(a["loads with zero carrier bids but an agreed rate"], 33)
        self.assertEqual(a["origin-destination market pairs seen"], "35 of 36")
        self.assertEqual(a["max distance on a same-market lane (miles)"], 2849)

    def test_f04_missingness_rates_and_8_vs_9_feature_clarification_in_report(self) -> None:
        from src.checks import missingness

        m = missingness(h.cached_train_df(include_post_outcome=True))
        self.assertAlmostEqual(float(m.loc["finance_settlement_code", "pct_missing"]), 11.04, places=2)
        self.assertAlmostEqual(float(m.loc["hours_to_pickup", "pct_missing"]), 8.04, places=2)
        self.assertAlmostEqual(float(m.loc["carrier_bids_received", "pct_missing"]), 6.08, places=2)
        self.assertEqual(int(m.loc["equipment_type", "n_missing"]), 0)

        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertIn("6.08", text)
        self.assertIn("8.04", text)
        self.assertRegex(text, r"(1,065|1065)")
        self.assertIn("44.4", text)
        self.assertRegex(text, r"(988|41\.2|41\.17)")

    def test_f04_category_balance_and_sparse_market_pairs_verified(self) -> None:
        from src.checks import category_balance

        cb = category_balance(h.cached_train_df())
        self.assertAlmostEqual(float(cb.loc["origin_market", "top_share_pct"]), 78.1, places=1)
        self.assertAlmostEqual(float(cb.loc["destination_market", "top_share_pct"]), 77.6, places=1)
        self.assertAlmostEqual(float(cb.loc["day_of_week_posted", "top_share_pct"]), 77.9, places=1)
        self.assertAlmostEqual(float(cb.loc["shipper_tier", "top_share_pct"]), 77.5, places=1)
        self.assertAlmostEqual(float(cb.loc["equipment_type", "top_share_pct"]), 24.9, places=1)

        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertIn("Southeast", text)
        self.assertIn("Monday", text)
        self.assertIn("Enterprise", text)
        self.assertRegex(text, r"(78%|77\.5|78\.1)")
        self.assertRegex(text, r"(?:35\W{0,6}(?:out\s+of|of|/)\W{0,6}36|25\W{0,6}(?:out\s+of|of|/)\W{0,6}36|24\W{0,20}<\s*10)")

    def test_f04_lane_distance_mismatch_and_urgent_regime_counts_verified(self) -> None:
        from src.checks import lane_distance_by_lane_type

        ld = lane_distance_by_lane_type(h.cached_train_df())
        self.assertEqual(float(ld.loc["same market", "count"]), 1200.0)
        self.assertEqual(float(ld.loc["same market", "max"]), 2849.0)
        self.assertEqual(float(ld.loc["cross market", "count"]), 740.0)
        self.assertEqual(float(ld.loc["cross market", "max"]), 2847.0)

        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertRegex(text, r"(2,849|2849)")
        self.assertRegex(text, r"\b15\b")
        self.assertRegex(text, r"\b193\b")

    # --- Feature 5: Submission-Ready Data Quality Report Deliverable (5 tests) ---

    def test_f05_well_formed_markdown_tables_and_code_fences(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        lines = text.splitlines()
        fence_lines = [ln for ln in lines if ln.strip().startswith("```")]
        self.assertEqual(len(fence_lines) % 2, 0, "Unclosed code fence in report")

        in_fence = False
        table_block: list[str] = []

        def _check_table(block: list[str]) -> None:
            if not block:
                return
            self.assertGreaterEqual(len(block), 2, f"Malformed table block: {block}")
            col_counts = [len([c for c in row.strip().strip("|").split("|")]) for row in block]
            self.assertEqual(len(set(col_counts)), 1, f"Inconsistent pipe columns in table: {block}")

        for ln in lines:
            if ln.strip().startswith("```"):
                in_fence = not in_fence
                _check_table(table_block)
                table_block = []
                continue
            if in_fence:
                continue
            if ln.strip().startswith("|") and ln.strip().endswith("|"):
                table_block.append(ln)
            else:
                _check_table(table_block)
                table_block = []
        _check_table(table_block)

    def test_f05_key_reproduced_numbers_match_week1_export(self) -> None:
        df = h.cached_train_df(include_post_outcome=True)
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertRegex(text, rf"({len(df):,}|{len(df)})")
        self.assertRegex(text, rf"({h.V1_FACTS.n_train:,}|{h.V1_FACTS.n_train})")
        self.assertIn(str(h.V1_FACTS.n_valid), text)
        self.assertIn(str(df.shape[1]), text)
        self.assertIn(str(h.V1_FACTS.n_out_of_range), text)
        self.assertIn("15", text)
        self.assertIn("33", text)
        self.assertRegex(text, r"(3\.67|3\.68)")

    def test_f05_documents_risks_and_modeling_consequences(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertIn("finance_settlement_code", text)
        self.assertIn("carrier_bids_received", text)
        self.assertRegex(text, r"(?i)(missingness|imput|missing\s+indicator)")
        self.assertRegex(text, r"(?i)(outlier|1\.05|9\.8|unclipped|clip)")
        self.assertRegex(text, r"(?i)(skew|imbalance|unseen|sparse)")
        self.assertRegex(text, r"(?i)(routing|same[-\s]?market|timestamp|temporal|drift|shipper)")

    def test_f05_includes_upfront_refusal_and_unseen_input_policy(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertRegex(text, r"(?i)(refus|abstain|fallback)")
        self.assertRegex(text, r"(?i)(unseen|missing\s+input|new\s+(market|level|pair))")

    def test_f05_includes_open_questions_for_mentor(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertRegex(text, r"(?im)^#{1,3}.*(question|open|mentor|follow[-\s]?up)")
        m = re.search(r"(?im)^#{1,3}.*(question|open|mentor|follow[-\s]?up).*$", text)
        assert m is not None
        tail = text[m.start() :]
        bullets = re.findall(r"(?m)^\s*(?:[-*]|\d+\.)\s+\S+", tail)
        self.assertGreaterEqual(len(bullets), 4)

    # --- Feature 6: Executed Annotated EDA Notebook (5 tests) ---

    def test_f06_notebook_is_valid_nbformat_v4_with_markdown_and_code_cells(self) -> None:
        nb = h.read_notebook_json()
        self.assertGreaterEqual(int(nb.get("nbformat", 0)), 4)
        cells = nb.get("cells", [])
        self.assertIsInstance(cells, list)
        md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(md_cells), 5)
        self.assertGreaterEqual(len(code_cells), 5)
        for mc in md_cells:
            self.assertTrue(h.cell_source_text(mc).strip(), "Empty markdown cell found")

    def test_f06_notebook_all_code_cells_executed_without_errors(self) -> None:
        nb = h.read_notebook_json()
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreater(len(code_cells), 0)
        for idx, cell in enumerate(code_cells):
            if h.cell_source_text(cell).strip():
                ec = cell.get("execution_count")
                self.assertIsInstance(ec, int, f"Code cell {idx} not executed")
                self.assertGreaterEqual(ec, 1)
            for out in cell.get("outputs", []):
                self.assertNotEqual(out.get("output_type"), "error", f"Error output in cell {idx}")

    def test_f06_notebook_uses_plotstyle_and_contains_annotated_visualizations(self) -> None:
        nb = h.read_notebook_json()
        all_code = "\n".join(h.cell_source_text(c) for c in nb["cells"] if c["cell_type"] == "code")
        self.assertIn("src.plotstyle", all_code)
        self.assertRegex(all_code, r"apply_style\s*\(")
        img_cells = 0
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            has_img = any(
                isinstance(o.get("data"), dict)
                and ("image/png" in o["data"] or "image/svg+xml" in o["data"])
                for o in cell.get("outputs", [])
            )
            if has_img:
                img_cells += 1
        self.assertGreaterEqual(img_cells, 3)

    def test_f06_notebook_executes_cleanly_end_to_end_via_nbconvert(self) -> None:
        rc, _, stderr, executed = h.cached_nbconvert_execution()
        self.assertEqual(rc, 0, f"nbconvert execution failed:\n{stderr}")
        self.assertIsNotNone(executed)
        assert executed is not None
        code_cells = [c for c in executed["cells"] if c["cell_type"] == "code"]
        for idx, cell in enumerate(code_cells):
            if h.cell_source_text(cell).strip():
                self.assertIsInstance(cell.get("execution_count"), int, f"Cell {idx} unexecuted")
                self.assertGreaterEqual(cell["execution_count"], 1)
            for out in cell.get("outputs", []):
                self.assertNotEqual(out.get("output_type"), "error", f"Cell {idx} failed on execution")
        self.assertGreaterEqual(len(h.notebook_png_outputs(executed)), 3)

    def test_f06_notebook_english_prose_and_train_split_target_discipline(self) -> None:
        nb = h.read_notebook_json()
        all_md = "\n".join(h.cell_source_text(c) for c in nb["cells"] if c["cell_type"] == "markdown")
        self.assertFalse(h.contains_non_english_prose(all_md))
        all_code = "\n".join(h.cell_source_text(c) for c in nb["cells"] if c["cell_type"] == "code")
        self.assertIn("load_train", all_code)
        self.assertIn("split_train_validation", all_code)
        tree = ast.parse(h.strip_notebook_magics(all_code))
        self.assertFalse(h.ast_calls_load_holdout(tree))


class TestTier1Features07To12(unittest.TestCase):
    """Tier 1 happy-path tests for Features 7-12 (34 tests)."""

    # --- Feature 7: Load, Lane, Carrier Distributions, Correlations & Anomalies (6 tests) ---

    def test_f07_spearman_rank_corr_monotone_and_train_reference(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import spearman_rank_corr

        r_pos = spearman_rank_corr(pd.Series([1.0, 2.0, 10.0, 100.0]), pd.Series([10.0, 20.0, 30.0, 40.0]))
        r_neg = spearman_rank_corr(pd.Series([1.0, 2.0, 3.0, 4.0]), pd.Series([40.0, 30.0, 20.0, 10.0]))
        self.assertAlmostEqual(float(r_pos), 1.0, places=6)
        self.assertAlmostEqual(float(r_neg), -1.0, places=6)

        train, _ = h.cached_splits()
        r_train = spearman_rank_corr(train["hours_to_pickup"], train["agreed_rate_per_mile"])
        self.assertAlmostEqual(float(r_train), h.dataset_facts().hours_spearman, places=4)

    def test_f07_spearman_rank_corr_average_tie_handling(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import spearman_rank_corr

        x = pd.Series([1.0, 2.0, 2.0, 4.0, 5.0])
        y = pd.Series([10.0, 20.0, 30.0, 30.0, 50.0])
        expected = float(x.rank(method="average").corr(y.rank(method="average")))
        actual = float(spearman_rank_corr(x, y))
        self.assertAlmostEqual(actual, expected, places=6)
        self.assertGreaterEqual(actual, -1.0)
        self.assertLessEqual(actual, 1.0)

    def test_f07_cramers_v_association_symmetry_and_real_train_pair(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import cramers_v

        x_bij = pd.Series(["A", "B", "C"] * 10)
        y_bij = pd.Series(["X", "Y", "Z"] * 10)
        v_bij = float(cramers_v(x_bij, y_bij))
        self.assertGreaterEqual(v_bij, 0.9)
        self.assertLessEqual(v_bij, 1.0 + 1e-9)

        x_ind = pd.Series(["A", "A", "B", "B"] * 5)
        y_ind = pd.Series(["X", "Y", "X", "Y"] * 5)
        v_ind = float(cramers_v(x_ind, y_ind))
        self.assertGreaterEqual(v_ind, 0.0)
        self.assertLessEqual(v_ind, 0.05)

        train, _ = h.cached_splits()
        v_ab = float(cramers_v(train["origin_market"], train["destination_market"]))
        v_ba = float(cramers_v(train["destination_market"], train["origin_market"]))
        self.assertGreaterEqual(v_ab, 0.0)
        self.assertLessEqual(v_ab, 1.0)
        self.assertAlmostEqual(v_ab, v_ba, places=8)

    def test_f07_eda_module_pure_dependencies_and_no_holdout_refs(self) -> None:
        eda_path = h.project_root() / "src" / "eda.py"
        self.assertTrue(eda_path.is_file(), f"Missing {eda_path}")
        src_text = eda_path.read_text(encoding="utf-8")
        tree = ast.parse(src_text, filename="src/eda.py")
        mods = h.imported_top_modules(tree)
        self.assertEqual(mods & h.FORBIDDEN_PACKAGES, set(), f"Forbidden imports in src/eda.py: {mods & h.FORBIDDEN_PACKAGES}")
        self.assertFalse(h.ast_calls_load_holdout(tree))
        self.assertFalse(h.code_opens_or_stats_holdout_csv(src_text))

    def test_f07_notebook_executed_cleanly_in_english_with_plotstyle_and_eda_sections(self) -> None:
        nb = h.read_notebook_json()
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
        self.assertGreaterEqual(len(code_cells), 1)
        self.assertGreaterEqual(len(md_cells), 1)
        all_code = "\n".join(h.cell_source_text(c) for c in code_cells)
        self.assertIn("apply_style", all_code)
        self.assertIn("split_train_validation", all_code)
        self.assertGreaterEqual(len(h.notebook_png_outputs(nb)), 1)
        combined = (
            "\n".join(h.cell_source_text(c) for c in md_cells)
            + "\n"
            + "\n".join(h.cell_output_text(c) for c in code_cells)
        ).lower()
        self.assertRegex(combined, r"(load_weight_lbs|equipment_type)")
        self.assertRegex(combined, r"(lane_distance_miles|origin_market|destination_market)")
        self.assertRegex(combined, r"carrier_bids_received")
        self.assertRegex(combined, r"(correlation|spearman|cram)")
        self.assertRegex(combined, r"(anomal|urgent|hours_to_pickup)")

    def test_f07_notebook_uses_train_split_for_target_correlations(self) -> None:
        nb = h.read_notebook_json()
        all_code = "\n".join(h.cell_source_text(c) for c in nb["cells"] if c["cell_type"] == "code")
        all_out = "\n".join(h.cell_output_text(c) for c in nb["cells"] if c["cell_type"] == "code")
        self.assertIn("split_train_validation", all_code)
        self.assertNotIn("load_holdout", all_code)
        self.assertFalse(h.code_opens_or_stats_holdout_csv(all_code))
        self.assertNotIn("HoldoutSealedError", all_out)

    # --- Feature 8: Ranked Feature List for Predicting Price Deviation (6 tests) ---

    def test_f08_rank_price_deviation_features_default_scope_and_shape(self) -> None:
        h.ensure_project_on_syspath()
        from src.data import QUOTE_TIME_FEATURES
        from src.eda import rank_price_deviation_features

        train, _ = h.cached_splits()
        res = rank_price_deviation_features(train)
        self.assertIsInstance(res, pd.DataFrame)
        self.assertEqual(len(res), 8)
        self.assertEqual(set(h.extract_feature_names_from_ranking(res)), set(QUOTE_TIME_FEATURES))

    def test_f08_rank_price_deviation_features_sorted_descending_and_finite(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import rank_price_deviation_features

        train, _ = h.cached_splits()
        res = rank_price_deviation_features(train)
        for col in res.columns:
            if pd.api.types.is_numeric_dtype(res[col]):
                vals = res[col].to_numpy(dtype=float)
                self.assertFalse(np.isinf(vals).any(), f"Infinite value in column {col}")
        primary = h.extract_primary_ranking_series(res)
        self.assertFalse(primary.isna().any())
        diffs = np.diff(primary.to_numpy(dtype=float))
        self.assertTrue(np.all(diffs <= 1e-12), f"Primary ranking column not sorted descending: {primary.tolist()}")

    def test_f08_rank_price_deviation_features_detects_synthetic_deviation_driver(self) -> None:
        h.ensure_project_on_syspath()
        from src.data import QUOTE_TIME_FEATURES, TARGET
        from src.eda import rank_price_deviation_features

        rng = np.random.default_rng(123)
        n = 200
        synth = pd.DataFrame(
            {
                "load_weight_lbs": np.concatenate([np.full(100, 15000.0), np.full(100, 42000.0)]),
                "lane_distance_miles": rng.uniform(200.0, 1800.0, size=n),
                "hours_to_pickup": rng.uniform(5.0, 96.0, size=n),
                "origin_market": rng.choice(["Southeast", "Midwest", "Northeast"], size=n),
                "destination_market": rng.choice(["Southeast", "Midwest", "Northeast"], size=n),
                "equipment_type": rng.choice(["Reefer", "Dry Van", "Flatbed"], size=n),
                "day_of_week_posted": rng.choice(["Monday", "Tuesday", "Wednesday"], size=n),
                "shipper_tier": rng.choice(["Enterprise", "SMB"], size=n),
            }
        )
        # Low weight -> tightly centered at 3.67; high weight -> huge symmetric spread around 3.67
        y = np.empty(n, dtype=float)
        y[:100] = 3.67
        y[100:] = np.where(np.arange(100) % 2 == 0, 1.0, 9.0)
        synth[TARGET] = y
        res = rank_price_deviation_features(synth, features=QUOTE_TIME_FEATURES, target=TARGET)
        top_feature = h.extract_feature_names_from_ranking(res)[0]
        self.assertEqual(top_feature, "load_weight_lbs")

    def test_f08_rank_price_deviation_features_excludes_leakage_on_default_with_post_outcome_df(self) -> None:
        h.ensure_project_on_syspath()
        from src.data import split_train_validation
        from src.eda import rank_price_deviation_features

        train_full, _ = split_train_validation(h.cached_train_df(include_post_outcome=True))
        res = rank_price_deviation_features(train_full)
        names = h.extract_feature_names_from_ranking(res)
        self.assertEqual(len(names), 8)
        self.assertNotIn("finance_settlement_code", names)
        self.assertNotIn("carrier_bids_received", names)

    def test_f08_rank_price_deviation_features_deterministic_across_calls(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import rank_price_deviation_features

        train, _ = h.cached_splits()
        res1 = rank_price_deviation_features(train)
        res2 = rank_price_deviation_features(train)
        pd.testing.assert_frame_equal(res1, res2)

    def test_f08_notebook_displays_ranked_price_deviation_features_and_separates_leakage(self) -> None:
        from src.data import QUOTE_TIME_FEATURES

        nb = h.read_notebook_json()
        all_text = "\n".join(
            h.cell_source_text(c) + "\n" + h.cell_output_text(c) for c in nb["cells"]
        )
        self.assertRegex(all_text, r"(rank_price_deviation_features|price deviation|deviation)")
        for feat in QUOTE_TIME_FEATURES:
            self.assertIn(feat, all_text, f"Quote-time feature {feat} missing from EDA notebook")
        self.assertIn("finance_settlement_code", all_text)
        self.assertIn("carrier_bids_received", all_text)

    # --- Feature 9: Deterministic Validation Split Enforcement (6 tests) ---

    def test_f09_load_train_and_split_exact_dimensions(self) -> None:
        df = h.cached_train_df(include_post_outcome=False)
        train, valid = h.cached_splits()
        self.assertEqual(df.shape, (2400, 11))
        self.assertNotIn("finance_settlement_code", df.columns)
        self.assertEqual(len(train), h.dataset_facts().n_train)
        self.assertEqual(len(valid), h.dataset_facts().n_valid)
        self.assertEqual(len(train) + len(valid), 2400)

    def test_f09_split_disjoint_and_exhaustive_load_ids(self) -> None:
        train, valid = h.cached_splits()
        tr_ids = set(train["load_id"])
        va_ids = set(valid["load_id"])
        self.assertEqual(len(tr_ids), len(train))
        self.assertEqual(len(va_ids), len(valid))
        self.assertTrue(tr_ids.isdisjoint(va_ids))
        self.assertEqual(len(tr_ids | va_ids), 2400)

    def test_f09_split_stratification_preserves_regimes_and_target_median(self) -> None:
        from src.data import TARGET, pickup_regime

        train, valid = h.cached_splits()
        self.assertEqual(
            pickup_regime(train).value_counts().to_dict(),
            h.dataset_facts().train_regimes,
        )
        self.assertEqual(
            pickup_regime(valid).value_counts().to_dict(),
            h.dataset_facts().valid_regimes,
        )
        self.assertAlmostEqual(float(train[TARGET].median()), 3.67, places=2)

    def test_f09_split_deterministic_with_seed_42(self) -> None:
        from src.data import split_train_validation

        df = h.cached_train_df()
        t1, v1 = split_train_validation(df, valid_frac=0.2, seed=42)
        t2, v2 = split_train_validation(df, valid_frac=0.2, seed=42)
        pd.testing.assert_frame_equal(t1, t2)
        pd.testing.assert_frame_equal(v1, v2)

    def test_f09_split_independent_of_input_row_order(self) -> None:
        from src.data import split_train_validation

        df = h.cached_train_df()
        shuffled = df.sample(frac=1.0, random_state=123).reset_index(drop=True)
        t_ref, v_ref = h.cached_splits()
        t_shuf, v_shuf = split_train_validation(shuffled)
        pd.testing.assert_frame_equal(t_ref, t_shuf)
        pd.testing.assert_frame_equal(v_ref, v_shuf)

    def test_f09_baseline_benchmark_evaluates_on_exact_validation_split(self) -> None:
        h.ensure_project_on_syspath()
        import src.baseline as baseline

        res = baseline.run_benchmark()
        self.assertIsInstance(res, dict)
        overall = h.extract_overall_metrics(res)
        self.assertEqual(int(overall["n"]), h.dataset_facts().n_valid)

    # --- Feature 10: Reproducible Heuristic Pricing Baseline Code (6 tests) ---

    def test_f10_baseline_public_api_symbols_and_threshold(self) -> None:
        h.ensure_project_on_syspath()
        import src.baseline as baseline

        self.assertTrue(hasattr(baseline, "MISPRICING_THRESHOLD_USD_PER_MILE"))
        thresh = baseline.MISPRICING_THRESHOLD_USD_PER_MILE
        self.assertIsInstance(thresh, (int, float))
        self.assertGreater(float(thresh), 0.0)
        for name in ("fit_baseline", "predict_baseline", "evaluate_baseline", "run_benchmark"):
            self.assertTrue(callable(getattr(baseline, name, None)), f"Missing callable {name}")

    def test_f10_fit_and_predict_using_quote_time_features_only(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import fit_baseline, predict_baseline
        from src.data import QUOTE_TIME_FEATURES

        train, valid = h.cached_splits()
        model = fit_baseline(train)
        self.assertIsInstance(model, dict)
        preds = predict_baseline(model, valid[QUOTE_TIME_FEATURES])
        self.assertIsInstance(preds, np.ndarray)
        self.assertEqual(preds.shape, (h.dataset_facts().n_valid,))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertTrue(np.all(preds > 0.0))
        self.assertTrue(np.all(preds < 25.0))

    def test_f10_evaluate_baseline_exact_metrics_contract(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import evaluate_baseline

        y_true = np.array([2.0, 4.0, 6.0, 8.0])
        y_pred = np.array([2.5, 4.0, 4.0, 8.0])
        res = evaluate_baseline(y_true, y_pred, threshold=1.0)
        self.assertTrue({"n", "mae", "rmse", "mispriced_pct", "threshold"}.issubset(res.keys()))
        self.assertEqual(int(res["n"]), 4)
        self.assertAlmostEqual(float(res["mae"]), 0.625, places=6)
        self.assertAlmostEqual(float(res["rmse"]), math.sqrt((0.25 + 0.0 + 4.0 + 0.0) / 4.0), places=6)
        self.assertAlmostEqual(float(res["mispriced_pct"]), 25.0, places=6)
        self.assertAlmostEqual(float(res["threshold"]), 1.0, places=6)

    def test_f10_baseline_deterministic_and_competitive_vs_constant_median(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import evaluate_baseline, fit_baseline, predict_baseline
        from src.data import QUOTE_TIME_FEATURES, TARGET

        train, valid = h.cached_splits()
        m1 = fit_baseline(train)
        m2 = fit_baseline(train)
        p1 = predict_baseline(m1, valid[QUOTE_TIME_FEATURES])
        p2 = predict_baseline(m2, valid[QUOTE_TIME_FEATURES])
        np.testing.assert_array_equal(p1, p2)
        metrics = evaluate_baseline(valid[TARGET].to_numpy(), p1)
        self.assertLessEqual(float(metrics["mae"]), 2.15)
        self.assertLessEqual(float(metrics["rmse"]), 2.65)
        self.assertGreaterEqual(float(metrics["mispriced_pct"]), 0.0)
        self.assertLessEqual(float(metrics["mispriced_pct"]), 100.0)

    def test_f10_baseline_cli_and_run_benchmark_output(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import run_benchmark

        rc, stdout, stderr = h.cached_baseline_cli()
        self.assertEqual(rc, 0, f"python -m src.baseline failed:\n{stderr}")
        self.assertRegex(stdout, r"(?i)\bmae\b")
        self.assertRegex(stdout, r"(?i)\brmse\b")
        self.assertRegex(stdout, r"(?i)(usd\s*/\s*mile|\$/mile|usd\s+per\s+mile)")
        self.assertRegex(stdout, rf"Held-Out Validation Split \(n = {h.dataset_facts().n_valid}\)")
        self.assertRegex(stdout, r"(?i)standard")
        self.assertRegex(stdout, r"(?i)urgent")
        self.assertRegex(stdout, r"(?i)unknown")
        self.assertRegex(stdout, r"(3\.67|2\.11|2\.1096|2\.57|2\.5704)")

        bench = run_benchmark()
        overall = h.extract_overall_metrics(bench)
        self.assertEqual(int(overall["n"]), h.dataset_facts().n_valid)

    def test_f10_baseline_invariant_to_carrier_bids_received_and_extra_columns(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import fit_baseline, predict_baseline
        from src.data import QUOTE_TIME_FEATURES, TARGET

        train, valid = h.cached_splits()
        train_qt = train[QUOTE_TIME_FEATURES + [TARGET]].copy()
        train_corrupt = train.copy()
        train_corrupt["carrier_bids_received"] = 99999.0

        m_a = fit_baseline(train_qt)
        m_b = fit_baseline(train_corrupt)

        valid_qt = valid[QUOTE_TIME_FEATURES].copy()
        valid_corrupt = valid.copy()
        valid_corrupt["carrier_bids_received"] = 99999.0

        p_a = predict_baseline(m_a, valid_qt)
        p_b = predict_baseline(m_b, valid_corrupt)
        np.testing.assert_allclose(p_a, p_b, atol=1e-12)

    # --- Feature 11: Submission-Ready Baseline Scorecard (5 tests) ---

    def test_f11_scorecard_exists_and_nonempty_english_markdown(self) -> None:
        path = h.project_root() / "reports" / "03_heuristic_baseline_scorecard.md"
        self.assertTrue(path.is_file(), f"Missing scorecard: {path}")
        text = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        self.assertGreater(len(text.encode("utf-8")), 500)
        self.assertRegex(text, r"(?m)^#{1,3}\s+\S+")
        self.assertFalse(h.contains_non_english_prose(text))

    def test_f11_scorecard_documents_heuristic_logic_threshold_and_units(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import MISPRICING_THRESHOLD_USD_PER_MILE

        text = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        self.assertRegex(text, r"(?i)(heuristic|rule|median|pricing\s+logic|baseline)")
        self.assertRegex(text, r"(?i)(threshold|mispric)")
        self.assertRegex(text, r"(?i)(usd\s*/\s*mile|\$/mile|usd\s+per\s+mile)")
        self.assertIn("MAE", text)
        self.assertIn("RMSE", text)
        nums = [float(x) for x in re.findall(r"\b\d+\.\d+\b", text)]
        thresh = float(MISPRICING_THRESHOLD_USD_PER_MILE)
        self.assertTrue(
            any(abs(n - thresh) <= 1e-4 for n in nums),
            f"Threshold {thresh} not found in scorecard",
        )

    def test_f11_live_run_benchmark_matches_committed_records(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import run_benchmark

        overall = h.extract_overall_metrics(run_benchmark())
        self.assertIn(str(h.V1_FACTS.n_valid), h.read_project_text("reports/03_heuristic_baseline_scorecard.md"))
        h.assert_baseline_matches_records(self, overall)

    def test_f11_scorecard_includes_slice_table_and_constant_median_comparison(self) -> None:
        text = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        self.assertRegex(text, r"(?i)standard")
        self.assertRegex(text, r"(?i)urgent")
        self.assertRegex(text, r"(?i)unknown")
        self.assertIn("438", text)
        self.assertIn("38", text)
        self.assertRegex(text, r"\b3\b")
        self.assertRegex(text, r"(3\.67|2\.11|2\.57)")

    def test_f11_scorecard_documents_unseen_missing_and_refusal_policy(self) -> None:
        text = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        self.assertRegex(text, r"(?i)(missing|nan|empty)")
        self.assertRegex(text, r"(?i)(unseen|novel|unknown\s+(level|market|pair|category))")
        self.assertRegex(text, r"(?i)(refus|abstain|fallback)")

    # --- Feature 12: Repository Integration, Tests, Holdout Seal & E2E Hardening (5 tests) ---

    def test_f12_all_submission_deliverables_exist_and_nonempty(self) -> None:
        root = h.project_root()
        required = [
            "README.md",
            "src/data.py",
            "src/checks.py",
            "src/plotstyle.py",
            "src/eda.py",
            "src/baseline.py",
            "notebooks/01_data_exploration.ipynb",
            "reports/01_problem_framing_and_data_audit.md",
            "reports/03_heuristic_baseline_scorecard.md",
            "tests/test_unit_repo.py",
        ]
        for rel in required:
            p = root / rel
            self.assertTrue(p.is_file(), f"Missing deliverable: {rel}")
            self.assertGreater(p.stat().st_size, 0, f"Empty deliverable: {rel}")

    def test_f12_readme_indexes_deliverables_and_commands(self) -> None:
        readme = h.read_project_text("README.md")
        for ref in (
            "reports/01_problem_framing_and_data_audit.md",
            "notebooks/01_data_exploration.ipynb",
            "reports/03_heuristic_baseline_scorecard.md",
            "src/eda.py",
            "src/baseline.py",
        ):
            self.assertIn(ref, readme, f"README.md missing reference to {ref}")
        self.assertIn("src.checks", readme)
        self.assertIn("src.baseline", readme)
        self.assertRegex(readme, r"(unittest|nbconvert)")

    def test_f12_unit_repo_tests_pass(self) -> None:
        proc = h.run_python(["-m", "unittest", "tests/test_unit_repo.py"])
        self.assertEqual(proc.returncode, 0, f"Unit tests failed:\n{proc.stdout}\n{proc.stderr}")
        combined = proc.stdout + "\n" + proc.stderr
        m = re.search(r"Ran\s+(\d+)\s+test", combined)
        self.assertIsNotNone(m, f"Unexpected unittest output:\n{combined}")
        assert m is not None
        self.assertGreaterEqual(int(m.group(1)), 1)
        self.assertIn("OK", combined)

    def test_f12_existing_src_checks_cli_passes(self) -> None:
        rc, stdout, stderr = h.cached_checks_cli()
        self.assertEqual(rc, 0, f"src.checks failed:\n{stderr}")
        self.assertIn("2400", stdout)
        self.assertIn("finance_settlement_code", stdout)
        self.assertIn(f"{h.dataset_facts().settlement_eta2:.4f}", stdout)

    def test_f12_load_holdout_raises_holdout_sealed_error_by_default(self) -> None:
        proc = h.run_python(
            ["-c", "from src.data import load_holdout, HoldoutSealedError; load_holdout()"],
            env_overrides={"FREIGHT_UNSEAL_HOLDOUT": None},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("HoldoutSealedError", proc.stderr)


if __name__ == "__main__":
    unittest.main()
