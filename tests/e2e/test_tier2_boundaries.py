"""Tier 2 E2E Boundary, Corner Case & Error-Handling Tests (Features 1-12, 64 tests).

Opaque-box tests derived strictly from ORIGINAL_REQUEST.md, PROJECT.md,
freight_load_pricing/{README.md,DATA_DICTIONARY.md,notes/from_the_ml_engineer.md},
and src/{data.py,checks.py,plotstyle.py}.
"""

from __future__ import annotations

import ast
import base64
import inspect
import math
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests.e2e import _helpers as h


class TestTier2Boundaries01To06(unittest.TestCase):
    """Tier 2 boundary/negative tests for Features 1-6 (30 tests)."""

    # --- Feature 1 Boundaries (5 tests) ---

    def test_f01_no_classification_misframing(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertNotRegex(
            text,
            r"(?i)\b(task\s+type|problem\s+type|formulation)\s*[:\-is]*\s*(binary\s+|multi[-\s]?class\s+)?classification\b",
        )
        self.assertNotRegex(text, r"(?i)\bsupervised\s+classification\b")

    def test_f01_no_unresolved_placeholders_or_todo_markers(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertNotRegex(text, r"\b(TODO|FIXME|TBD|XXX)\b")
        self.assertNotRegex(text, r"(?i)\[placeholder\]|lorem\s+ipsum")

    def test_f01_no_holdout_evaluation_or_holdout_metrics_reported(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertNotRegex(text, r"(?i)holdout\s+(mae|rmse|rows?|records?|has\s+\d+)")
        self.assertNotRegex(text, r"(?i)evaluated\s+on\s+(the\s+)?holdout")
        self.assertNotRegex(text, r"""(?im)^\s*(?:export\s+)?FREIGHT_UNSEAL_HOLDOUT\s*=\s*['"]?week4\b""")

    def test_f01_distinguishes_train_split_from_validation_split(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertRegex(text, r"(1,921|1921)")
        self.assertIn("479", text)
        self.assertRegex(text, r"(?i)(train(ing)?\s+split\s+only|train-split\s+only|80/20)")

    def test_f01_consistent_with_data_dictionary_metadata(self) -> None:
        dd_text = h.dataset_package_path("freight_load_pricing/DATA_DICTIONARY.md").read_text(encoding="utf-8")
        m_task = re.search(r"Task type:\s*\*{0,2}(\w+)\*{0,2}", dd_text)
        m_target = re.search(r"Target column:\s*`?([a-zA-Z0-9_]+)`?", dd_text)
        self.assertIsNotNone(m_task)
        self.assertIsNotNone(m_target)
        assert m_task is not None and m_target is not None
        report = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertIn(m_task.group(1).lower(), report.lower())
        self.assertIn(m_target.group(1), report)

    # --- Feature 2 Boundaries (5 tests) ---

    def test_f02_target_range_bounds_1_05_and_9_8_are_inclusive(self) -> None:
        from src.checks import target_outside_documented_range

        df = pd.DataFrame(
            {
                "load_id": ["T1", "T2", "T3", "T4", "T5"],
                "agreed_rate_per_mile": [1.0499, 1.05, 5.0, 9.8, 9.8001],
            }
        )
        out = target_outside_documented_range(df)
        self.assertEqual(out["load_id"].tolist(), ["T1", "T5"])

    def test_f02_target_nan_and_nonpositive_edge_handling(self) -> None:
        from src.checks import missingness, target_outside_documented_range

        df = pd.DataFrame(
            {
                "load_id": ["A1", "A2", "A3", "A4"],
                "agreed_rate_per_mile": [-0.5, 0.0, np.nan, 3.5],
            }
        )
        out = target_outside_documented_range(df)
        self.assertEqual(out["load_id"].tolist(), ["A1", "A2"])
        self.assertEqual(int(missingness(df).loc["agreed_rate_per_mile", "n_missing"]), 1)

    def test_f02_all_targets_in_range_returns_empty_result(self) -> None:
        from src.checks import audit, target_outside_documented_range

        df = h.synthetic_train_dataframe(n_rows=12, seed=11)
        df["agreed_rate_per_mile"] = np.linspace(1.05, 9.8, len(df))
        out = target_outside_documented_range(df)
        self.assertEqual(len(out), 0)
        self.assertEqual(list(out.columns), ["load_id", "agreed_rate_per_mile"])
        a = audit(df)["value"]
        self.assertEqual(int(a["target below documented min 1.05"]), 0)
        self.assertEqual(int(a["target above documented max 9.8"]), 0)

    def test_f02_cli_checks_on_synthetic_extreme_targets_via_freight_data_dir(self) -> None:
        df = h.synthetic_train_dataframe(n_rows=30, seed=17)
        df["agreed_rate_per_mile"] = np.linspace(2.0, 7.0, len(df))
        df.loc[0, "agreed_rate_per_mile"] = 0.01
        df.loc[1, "agreed_rate_per_mile"] = 99.99
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "freight_load_pricing_train.csv").write_text(df.to_csv(index=False), encoding="utf-8")
            proc = h.run_python(["-m", "src.checks"], env_overrides={"FREIGHT_DATA_DIR": tmpdir})
        self.assertEqual(proc.returncode, 0, f"src.checks failed on synthetic CSV:\n{proc.stderr}")
        self.assertRegex(proc.stdout, r"target below documented min 1\.05\s+1\b")
        self.assertRegex(proc.stdout, r"target above documented max 9\.8\s+1\b")

    def test_f02_load_train_does_not_silently_clip_targets(self) -> None:
        df = h.cached_train_df(include_post_outcome=False)
        self.assertTrue(pd.api.types.is_float_dtype(df["agreed_rate_per_mile"]))
        self.assertAlmostEqual(float(df["agreed_rate_per_mile"].min()), h.dataset_facts().target_min, places=6)
        self.assertAlmostEqual(float(df["agreed_rate_per_mile"].max()), h.dataset_facts().target_max, places=6)
        self.assertEqual(int(df["agreed_rate_per_mile"].isna().sum()), 0)

    # --- Feature 3 Boundaries (5 tests) ---

    def test_f03_load_holdout_sealed_unless_exact_week4_token(self) -> None:
        for val in (None, "", "true", "week3"):
            proc = h.run_python(
                ["-c", "from src.data import load_holdout; load_holdout()"],
                env_overrides={"FREIGHT_UNSEAL_HOLDOUT": val},
            )
            self.assertNotEqual(proc.returncode, 0, f"load_holdout succeeded unexpectedly for token={val!r}")
            self.assertIn("HoldoutSealedError", proc.stderr)

    def test_f03_quote_time_features_never_contain_forbidden_columns(self) -> None:
        from src.data import (
            ID_COL,
            POST_OUTCOME_COLUMNS,
            QUOTE_TIME_FEATURES,
            TARGET,
            TIMING_SUSPECT_COLUMNS,
        )

        forbidden = set(POST_OUTCOME_COLUMNS) | set(TIMING_SUSPECT_COLUMNS) | {ID_COL, TARGET}
        self.assertEqual(set(QUOTE_TIME_FEATURES) & forbidden, set())

    def test_f03_association_handles_all_missing_object_categorical_column(self) -> None:
        from src.checks import association_with_target

        df = pd.DataFrame(
            {
                "finance_settlement_code": pd.Series([np.nan] * 10, dtype=object),
                "agreed_rate_per_mile": np.linspace(2.0, 11.0, 10),
            }
        )
        res = association_with_target(df, ["finance_settlement_code"], n_perm=50, seed=0)
        self.assertEqual(res.loc["finance_settlement_code", "measure"], "eta_squared")
        self.assertAlmostEqual(float(res.loc["finance_settlement_code", "value"]), 0.0, places=6)
        self.assertAlmostEqual(float(res.loc["finance_settlement_code", "perm_p_value"]), 1.0, places=6)

    def test_f03_static_scan_confirms_no_executable_code_reads_holdout(self) -> None:
        root = h.project_root()
        for rel, tree in h.cached_ast_map().items():
            if not rel.startswith("src/"):
                continue
            raw = (root / rel).read_text(encoding="utf-8")
            self.assertFalse(h.ast_unseals_holdout(tree, raw), f"Holdout unseal detected in {rel}")
            if rel != "src/data.py":
                self.assertFalse(h.ast_calls_load_holdout(tree), f"load_holdout() called in {rel}")
                self.assertFalse(
                    h.code_opens_or_stats_holdout_csv(raw),
                    f"Holdout CSV access detected in {rel}",
                )
        nb = h.read_notebook_json()
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            code = h.cell_source_text(cell)
            tree = ast.parse(h.strip_notebook_magics(code))
            self.assertFalse(h.ast_unseals_holdout(tree, code), f"Holdout unseal in notebook cell {idx}")
            self.assertFalse(h.ast_calls_load_holdout(tree), f"load_holdout() in notebook cell {idx}")
            self.assertFalse(h.code_opens_or_stats_holdout_csv(code), f"Holdout CSV access in notebook cell {idx}")

    def test_f03_missing_train_csv_in_freight_data_dir_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            proc = h.run_python(
                ["-c", "from src.data import load_train; load_train()"],
                env_overrides={"FREIGHT_DATA_DIR": empty_dir},
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("FileNotFoundError", proc.stderr)

    # --- Feature 4 Boundaries (5 tests) ---

    def test_f04_hours_to_pickup_exact_2_0_boundary_classified_standard(self) -> None:
        from src.checks import audit
        from src.data import pickup_regime

        df = h.synthetic_train_dataframe(n_rows=4, seed=22)
        df["origin_market"] = "Southeast"
        df["destination_market"] = "Southeast"
        df["hours_to_pickup"] = [1.999, 2.0, 2.001, np.nan]
        self.assertEqual(pickup_regime(df).tolist(), ["urgent", "standard", "standard", "unknown"])
        a = audit(df)["value"]
        self.assertEqual(int(a["urgent loads (hours_to_pickup < 2)"]), 1)
        self.assertEqual(int(a["loads with hours_to_pickup missing"]), 1)

    def test_f04_duplicate_load_id_and_payload_duplicates_detected(self) -> None:
        from src.checks import audit

        base = h.synthetic_train_dataframe(n_rows=4, seed=31)
        # Ensure all 4 rows are distinct first
        base["load_weight_lbs"] = [10000.0, 20000.0, 30000.0, 40000.0]
        base["load_id"] = ["D1", "D1", "D2", "D3"]
        # Make row 3 identical to row 2 except load_id
        for col in base.columns:
            if col != "load_id":
                base.loc[3, col] = base.loc[2, col]
        a = audit(base)["value"]
        self.assertEqual(int(a["duplicate load_id"]), 1)
        self.assertEqual(int(a["duplicate rows ignoring load_id"]), 1)

    def test_f04_missingness_zero_and_hundred_percent_columns(self) -> None:
        from src.checks import missingness

        df = pd.DataFrame({"col_full": [1, 2, 3, 4], "col_empty": [np.nan, np.nan, np.nan, np.nan]})
        m = missingness(df)
        self.assertEqual(list(m.index), ["col_empty", "col_full"])
        self.assertEqual(int(m.loc["col_empty", "n_missing"]), 4)
        self.assertAlmostEqual(float(m.loc["col_empty", "pct_missing"]), 100.0, places=2)
        self.assertEqual(int(m.loc["col_full", "n_missing"]), 0)
        self.assertAlmostEqual(float(m.loc["col_full", "pct_missing"]), 0.0, places=2)

    def test_f04_lane_distance_single_lane_type_only_does_not_crash(self) -> None:
        from src.checks import lane_distance_by_lane_type

        df_same = pd.DataFrame(
            {
                "origin_market": ["Southeast", "Midwest"],
                "destination_market": ["Southeast", "Midwest"],
                "lane_distance_miles": [100.0, 250.0],
            }
        )
        out_same = lane_distance_by_lane_type(df_same)
        self.assertEqual(list(out_same.index), ["same market"])

        df_cross = pd.DataFrame(
            {
                "origin_market": ["Southeast", "Midwest"],
                "destination_market": ["Midwest", "Northeast"],
                "lane_distance_miles": [400.0, 800.0],
            }
        )
        out_cross = lane_distance_by_lane_type(df_cross)
        self.assertEqual(list(out_cross.index), ["cross market"])

    def test_f04_checks_uses_approved_dependencies_only(self) -> None:
        proc = h.run_python(
            [
                "-c",
                "import sys, src.checks; src.checks.main(); "
                "print('BAD:' + ','.join(m for m in ('scipy','sklearn','seaborn','pytest') if m in sys.modules))",
            ]
        )
        self.assertEqual(proc.returncode, 0, f"src.checks failed:\n{proc.stderr}")
        self.assertTrue(proc.stdout.strip().endswith("BAD:"), f"Forbidden module imported:\n{proc.stdout}")

    # --- Feature 5 Boundaries (5 tests) ---

    def test_f05_no_broken_repo_file_references(self) -> None:
        root = h.project_root()
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        md_links = re.findall(r"\[[^\]]+\]\(([^)#\s]+)\)", text)
        backtick_paths = re.findall(
            r"`((?:src|freight_load_pricing|reports|notebooks|tests)/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+)`",
            text,
        )
        for ref in set(md_links + backtick_paths):
            if ref.startswith(("http://", "https://", "mailto:")):
                continue
            if "holdout" in ref:
                continue
            target = h.dataset_package_path(ref) if ref.startswith("freight_load_pricing/") else root / ref
            self.assertTrue(target.exists(), f"Broken file reference in audit report: {ref}")

    def test_f05_no_ansi_escapes_tracebacks_or_machine_local_paths(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertNotIn("\x1b[", text)
        self.assertNotIn("Traceback (most recent call last)", text)
        self.assertNotRegex(text, r"(/Users/|/home/|C:\\\\Users\\\\)")

    def test_f05_never_recommends_zero_imputation_for_missing_values(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertNotRegex(text, r"(?i)(?<!not\s)(?<!never\s)(impute|fill|replace)\s+missing.{0,40}with\s+zero")
        self.assertRegex(
            text,
            r"(?i)(never|do\s+not|not)\s+(zero[-\s]?fill|fill.{0,25}zero|impute.{0,25}zero|treat.{0,25}as\s+zero)|not\s+zero",
        )

    def test_f05_documents_weak_univariate_quote_time_signal(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertIn("hours_to_pickup", text)
        self.assertRegex(text, r"(-0\.0576|-0\.06\b)")
        self.assertRegex(text, r"(0\.0170|0\.017|0\.02)")
        self.assertRegex(text, r"(?i)(weak|modest|low|leakage)")

    def test_f05_documents_reproducibility_seed_and_command(self) -> None:
        text = h.read_project_text("reports/01_problem_framing_and_data_audit.md")
        self.assertIn("src.checks", text)
        self.assertRegex(text, r"(?i)(seed\s*=\s*42|seed\s+42|`42`)")

    # --- Feature 6 Boundaries (5 tests) ---

    def test_f06_notebook_zero_tracebacks_or_sealed_errors_in_any_output(self) -> None:
        nb = h.read_notebook_json()
        for idx, cell in enumerate(nb["cells"]):
            for out in cell.get("outputs", []):
                self.assertNotEqual(out.get("output_type"), "error", f"Cell {idx} has error output")
            txt = h.cell_output_text(cell)
            self.assertNotIn("Traceback (most recent call last)", txt)
            self.assertNotIn("HoldoutSealedError", txt)

    def test_f06_notebook_no_unapproved_library_imports(self) -> None:
        nb = h.read_notebook_json()
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            code = h.strip_notebook_magics(h.cell_source_text(cell))
            tree = ast.parse(code)
            mods = h.imported_top_modules(tree)
            self.assertEqual(
                mods & h.FORBIDDEN_PACKAGES,
                set(),
                f"Forbidden imports in notebook cell {idx}: {mods & h.FORBIDDEN_PACKAGES}",
            )

    def test_f06_notebook_no_holdout_path_or_unseal_assignment(self) -> None:
        nb = h.read_notebook_json()
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            code = h.cell_source_text(cell)
            tree = ast.parse(h.strip_notebook_magics(code))
            self.assertFalse(h.ast_unseals_holdout(tree, code), f"Unseal in cell {idx}")
            self.assertFalse(h.ast_calls_load_holdout(tree), f"load_holdout in cell {idx}")
            self.assertFalse(h.code_opens_or_stats_holdout_csv(code), f"Holdout CSV access in cell {idx}")

    def test_f06_notebook_every_png_output_is_valid_nonempty_png(self) -> None:
        nb = h.read_notebook_json()
        pngs = h.notebook_png_outputs(nb)
        self.assertGreaterEqual(len(pngs), 3)
        for idx, b64_str in enumerate(pngs):
            raw = base64.b64decode(b64_str.strip(), validate=True)
            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG header at figure {idx}")
            self.assertGreater(len(raw), 1000, f"Suspiciously small PNG figure {idx}")

    def test_f06_notebook_portable_no_hardcoded_paths_and_respects_freight_data_dir(self) -> None:
        nb = h.read_notebook_json()
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            code = h.cell_source_text(cell)
            self.assertNotRegex(code, r"(/Users/|/home/|C:\\\\Users\\\\)", f"Hardcoded user path in cell {idx}")

        src_data_dir = Path(os.environ.get("FREIGHT_DATA_DIR", str(h.project_root() / "freight_load_pricing" / "data")))
        train_csv = src_data_dir / "freight_load_pricing_train.csv"
        self.assertTrue(train_csv.is_file(), f"Training CSV not found at {train_csv}")

        with tempfile.TemporaryDirectory() as tmp_data:
            shutil.copy2(train_csv, Path(tmp_data) / "freight_load_pricing_train.csv")
            proc, executed = h.run_jupyter_nbconvert(env_overrides={"FREIGHT_DATA_DIR": tmp_data})
        self.assertEqual(proc.returncode, 0, f"Isolated nbconvert failed:\n{proc.stderr}")
        self.assertIsNotNone(executed)
        assert executed is not None
        for idx, cell in enumerate(executed["cells"]):
            for out in cell.get("outputs", []):
                self.assertNotEqual(out.get("output_type"), "error", f"Error in isolated cell {idx}")


class TestTier2Boundaries07To12(unittest.TestCase):
    """Tier 2 boundary/negative tests for Features 7-12 (34 tests)."""

    # --- Feature 7 Boundaries (6 tests) ---

    def test_f07_spearman_rank_corr_pairwise_nan_dropping(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import spearman_rank_corr

        x = pd.Series([1.0, np.nan, 3.0, 4.0, 5.0])
        y = pd.Series([2.0, 100.0, np.nan, 8.0, 10.0])
        r = float(spearman_rank_corr(x, y))
        self.assertAlmostEqual(r, 1.0, places=6)

    def test_f07_spearman_rank_corr_constant_empty_and_all_nan(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import spearman_rank_corr

        cases = [
            (pd.Series([5.0, 5.0, 5.0, 5.0]), pd.Series([1.0, 2.0, 3.0, 4.0])),
            (pd.Series(dtype=float), pd.Series(dtype=float)),
            (pd.Series([np.nan, np.nan]), pd.Series([1.0, 2.0])),
        ]
        for x, y in cases:
            r = float(spearman_rank_corr(x, y))
            self.assertTrue(math.isnan(r) or r == 0.0, f"Expected nan or 0.0, got {r}")

    def test_f07_cramers_v_explicit_missing_category_handling(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import cramers_v

        x = pd.Series(["Southeast", "Southeast", None, None, "Midwest", "Midwest"])
        y = pd.Series(["A", "A", "B", "B", "C", "C"])
        v = float(cramers_v(x, y))
        self.assertTrue(math.isfinite(v))
        self.assertGreater(v, 0.5)

    def test_f07_cramers_v_degenerate_1x1_and_empty_tables(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import cramers_v

        cases = [
            (pd.Series(["A", "A", "A"]), pd.Series(["X", "X", "X"])),
            (pd.Series(["A"] * 4), pd.Series(["X", "Y", "X", "Y"])),
            (pd.Series(dtype=object), pd.Series(dtype=object)),
        ]
        for x, y in cases:
            v = float(cramers_v(x, y))
            self.assertTrue(math.isnan(v) or (0.0 <= v <= 1.0))

    def test_f07_spearman_rank_corr_non_default_index_and_single_row(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import spearman_rank_corr

        x = pd.Series([1.0, 2.0, 3.0], index=[10, 20, 30])
        y = pd.Series([2.0, 4.0, 6.0], index=[10, 20, 30])
        self.assertAlmostEqual(float(spearman_rank_corr(x, y)), 1.0, places=6)
        r1 = float(spearman_rank_corr(pd.Series([1.0]), pd.Series([2.0])))
        self.assertTrue(math.isnan(r1) or r1 == 0.0)

    def test_f07_notebook_re_executes_cleanly_end_to_end(self) -> None:
        rc, _, stderr, executed = h.cached_nbconvert_execution()
        self.assertEqual(rc, 0, f"Notebook re-execution failed:\n{stderr}")
        self.assertIsNotNone(executed)
        assert executed is not None
        for idx, cell in enumerate(executed["cells"]):
            for out in cell.get("outputs", []):
                self.assertNotEqual(out.get("output_type"), "error", f"Execution error in cell {idx}")

    # --- Feature 8 Boundaries (6 tests) ---

    def test_f08_rank_price_deviation_features_rejects_or_separates_explicit_leakage(self) -> None:
        h.ensure_project_on_syspath()
        from src.data import QUOTE_TIME_FEATURES, split_train_validation
        from src.eda import rank_price_deviation_features

        train_full, _ = split_train_validation(h.cached_train_df(include_post_outcome=True))
        mixed = QUOTE_TIME_FEATURES + ["finance_settlement_code", "carrier_bids_received"]
        try:
            res = rank_price_deviation_features(train_full, features=mixed)
        except ValueError:
            return
        # If returned instead of raising ValueError, must explicitly separate/flag non-quote-time status
        text_cols = [c for c in res.columns if not pd.api.types.is_numeric_dtype(res[c])]
        joined = " ".join(str(v).lower() for c in text_cols for v in res[c].tolist())
        self.assertRegex(joined, r"(leak|post|suspect|exclud|non[-\s]?quote|timing)")

    def test_f08_rank_price_deviation_features_constant_target_no_crash(self) -> None:
        h.ensure_project_on_syspath()
        from src.data import TARGET
        from src.eda import rank_price_deviation_features

        train, _ = h.cached_splits()
        train[TARGET] = 3.67
        res = rank_price_deviation_features(train)
        self.assertEqual(len(res), 8)
        for col in res.columns:
            if pd.api.types.is_numeric_dtype(res[col]):
                self.assertFalse(np.isinf(res[col].to_numpy(dtype=float)).any())

    def test_f08_rank_price_deviation_features_all_nan_feature_column(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import rank_price_deviation_features

        train, _ = h.cached_splits()
        train["load_weight_lbs"] = np.nan
        res = rank_price_deviation_features(train)
        self.assertEqual(len(res), 8)
        self.assertIn("load_weight_lbs", h.extract_feature_names_from_ranking(res))
        primary = h.extract_primary_ranking_series(res)
        self.assertGreaterEqual(int(np.isfinite(primary.to_numpy(dtype=float)).sum()), 7)

    def test_f08_rank_price_deviation_features_row_order_invariance(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import rank_price_deviation_features

        train, _ = h.cached_splits()
        shuffled = train.sample(frac=1.0, random_state=7).reset_index(drop=True)
        r1 = rank_price_deviation_features(train)
        r2 = rank_price_deviation_features(shuffled)
        self.assertEqual(h.extract_feature_names_from_ranking(r1), h.extract_feature_names_from_ranking(r2))
        p1 = h.extract_primary_ranking_series(r1).to_numpy(dtype=float)
        p2 = h.extract_primary_ranking_series(r2).to_numpy(dtype=float)
        np.testing.assert_allclose(p1, p2, atol=1e-6)

    def test_f08_rank_price_deviation_features_missing_target_or_unknown_feature_raises(self) -> None:
        h.ensure_project_on_syspath()
        from src.data import TARGET
        from src.eda import rank_price_deviation_features

        train, _ = h.cached_splits()
        with self.assertRaises((KeyError, ValueError)):
            rank_price_deviation_features(train.drop(columns=[TARGET]))
        with self.assertRaises((KeyError, ValueError)):
            rank_price_deviation_features(train, features=["nonexistent_col"])

    def test_f08_rank_price_deviation_features_custom_feature_subset(self) -> None:
        h.ensure_project_on_syspath()
        from src.eda import rank_price_deviation_features

        train, _ = h.cached_splits()
        res = rank_price_deviation_features(train, features=["hours_to_pickup", "shipper_tier"])
        self.assertEqual(len(res), 2)
        self.assertEqual(set(h.extract_feature_names_from_ranking(res)), {"hours_to_pickup", "shipper_tier"})

    # --- Feature 9 Boundaries (6 tests) ---

    def test_f09_split_alternate_seed_changes_assignment(self) -> None:
        from src.data import split_train_validation

        df = h.cached_train_df()
        t42, v42 = split_train_validation(df, seed=42)
        t99, v99 = split_train_validation(df, seed=99)
        expected = (h.dataset_facts().n_train, h.dataset_facts().n_valid)
        self.assertEqual((len(t42), len(v42)), expected)
        self.assertEqual((len(t99), len(v99)), expected)
        self.assertNotEqual(set(v42["load_id"]), set(v99["load_id"]))

    def test_f09_split_custom_valid_frac_extremes(self) -> None:
        from src.data import split_train_validation

        df = h.cached_train_df()
        t0, v0 = split_train_validation(df, valid_frac=0.0, seed=42)
        self.assertEqual((len(t0), len(v0)), (2400, 0))
        t1, v1 = split_train_validation(df, valid_frac=1.0, seed=42)
        self.assertEqual((len(t1), len(v1)), (0, 2400))
        th, vh = split_train_validation(df, valid_frac=0.5, seed=42)
        self.assertEqual(len(th) + len(vh), 2400)
        self.assertAlmostEqual(len(vh), 1200, delta=20)
        self.assertTrue(set(th["load_id"]).isdisjoint(set(vh["load_id"])))

    def test_f09_split_does_not_mutate_input_dataframe(self) -> None:
        from src.data import split_train_validation

        df = h.cached_train_df().sample(frac=1.0, random_state=5)
        snap = df.copy(deep=True)
        split_train_validation(df)
        pd.testing.assert_frame_equal(df, snap)

    def test_f09_split_post_outcome_excluded_by_default(self) -> None:
        train, valid = h.cached_splits()
        self.assertNotIn("finance_settlement_code", train.columns)
        self.assertNotIn("finance_settlement_code", valid.columns)

    def test_f09_split_tiny_dataframe_raises_value_error(self) -> None:
        from src.data import TARGET, split_train_validation

        tiny = h.cached_train_df().head(1)
        with self.assertRaises(ValueError):
            split_train_validation(tiny)
        const_df = h.cached_train_df().head(3)
        const_df[TARGET] = 3.67
        with self.assertRaises(ValueError):
            split_train_validation(const_df)

    def test_f09_split_succeeds_while_holdout_remains_sealed(self) -> None:
        from src.data import HoldoutSealedError, load_holdout

        train, valid = h.cached_splits()
        self.assertEqual((len(train), len(valid)), (h.dataset_facts().n_train, h.dataset_facts().n_valid))
        prev = os.environ.pop("FREIGHT_UNSEAL_HOLDOUT", None)
        try:
            with self.assertRaises(HoldoutSealedError):
                load_holdout()
        finally:
            if prev is not None:
                os.environ["FREIGHT_UNSEAL_HOLDOUT"] = prev

    # --- Feature 10 Boundaries (6 tests) ---

    def test_f10_predict_baseline_all_nan_row_fallback(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import fit_baseline, predict_baseline
        from src.data import QUOTE_TIME_FEATURES

        train, _ = h.cached_splits()
        model = fit_baseline(train)
        all_nan = pd.DataFrame([{col: np.nan for col in QUOTE_TIME_FEATURES}])
        preds = predict_baseline(model, all_nan)
        self.assertEqual(preds.shape, (1,))
        self.assertTrue(np.isfinite(preds[0]))
        self.assertGreater(float(preds[0]), 0.0)

    def test_f10_predict_baseline_unseen_categorical_levels_and_pairs(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import fit_baseline, predict_baseline

        train, _ = h.cached_splits()
        model = fit_baseline(train)
        unseen = pd.DataFrame(
            [
                {
                    "load_weight_lbs": 32000.0,
                    "lane_distance_miles": 650.0,
                    "hours_to_pickup": 18.0,
                    "origin_market": "Alaska",
                    "destination_market": "Hawaii",
                    "equipment_type": "SpaceShuttle",
                    "day_of_week_posted": "Funday",
                    "shipper_tier": "Platinum",
                },
                {
                    "load_weight_lbs": 25000.0,
                    "lane_distance_miles": 400.0,
                    "hours_to_pickup": 1.0,
                    "origin_market": "Texas Gulf",
                    "destination_market": "Mountain West",
                    "equipment_type": "Reefer",
                    "day_of_week_posted": "Monday",
                    "shipper_tier": "Enterprise",
                },
            ]
        )
        preds = predict_baseline(model, unseen)
        self.assertEqual(preds.shape, (2,))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertTrue(np.all(preds > 0.0))

    def test_f10_predict_baseline_zero_rows_and_extreme_numerics(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import fit_baseline, predict_baseline
        from src.data import QUOTE_TIME_FEATURES

        train, _ = h.cached_splits()
        model = fit_baseline(train)
        empty_df = pd.DataFrame(columns=QUOTE_TIME_FEATURES)
        preds_empty = predict_baseline(model, empty_df)
        self.assertEqual(preds_empty.shape, (0,))

        extreme_df = pd.DataFrame(
            [
                {
                    "load_weight_lbs": 0.0,
                    "lane_distance_miles": 0.5,
                    "hours_to_pickup": 0.0,
                    "origin_market": "Southeast",
                    "destination_market": "Southeast",
                    "equipment_type": "Dry Van",
                    "day_of_week_posted": "Monday",
                    "shipper_tier": "Enterprise",
                },
                {
                    "load_weight_lbs": 1e7,
                    "lane_distance_miles": 5e4,
                    "hours_to_pickup": 1e4,
                    "origin_market": "Northeast",
                    "destination_market": "Midwest",
                    "equipment_type": "Flatbed",
                    "day_of_week_posted": "Friday",
                    "shipper_tier": "SMB",
                },
            ]
        )
        preds_ext = predict_baseline(model, extreme_df)
        self.assertEqual(preds_ext.shape, (2,))
        self.assertTrue(np.all(np.isfinite(preds_ext)))
        self.assertTrue(np.all(preds_ext > 0.0))

    def test_f10_leakage_column_injection_raises_value_error(self) -> None:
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
        train_full, valid_full = split_train_validation(h.cached_train_df(include_post_outcome=True))

        # Missing required columns must raise KeyError/ValueError
        with self.assertRaises((KeyError, ValueError)):
            fit_baseline(train.drop(columns=[TARGET]))
        model = fit_baseline(train)
        with self.assertRaises((KeyError, ValueError)):
            predict_baseline(model, valid[QUOTE_TIME_FEATURES].drop(columns=["lane_distance_miles"]))

        # Optional features param validation (if exposed on fit_baseline or predict_baseline)
        fit_sig = inspect.signature(fit_baseline)
        for pname in ("features", "feature_cols"):
            if pname in fit_sig.parameters:
                for bad_col in POST_OUTCOME_COLUMNS + TIMING_SUSPECT_COLUMNS + [TARGET]:
                    with self.assertRaises(ValueError):
                        fit_baseline(train_full, **{pname: [bad_col]})
                    with self.assertRaises(ValueError):
                        fit_baseline(train_full, **{pname: QUOTE_TIME_FEATURES + [bad_col]})

        pred_sig = inspect.signature(predict_baseline)
        for pname in ("features", "feature_cols"):
            if pname in pred_sig.parameters:
                for bad_col in POST_OUTCOME_COLUMNS + TIMING_SUSPECT_COLUMNS + [TARGET]:
                    with self.assertRaises(ValueError):
                        predict_baseline(model, valid_full, **{pname: QUOTE_TIME_FEATURES + [bad_col]})

        # Direct finance_settlement_code DataFrame injection: must either raise ValueError or be 100% invariant
        base_preds = predict_baseline(model, valid[QUOTE_TIME_FEATURES])
        try:
            m_post = fit_baseline(train_full)
        except ValueError:
            return
        train_flipped = train_full.copy()
        train_flipped["finance_settlement_code"] = np.where(
            train_flipped["finance_settlement_code"] == "above_forecast",
            "at_or_below_forecast",
            "above_forecast",
        )
        m_flipped = fit_baseline(train_flipped)
        try:
            p_post = predict_baseline(m_post, valid_full)
            p_flip = predict_baseline(m_flipped, valid_full)
        except ValueError:
            return
        np.testing.assert_allclose(base_preds, p_post, atol=1e-12)
        np.testing.assert_allclose(base_preds, p_flip, atol=1e-12)

    def test_f10_evaluate_baseline_exact_threshold_boundary_and_invalid_inputs(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import MISPRICING_THRESHOLD_USD_PER_MILE, evaluate_baseline

        thresh = float(MISPRICING_THRESHOLD_USD_PER_MILE)
        y_true = np.array([5.0, 5.0])
        y_pred = np.array([5.0 + thresh, 5.0 + thresh + 1e-4])
        res = evaluate_baseline(y_true, y_pred, threshold=thresh)
        self.assertAlmostEqual(float(res["mispriced_pct"]), 50.0, places=6)

        with self.assertRaises(ValueError):
            evaluate_baseline(np.array([1.0, 2.0]), np.array([1.0]))
        with self.assertRaises(ValueError):
            evaluate_baseline(np.array([]), np.array([]))

    def test_f10_fit_and_predict_do_not_mutate_input_dataframes(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import fit_baseline, predict_baseline
        from src.data import QUOTE_TIME_FEATURES

        train, valid = h.cached_splits()
        train_copy = train.copy(deep=True)
        valid_qt = valid[QUOTE_TIME_FEATURES].copy(deep=True)
        valid_copy = valid_qt.copy(deep=True)
        model = fit_baseline(train)
        predict_baseline(model, valid_qt)
        pd.testing.assert_frame_equal(train, train_copy)
        pd.testing.assert_frame_equal(valid_qt, valid_copy)

    # --- Feature 11 Boundaries (5 tests) ---

    def test_f11_scorecard_no_unfinished_placeholders(self) -> None:
        text = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        self.assertNotRegex(text, r"\b(TODO|TBD|FIXME|XXX|PLACEHOLDER)\b")
        self.assertNotRegex(text, r"(?i)\[placeholder\]")

    def test_f11_scorecard_no_leakage_features_used_claims(self) -> None:
        text = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        for col in ("finance_settlement_code", "carrier_bids_received"):
            for line in text.splitlines():
                if col in line:
                    self.assertRegex(
                        line,
                        r"(?i)(exclud|not\s+use|never|leak|suspect|drop|ignor|prohibit|forbid|omit|post[-\s]?outcome|timing|without|avoid|instead\s+of|rather\s+than)",
                        f"Scorecard mentions {col} without exclusion context: {line}",
                    )

    def test_f11_scorecard_never_claims_holdout_evaluation(self) -> None:
        text = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        self.assertNotRegex(text, r"(?i)(evaluated\s+on\s+(the\s+)?holdout|holdout\s+(mae|rmse|score))")
        self.assertNotRegex(text, r"""(?im)^\s*(?:export\s+)?FREIGHT_UNSEAL_HOLDOUT\s*=\s*['"]?week4\b""")

    def test_f11_scorecard_metric_unit_pairing(self) -> None:
        text = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        self.assertRegex(text, r"(?is)(MAE.{0,60}(USD\s*/\s*mile|\$/mile)|RMSE.{0,60}(USD\s*/\s*mile|\$/mile))")

    def test_f11_scorecard_threshold_consistency_with_code(self) -> None:
        h.ensure_project_on_syspath()
        from src.baseline import MISPRICING_THRESHOLD_USD_PER_MILE

        thresh = float(MISPRICING_THRESHOLD_USD_PER_MILE)
        text = h.read_project_text("reports/03_heuristic_baseline_scorecard.md")
        nums = [float(x) for x in re.findall(r"\b\d+\.\d+\b", text)]
        self.assertTrue(
            any(abs(n - thresh) <= 1e-4 for n in nums),
            f"Scorecard threshold inconsistent with code constant {thresh}",
        )

    # --- Feature 12 Boundaries (5 tests) ---

    def test_f12_static_ast_and_text_scan_no_holdout_access_anywhere(self) -> None:
        root = h.project_root()
        for rel, tree in h.cached_ast_map().items():
            raw = (root / rel).read_text(encoding="utf-8")
            self.assertFalse(h.ast_unseals_holdout(tree, raw), f"Holdout unsealed in {rel}")
            if rel.startswith("src/") and rel != "src/data.py":
                self.assertFalse(h.ast_calls_load_holdout(tree), f"load_holdout called in {rel}")
                self.assertFalse(h.code_opens_or_stats_holdout_csv(raw), f"Holdout CSV access in {rel}")
            if rel == "tests/test_unit_repo.py":
                self.assertFalse(h.code_opens_or_stats_holdout_csv(raw), f"Holdout CSV opened in {rel}")

        nb = h.read_notebook_json()
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            code = h.cell_source_text(cell)
            tree = ast.parse(h.strip_notebook_magics(code))
            self.assertFalse(h.ast_unseals_holdout(tree, code), f"Holdout unsealed in notebook cell {idx}")
            self.assertFalse(h.ast_calls_load_holdout(tree), f"load_holdout in notebook cell {idx}")
            self.assertFalse(h.code_opens_or_stats_holdout_csv(code), f"Holdout CSV access in notebook cell {idx}")

        for md_rel in (
            "README.md",
            "reports/01_problem_framing_and_data_audit.md",
            "reports/03_heuristic_baseline_scorecard.md",
        ):
            md_text = h.read_project_text(md_rel)
            self.assertNotRegex(md_text, r"""(?im)^\s*(?:export\s+)?FREIGHT_UNSEAL_HOLDOUT\s*=\s*['"]?week4\b""")

    def test_f12_holdout_seal_rejects_invalid_unseal_env_values(self) -> None:
        for val in ("", "true", "1", "week3", "WEEK4", "week4 "):
            proc = h.run_python(
                ["-c", "from src.data import load_holdout; load_holdout()"],
                env_overrides={"FREIGHT_UNSEAL_HOLDOUT": val},
            )
            self.assertNotEqual(proc.returncode, 0, f"Unexpectedly unsealed for {val!r}")
            self.assertIn("HoldoutSealedError", proc.stderr)

    def test_f12_no_forbidden_dependencies_imported_in_src_or_tests(self) -> None:
        for rel, tree in h.cached_ast_map().items():
            mods = h.imported_top_modules(tree)
            bad = mods & h.FORBIDDEN_PACKAGES
            self.assertEqual(bad, set(), f"Forbidden import(s) {bad} in {rel}")

    def test_f12_no_stray_agent_metadata_in_project_root(self) -> None:
        root = h.project_root()
        self.assertFalse((root / ".agents").exists(), f"Stray .agents dir in {root}")
        self.assertFalse((root / "AGENTS.md").exists(), f"Stray AGENTS.md in {root}")
        self.assertFalse((root / "GEMINI.md").exists(), f"Stray GEMINI.md in {root}")

    def test_f12_readme_referenced_repo_paths_resolve_on_disk(self) -> None:
        root = h.project_root()
        readme = h.read_project_text("README.md")
        refs = re.findall(r"`((?:reports|notebooks|src|tests)/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+)`", readme)
        self.assertGreater(len(refs), 0)
        for ref in set(refs):
            self.assertTrue((root / ref).is_file(), f"README.md references missing file: {ref}")


if __name__ == "__main__":
    unittest.main()
