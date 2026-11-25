"""Shared opaque-box helpers and read-only caches for tests/e2e/.

Note: Underscore-prefixed so `unittest discover -p "test_*.py"` ignores it.
Strictly stdlib + pandas/numpy/nbformat only (no scipy/sklearn/seaborn/pytest).
Never opens, reads, stats, or references freight_load_pricing_holdout.csv contents.
"""

from __future__ import annotations

import ast
import functools
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import nbformat
import numpy as np
import pandas as pd


def project_root() -> Path:
    """Resolve active project root (supports E2E_PROJECT_ROOT overlay testing)."""
    default_root = Path(__file__).resolve().parents[2]
    return Path(os.environ.get("E2E_PROJECT_ROOT", str(default_root))).resolve()


def project_root_str() -> str:
    return str(project_root())


def ensure_project_on_syspath() -> Path:
    root = project_root()
    root_s = str(root)
    if sys.path[0] != root_s:
        if root_s in sys.path:
            sys.path.remove(root_s)
        sys.path.insert(0, root_s)
    return root


ensure_project_on_syspath()


FORBIDDEN_PACKAGES = frozenset(
    {
        "scipy",
        "sklearn",
        "scikit-learn",
        "scikit_learn",
        "seaborn",
        "pytest",
        "xgboost",
        "lightgbm",
        "statsmodels",
    }
)


def run_python(
    args: list[str],
    *,
    cwd: Path | None = None,
    env_overrides: dict[str, str | None] | None = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess[str]:
    """Execute sys.executable in a subprocess with clean environment controls."""
    root = project_root()
    env = os.environ.copy()
    env.pop("FREIGHT_UNSEAL_HOLDOUT", None)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{root}{os.pathsep}{existing_pp}" if existing_pp else str(root)
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd or root),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def run_jupyter_nbconvert(
    notebook_rel_path: str = "notebooks/01_data_exploration.ipynb",
    *,
    env_overrides: dict[str, str | None] | None = None,
    timeout: int = 120,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any] | None]:
    """Execute a notebook via jupyter nbconvert into a temporary file (never --inplace)."""
    root = project_root()
    nb_path = root / notebook_rel_path
    jupyter_bin = Path(sys.executable).parent / "jupyter"
    cmd_base = [str(jupyter_bin)] if jupyter_bin.exists() else [sys.executable, "-m", "jupyter"]
    env = os.environ.copy()
    env.pop("FREIGHT_UNSEAL_HOLDOUT", None)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{root}{os.pathsep}{existing_pp}" if existing_pp else str(root)
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    with tempfile.TemporaryDirectory() as tmpdir:
        out_name = "executed_nb.ipynb"
        cmd = [
            *cmd_base,
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--output-dir",
            tmpdir,
            "--output",
            out_name,
            str(nb_path),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out_file = Path(tmpdir) / out_name
        parsed = None
        if out_file.is_file():
            parsed = json.loads(out_file.read_text(encoding="utf-8"))
        return proc, parsed


@functools.lru_cache(maxsize=8)
def _cached_train_raw(root_str: str, include_post_outcome: bool) -> pd.DataFrame:
    ensure_project_on_syspath()
    from src.data import load_train

    return load_train(include_post_outcome=include_post_outcome)


def cached_train_df(include_post_outcome: bool = False) -> pd.DataFrame:
    return _cached_train_raw(project_root_str(), include_post_outcome).copy(deep=True)


@functools.lru_cache(maxsize=4)
def _cached_splits_raw(root_str: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_project_on_syspath()
    from src.data import load_train, split_train_validation

    return split_train_validation(load_train())


def cached_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, va = _cached_splits_raw(project_root_str())
    return tr.copy(deep=True), va.copy(deep=True)


@functools.lru_cache(maxsize=16)
def _cached_text(root_str: str, rel_path: str) -> str:
    path = Path(root_str) / rel_path
    return path.read_text(encoding="utf-8")


def read_project_text(rel_path: str) -> str:
    return _cached_text(project_root_str(), rel_path)


@functools.lru_cache(maxsize=4)
def _cached_notebook_json(root_str: str, rel_path: str) -> dict[str, Any]:
    path = Path(root_str) / rel_path
    return json.loads(path.read_text(encoding="utf-8"))


def read_notebook_json(rel_path: str = "notebooks/01_data_exploration.ipynb") -> dict[str, Any]:
    return _cached_notebook_json(project_root_str(), rel_path)


@functools.lru_cache(maxsize=4)
def _cached_notebook_nbformat(root_str: str, rel_path: str) -> Any:
    path = Path(root_str) / rel_path
    return nbformat.read(path, as_version=4)


def read_notebook_nbformat(rel_path: str = "notebooks/01_data_exploration.ipynb") -> Any:
    return _cached_notebook_nbformat(project_root_str(), rel_path)


@functools.lru_cache(maxsize=4)
def _cached_nbconvert_exec(root_str: str, rel_path: str) -> tuple[int, str, str, dict[str, Any] | None]:
    proc, parsed = run_jupyter_nbconvert(rel_path)
    return proc.returncode, proc.stdout, proc.stderr, parsed


def cached_nbconvert_execution(
    rel_path: str = "notebooks/01_data_exploration.ipynb",
) -> tuple[int, str, str, dict[str, Any] | None]:
    return _cached_nbconvert_exec(project_root_str(), rel_path)


@functools.lru_cache(maxsize=4)
def _cached_checks_cli(root_str: str) -> tuple[int, str, str]:
    proc = run_python(["-m", "src.checks"])
    return proc.returncode, proc.stdout, proc.stderr


def cached_checks_cli() -> tuple[int, str, str]:
    return _cached_checks_cli(project_root_str())


@functools.lru_cache(maxsize=4)
def _cached_baseline_cli(root_str: str) -> tuple[int, str, str]:
    proc = run_python(["-m", "src.baseline"])
    return proc.returncode, proc.stdout, proc.stderr


def cached_baseline_cli() -> tuple[int, str, str]:
    return _cached_baseline_cli(project_root_str())


@functools.lru_cache(maxsize=4)
def _cached_ast_map(root_str: str) -> dict[str, ast.AST]:
    root = Path(root_str)
    out: dict[str, ast.AST] = {}
    src_dir = root / "src"
    if src_dir.is_dir():
        for py in sorted(src_dir.rglob("*.py")):
            rel = str(py.relative_to(root))
            out[rel] = ast.parse(py.read_text(encoding="utf-8"), filename=rel)
    unit_file = root / "tests" / "test_unit_repo.py"
    if unit_file.is_file():
        rel = str(unit_file.relative_to(root))
        out[rel] = ast.parse(unit_file.read_text(encoding="utf-8"), filename=rel)
    return out


def cached_ast_map() -> dict[str, ast.AST]:
    return _cached_ast_map(project_root_str())


def imported_top_modules(tree: ast.AST) -> set[str]:
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def strip_notebook_magics(src: str) -> str:
    lines = []
    for line in src.splitlines():
        s = line.lstrip()
        if s.startswith("%") or s.startswith("!"):
            continue
        lines.append(line)
    return "\n".join(lines)


def cell_source_text(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(src)
    return str(src)


def cell_output_text(cell: dict[str, Any]) -> str:
    parts: list[str] = []
    for out in cell.get("outputs", []):
        if "text" in out:
            t = out["text"]
            parts.append("".join(t) if isinstance(t, list) else str(t))
        if "evalue" in out:
            parts.append(str(out["evalue"]))
        if "traceback" in out:
            tb = out["traceback"]
            parts.append("\n".join(tb) if isinstance(tb, list) else str(tb))
        data = out.get("data", {})
        if isinstance(data, dict) and "text/plain" in data:
            tp = data["text/plain"]
            parts.append("".join(tp) if isinstance(tp, list) else str(tp))
    return "\n".join(parts)


def notebook_png_outputs(nb: dict[str, Any]) -> list[str]:
    pngs: list[str] = []
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if isinstance(data, dict) and "image/png" in data:
                val = data["image/png"]
                pngs.append("".join(val) if isinstance(val, list) else str(val))
    return pngs


def contains_non_english_prose(text: str) -> bool:
    """Detect CJK / Cyrillic / Arabic / Hangul prose characters."""
    return bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]", text))


def ast_unseals_holdout(tree: ast.AST, source_text: str) -> bool:
    """Check if code sets FREIGHT_UNSEAL_HOLDOUT to 'week4'."""
    if re.search(r"""FREIGHT_UNSEAL_HOLDOUT["']?\s*[:=]\s*["']week4["']""", source_text):
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Subscript):
                    sl = target.slice
                    key = sl.value if isinstance(sl, ast.Constant) else None
                    if key == "FREIGHT_UNSEAL_HOLDOUT":
                        if isinstance(node.value, ast.Constant) and node.value.value == "week4":
                            return True
    return False


def ast_calls_load_holdout(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "load_holdout":
                return True
            if isinstance(fn, ast.Attribute) and fn.attr == "load_holdout":
                return True
    return False


def code_opens_or_stats_holdout_csv(source_text: str, *, allow_data_py: bool = False) -> bool:
    """Detect executable code opening, reading, or stat'ing freight_load_pricing_holdout.csv."""
    if allow_data_py:
        return False
    io_pattern = re.compile(
        r"""(open|read_csv|read_text|read_bytes|stat|lstat|exists|is_file|Path)\s*\([^)\n]*freight_load_pricing_holdout\.csv"""
    )
    if io_pattern.search(source_text):
        return True
    for line in source_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if "freight_load_pricing_holdout.csv" in line and (
            "pd.read_csv" in line or "open(" in line or ".stat(" in line or "HOLDOUT_FILE" in line
        ):
            return True
    return False


def extract_feature_names_from_ranking(df: pd.DataFrame) -> list[str]:
    for col in ("feature", "column", "feature_name", "name"):
        if col in df.columns:
            return [str(v) for v in df[col].tolist()]
    return [str(v) for v in df.index.tolist()]


def extract_primary_ranking_series(df: pd.DataFrame) -> pd.Series:
    preferred = (
        "eta_squared_abs_dev",
        "abs_dev_eta_squared",
        "mad_reduction_pct",
        "abs_dev_r2",
        "eta_squared",
        "explanatory_power",
        "score",
    )
    for col in preferred:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            return df[col].astype(float)
    excluded = {"rank", "n", "n_valid", "n_missing", "missing_pct", "pct_missing", "perm_p_value", "p_value"}
    for col in df.columns:
        if str(col).lower() in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            return df[col].astype(float)
    raise AssertionError(f"No numeric primary ranking metric column found in {list(df.columns)}")


def scorecard_headline_numbers(text: str) -> list[float]:
    """Extract numeric values from scorecard lines excluding constant-median reference & slice rows."""
    kept: list[str] = []
    for line in text.splitlines():
        if re.search(
            r"(?i)(constant[-\s]?(?:train[-\s]?)?median|naive\s+(?:train[-\s]?)?median|median\s+reference|reference\s+median)",
            line,
        ):
            continue
        if re.match(r"(?i)^\s*\|\s*(?:standard|urgent|unknown)\b", line):
            continue
        if re.match(r"(?i)^\s*[-*]?\s*(?:standard|urgent|unknown)\s*(?:slice|:|\|)", line):
            continue
        kept.append(line)
    return [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", "\n".join(kept))]


def extract_overall_metrics(benchmark: dict[str, Any]) -> dict[str, float]:
    """Extract overall validation metrics dict {'n','mae','rmse','mispriced_pct','threshold'} from run_benchmark()."""
    required = {"mae", "rmse", "mispriced_pct"}

    def _walk(obj: Any) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        if isinstance(obj, dict):
            keys_lower = {str(k).lower(): k for k in obj.keys()}
            if required.issubset(keys_lower.keys()):
                norm = {k.lower(): float(obj[orig_k]) for k, orig_k in keys_lower.items() if isinstance(obj[orig_k], (int, float))}
                found.append(norm)
            for v in obj.values():
                found.extend(_walk(v))
        return found

    for pref_key in ("overall", "validation", "valid", "baseline", "metrics"):
        sub = benchmark.get(pref_key)
        if isinstance(sub, dict):
            candidates = _walk(sub)
            for c in candidates:
                if c.get("n") == 479 or len(candidates) == 1:
                    return c
    all_candidates = _walk(benchmark)
    for c in all_candidates:
        if c.get("n") == 479:
            return c
    if all_candidates:
        return all_candidates[0]
    raise AssertionError(f"Could not extract overall validation metrics from run_benchmark(): {benchmark!r}")


def synthetic_train_dataframe(n_rows: int = 120, seed: int = 7) -> pd.DataFrame:
    """Build a valid 12-column synthetic training DataFrame satisfying src.data/src.checks invariants."""
    rng = np.random.default_rng(seed)
    markets = ["Southeast", "Midwest", "Northeast", "Southwest", "Texas Gulf", "Mountain West"]
    equip = ["Reefer", "Dry Van", "Flatbed", "Step Deck", "Intermodal"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    tiers = ["Enterprise", "Mid-Market", "SMB", "Strategic"]

    df = pd.DataFrame(
        {
            "load_id": [f"SYN-{i:05d}" for i in range(n_rows)],
            "origin_market": rng.choice(markets, size=n_rows),
            "destination_market": rng.choice(markets, size=n_rows),
            "equipment_type": rng.choice(equip, size=n_rows),
            "load_weight_lbs": rng.uniform(10000.0, 44000.0, size=n_rows).round(0),
            "lane_distance_miles": rng.uniform(150.0, 2200.0, size=n_rows).round(0),
            "hours_to_pickup": rng.uniform(3.0, 96.0, size=n_rows).round(2),
            "day_of_week_posted": rng.choice(days, size=n_rows),
            "carrier_bids_received": rng.integers(0, 12, size=n_rows).astype(float),
            "shipper_tier": rng.choice(tiers, size=n_rows),
            "finance_settlement_code": rng.choice(["above_forecast", "at_or_below_forecast"], size=n_rows),
            "agreed_rate_per_mile": rng.uniform(1.10, 9.50, size=n_rows).round(2),
        }
    )
    # Include a few urgent rows and missingness like real dataset when large enough
    if n_rows > 7:
        df.loc[0:2, "hours_to_pickup"] = [0.8, 1.2, 1.8]
        df.loc[3:5, "hours_to_pickup"] = np.nan
        df.loc[6, "load_weight_lbs"] = np.nan
        df.loc[7, "origin_market"] = np.nan
    return df
