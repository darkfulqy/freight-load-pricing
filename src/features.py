"""Leakage-safe quote-time feature preprocessing for Week 2+ models.

Enforces the Week 1 data contract:
- Strictly accepts only columns from ``src.data.QUOTE_TIME_FEATURES``.
- Rejects post-outcome leakage (``finance_settlement_code``), timing-suspect
  columns (``carrier_bids_received``), identifiers, and the target.
- Fits numeric medians, standard-scaling moments, and categorical vocabularies
  strictly on training folds.
- Never zero-fills missing numeric inputs (imputes with train median plus an
  explicit binary missingness indicator).
- Handles unseen categories, empty inputs, and all-NaN rows without crashing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.data import (
    CATEGORICAL_FEATURES,
    ID_COL,
    NUMERIC_FEATURES,
    POST_OUTCOME_COLUMNS,
    QUOTE_TIME_FEATURES,
    TARGET,
    TIMING_SUSPECT_COLUMNS,
)

MISSING_SENTINEL = "<missing>"
QUOTE_NUMERIC_FEATURES: tuple[str, ...] = tuple(
    c for c in NUMERIC_FEATURES if c in QUOTE_TIME_FEATURES
)
QUOTE_CATEGORICAL_FEATURES: tuple[str, ...] = tuple(
    c for c in CATEGORICAL_FEATURES if c in QUOTE_TIME_FEATURES
)


def validate_quote_features(features: Sequence[str]) -> tuple[str, ...]:
    """Validate that all requested feature columns are legal quote-time inputs."""
    cols = tuple(features)
    if not cols:
        raise ValueError("Feature list cannot be empty.")
    allowed = set(QUOTE_TIME_FEATURES)
    forbidden = set(POST_OUTCOME_COLUMNS) | set(TIMING_SUSPECT_COLUMNS) | {TARGET, ID_COL}
    bad_forbidden = [c for c in cols if c in forbidden]
    if bad_forbidden:
        raise ValueError(
            f"Forbidden non-quote-time column(s) passed to preprocessor: {bad_forbidden}. "
            f"Allowed QUOTE_TIME_FEATURES: {list(QUOTE_TIME_FEATURES)}."
        )
    unknown = [c for c in cols if c not in allowed]
    if unknown:
        raise ValueError(
            f"Unknown feature column(s) passed to preprocessor: {unknown}. "
            f"Allowed QUOTE_TIME_FEATURES: {list(QUOTE_TIME_FEATURES)}."
        )
    if len(set(cols)) != len(cols):
        raise ValueError("Duplicate column names in feature list.")
    return cols


def _normalize_categorical(series: pd.Series) -> np.ndarray:
    """Convert a categorical Series to string array with explicit missing sentinel."""
    if len(series) == 0:
        return np.empty(0, dtype=object)
    is_na = series.isna().to_numpy()
    out = series.astype(object).to_numpy(copy=True)
    for idx in range(len(out)):
        if is_na[idx]:
            out[idx] = MISSING_SENTINEL
        else:
            val = str(out[idx]).strip()
            out[idx] = MISSING_SENTINEL if val == "" else val
    return out


@dataclass
class QuoteFeaturePreprocessor:
    """Deterministic, JSON-serializable tabular preprocessor for quote-time features.

    Parameters
    ----------
    features:
        Subset or full tuple of ``QUOTE_TIME_FEATURES``. Defaults to all 8.
    standardize_numeric:
        Whether to z-score standardize imputed numeric features (recommended for
        gradient descent conditioning; invariant for tree splits).
    add_missing_indicators:
        Whether to emit binary ``<col>__is_missing`` columns for numeric inputs.
    """

    features: tuple[str, ...] = tuple(QUOTE_TIME_FEATURES)
    standardize_numeric: bool = True
    add_missing_indicators: bool = True

    numeric_cols_: tuple[str, ...] = field(default=(), init=False)
    categorical_cols_: tuple[str, ...] = field(default=(), init=False)
    numeric_medians_: dict[str, float] = field(default_factory=dict, init=False)
    numeric_means_: dict[str, float] = field(default_factory=dict, init=False)
    numeric_stds_: dict[str, float] = field(default_factory=dict, init=False)
    categories_: dict[str, list[str]] = field(default_factory=dict, init=False)
    feature_names_: list[str] = field(default_factory=list, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.features = validate_quote_features(self.features)

    def fit(self, df: pd.DataFrame) -> QuoteFeaturePreprocessor:
        """Fit imputation, scaling, and category vocabularies on training data only."""
        missing_in_df = [c for c in self.features if c not in df.columns]
        if missing_in_df:
            raise ValueError(f"Training DataFrame missing required feature(s): {missing_in_df}")
        if len(df) == 0:
            raise ValueError("Cannot fit QuoteFeaturePreprocessor on an empty DataFrame.")

        self.numeric_cols_ = tuple(c for c in self.features if c in QUOTE_NUMERIC_FEATURES)
        self.categorical_cols_ = tuple(c for c in self.features if c in QUOTE_CATEGORICAL_FEATURES)

        self.numeric_medians_ = {}
        self.numeric_means_ = {}
        self.numeric_stds_ = {}
        self.categories_ = {}
        names: list[str] = []

        for col in self.numeric_cols_:
            raw = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            valid = raw[~np.isnan(raw)]
            if len(valid) == 0:
                raise ValueError(f"Numeric column '{col}' is entirely NaN in training data.")
            median_val = float(np.median(valid))
            imputed = np.where(np.isnan(raw), median_val, raw)
            mean_val = float(np.mean(imputed))
            std_val = float(np.std(imputed))
            if std_val <= 1e-12:
                std_val = 1.0
            self.numeric_medians_[col] = median_val
            self.numeric_means_[col] = mean_val
            self.numeric_stds_[col] = std_val
            names.append(col)
            if self.add_missing_indicators:
                names.append(f"{col}__is_missing")

        for col in self.categorical_cols_:
            vals = _normalize_categorical(df[col])
            levels = sorted(set(vals.tolist()))
            if MISSING_SENTINEL not in levels:
                levels.append(MISSING_SENTINEL)
                levels.sort()
            self.categories_[col] = levels
            for lvl in levels:
                names.append(f"{col}={lvl}")

        self.feature_names_ = names
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform a DataFrame into a float64 design matrix without mutating ``df``."""
        if not self.is_fitted_:
            raise RuntimeError("QuoteFeaturePreprocessor must be fitted before transform().")

        n_rows = len(df)
        n_cols = len(self.feature_names_)
        if n_rows == 0:
            return np.empty((0, n_cols), dtype=np.float64)

        X = np.zeros((n_rows, n_cols), dtype=np.float64)
        cursor = 0

        for col in self.numeric_cols_:
            if col in df.columns:
                raw = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            else:
                raw = np.full(n_rows, np.nan, dtype=float)
            is_missing = np.isnan(raw)
            imputed = np.where(is_missing, self.numeric_medians_[col], raw)
            if self.standardize_numeric:
                scaled = (imputed - self.numeric_means_[col]) / self.numeric_stds_[col]
            else:
                scaled = imputed
            X[:, cursor] = scaled
            cursor += 1
            if self.add_missing_indicators:
                X[:, cursor] = is_missing.astype(np.float64)
                cursor += 1

        for col in self.categorical_cols_:
            if col in df.columns:
                vals = _normalize_categorical(df[col])
            else:
                vals = np.full(n_rows, MISSING_SENTINEL, dtype=object)
            # Unseen levels gracefully map to all-zero indicators (base intercept fallback).
            for lvl in self.categories_[col]:
                X[:, cursor] = (vals == lvl).astype(np.float64)
                cursor += 1

        return X

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit on ``df`` and return its transformed design matrix."""
        return self.fit(df).transform(df)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted preprocessor state to JSON-compatible dictionary."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted QuoteFeaturePreprocessor.")
        return {
            "features": list(self.features),
            "standardize_numeric": bool(self.standardize_numeric),
            "add_missing_indicators": bool(self.add_missing_indicators),
            "numeric_cols": list(self.numeric_cols_),
            "categorical_cols": list(self.categorical_cols_),
            "numeric_medians": {k: float(v) for k, v in self.numeric_medians_.items()},
            "numeric_means": {k: float(v) for k, v in self.numeric_means_.items()},
            "numeric_stds": {k: float(v) for k, v in self.numeric_stds_.items()},
            "categories": {k: list(v) for k, v in self.categories_.items()},
            "feature_names": list(self.feature_names_),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> QuoteFeaturePreprocessor:
        """Reconstruct a fitted preprocessor from a serialized dictionary."""
        obj = cls(
            features=tuple(payload["features"]),
            standardize_numeric=bool(payload["standardize_numeric"]),
            add_missing_indicators=bool(payload["add_missing_indicators"]),
        )
        obj.numeric_cols_ = tuple(payload["numeric_cols"])
        obj.categorical_cols_ = tuple(payload["categorical_cols"])
        obj.numeric_medians_ = {k: float(v) for k, v in payload["numeric_medians"].items()}
        obj.numeric_means_ = {k: float(v) for k, v in payload["numeric_means"].items()}
        obj.numeric_stds_ = {k: float(v) for k, v in payload["numeric_stds"].items()}
        obj.categories_ = {k: list(v) for k, v in payload["categories"].items()}
        obj.feature_names_ = list(payload["feature_names"])
        obj.is_fitted_ = True
        return obj
