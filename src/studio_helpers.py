"""UI-independent helpers for the Codveda Data Science Studio."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from src.data_validation import TabularValidationReport, validate_tabular_dataframe

DATASET_REGISTRY: Dict[str, Tuple[str, Dict[str, Any]]] = {
    "Iris (Classification / EDA)": ("level_2_intermediate/data/iris.csv", {}),
    "House Prices (Regression)": ("level_2_intermediate/data/house_prices.csv", {"sep": r"\s+", "header": None}),
    "Airline Passengers (Time Series)": ("level_3_advanced/data/airline_passengers.csv", {}),
    "Sentiment Reviews (NLP)": ("level_3_advanced/data/sentiment_reviews.csv", {}),
}


def load_registered_dataset(repo_root: Path, label: str) -> Tuple[pd.DataFrame, TabularValidationReport]:
    """Load a bundled repository dataset and run tabular validation."""
    if label not in DATASET_REGISTRY:
        raise KeyError(f"Unknown dataset label: {label}")
    rel_path, kwargs = DATASET_REGISTRY[label]
    full_path = repo_root / rel_path
    if not full_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {full_path}")
    df = pd.read_csv(full_path, **kwargs)
    if kwargs.get("header") is None:
        df.columns = [f"feature_{i}" for i in range(df.shape[1] - 1)] + ["target"]
    report = validate_tabular_dataframe(df)
    return df, report


def load_tracked_results(repo_root: Path) -> Dict[str, Any]:
    """Load machine-readable tracked evaluation summary from results/results_summary.json."""
    summary_path = repo_root / "results" / "results_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing tracked results artifact: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def apply_explorer_filters(
    df: pd.DataFrame,
    search_query: str = "",
    cat_col: str | None = None,
    cat_values: list[str] | None = None,
    num_col: str | None = None,
    num_range: Tuple[float, float] | None = None,
    include_missing_numeric: bool = True,
) -> pd.DataFrame:
    """Apply consistent search, categorical, and NaN-safe numeric range filters to a DataFrame.

    When ``include_missing_numeric`` is True (default), rows with NaN in ``num_col`` are
    preserved rather than silently dropped by the default full-range slider.
    """
    filtered = df.copy()
    if search_query and search_query.strip():
        q = search_query.strip().lower()
        mask = filtered.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
        filtered = filtered[mask]

    if cat_col and cat_col in filtered.columns and cat_values is not None:
        if len(cat_values) == 0:
            return filtered.iloc[0:0]
        filtered = filtered[filtered[cat_col].astype(str).isin(set(cat_values))]

    if num_col and num_col in filtered.columns and num_range is not None:
        lo, hi = num_range
        in_range = (filtered[num_col] >= lo) & (filtered[num_col] <= hi)
        if include_missing_numeric:
            filtered = filtered[in_range | filtered[num_col].isna()]
        else:
            filtered = filtered[in_range]

    return filtered
