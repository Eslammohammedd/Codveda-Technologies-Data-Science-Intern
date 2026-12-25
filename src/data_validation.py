"""Tabular dataset validation utilities for Codveda Data Science workflows."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import pandas as pd


@dataclass(frozen=True)
class TabularValidationReport:
    """Structured summary of tabular dataset quality checks."""

    rows: int
    cols: int
    missing_columns: List[str] = field(default_factory=list)
    duplicate_rows: int = 0
    null_counts: Dict[str, int] = field(default_factory=dict)
    is_valid: bool = True


def validate_tabular_dataframe(
    df: pd.DataFrame,
    required_columns: Sequence[str] | None = None,
    allow_empty: bool = False,
) -> TabularValidationReport:
    """Validate non-emptiness, required schema columns, duplicate rows, and null counts."""
    if df.empty and not allow_empty:
        raise ValueError("Input DataFrame is empty.")

    req = list(required_columns or [])
    missing_cols = [c for c in req if c not in df.columns]
    dup_count = int(df.duplicated().sum())
    nulls = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    return TabularValidationReport(
        rows=int(len(df)),
        cols=int(df.shape[1]),
        missing_columns=missing_cols,
        duplicate_rows=dup_count,
        null_counts=nulls,
        is_valid=len(missing_cols) == 0,
    )
