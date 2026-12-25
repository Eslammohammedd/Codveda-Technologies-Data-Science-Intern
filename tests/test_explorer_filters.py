"""Regression tests for Codveda explorer filtering edge cases (NaN preservation, constant cols, empty results)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.studio_helpers import apply_explorer_filters


def test_numeric_range_preserves_nan_by_default_and_excludes_when_opted_out():
    df = pd.DataFrame({"val": [1.0, 5.0, np.nan, 10.0], "cat": ["a", "b", "a", "c"]})
    kept = apply_explorer_filters(df, num_col="val", num_range=(1.0, 10.0), include_missing_numeric=True)
    assert len(kept) == 4
    dropped = apply_explorer_filters(df, num_col="val", num_range=(1.0, 10.0), include_missing_numeric=False)
    assert len(dropped) == 3
    assert dropped["val"].isna().sum() == 0


def test_categorical_search_constant_and_empty_filters():
    df = pd.DataFrame({"val": [5.0, 5.0, 5.0], "cat": ["alpha", "beta", "gamma"]})
    # Categorical filter
    cat_res = apply_explorer_filters(df, cat_col="cat", cat_values=["alpha", "gamma"])
    assert list(cat_res["cat"]) == ["alpha", "gamma"]
    # Empty category selection -> empty DataFrame
    empty_res = apply_explorer_filters(df, cat_col="cat", cat_values=[])
    assert empty_res.empty
    # Search filter
    search_res = apply_explorer_filters(df, search_query="BET")
    assert list(search_res["cat"]) == ["beta"]
