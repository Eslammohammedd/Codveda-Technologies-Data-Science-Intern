"""Unit tests for src/data_validation.py."""
import numpy as np
import pandas as pd
import pytest
from src.data_validation import validate_tabular_dataframe


def test_validate_tabular_dataframe_detects_missing_cols_and_duplicates():
    df = pd.DataFrame({"a": [1, 1, np.nan], "b": ["x", "x", "y"]})
    rep = validate_tabular_dataframe(df, required_columns=["a", "b", "target"])
    assert rep.rows == 3
    assert rep.duplicate_rows == 1
    assert rep.null_counts == {"a": 1}
    assert rep.missing_columns == ["target"]
    assert rep.is_valid is False


def test_validate_tabular_dataframe_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        validate_tabular_dataframe(pd.DataFrame())
