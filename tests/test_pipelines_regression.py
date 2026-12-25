"""Regression tests for tabular preprocessing, missing values, unknown categories, and core pipelines."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipelines import (
    build_tabular_preprocessor,
    train_classification_pipeline,
    train_regression_pipeline,
)


def test_categorical_python_none_and_np_nan():
    """Preprocessor normalizes Python None and np.nan in categorical columns without error."""
    prep = build_tabular_preprocessor(numeric_features=["num"], categorical_features=["cat"])
    train_df = pd.DataFrame({"num": [1.0, 2.0, 3.0, 4.0], "cat": ["a", None, "a", np.nan]})
    out = prep.fit_transform(train_df)
    assert out.shape[0] == 4
    assert not np.isnan(out.toarray() if hasattr(out, "toarray") else out).any()


def test_categorical_valid_and_unknown_categories():
    """Unknown categories at inference time are handled cleanly without raising errors."""
    prep = build_tabular_preprocessor(numeric_features=["num"], categorical_features=["cat"])
    train_df = pd.DataFrame({"num": [1.0, 2.0, 3.0], "cat": ["red", "blue", "red"]})
    test_df = pd.DataFrame({"num": [2.5, 4.0], "cat": ["green", None]})
    prep.fit(train_df)
    out = prep.transform(test_df)
    arr = out.toarray() if hasattr(out, "toarray") else out
    assert arr.shape[0] == 2
    assert not np.isnan(arr).any()


def test_missing_numerical_values_imputed():
    """Missing numerical inputs are imputed using training-fold median."""
    prep = build_tabular_preprocessor(numeric_features=["x1", "x2"])
    train_df = pd.DataFrame({"x1": [10.0, 20.0, np.nan, 30.0], "x2": [1.0, np.nan, 3.0, 5.0]})
    out = prep.fit_transform(train_df)
    assert out.shape == (4, 2)
    assert not np.isnan(out).any()


def test_empty_feature_lists_raise_value_error():
    """Passing no numeric or categorical features raises ValueError."""
    with pytest.raises(ValueError, match="At least one numeric or categorical feature"):
        build_tabular_preprocessor(numeric_features=[], categorical_features=[])


def test_iris_and_house_price_prediction_behavior():
    """Existing Iris classification and House Price regression pipelines produce valid predictions."""
    ir = pd.read_csv(REPO_ROOT / "level_2_intermediate/data/iris.csv")
    res_ir = train_classification_pipeline(ir.iloc[:, :-1], ir.iloc[:, -1], model_path=None)
    assert res_ir["metrics"]["accuracy"] >= 0.90
    sample_pred = res_ir["pipeline"].predict(ir.iloc[:2, :-1])
    assert len(sample_pred) == 2

    hp = pd.read_csv(REPO_ROOT / "level_2_intermediate/data/house_prices.csv", sep=r"\s+", header=None)
    res_hp = train_regression_pipeline(hp.iloc[:, :-1], hp.iloc[:, -1], model_path=None)
    assert res_hp["metrics"]["r2"] >= 0.80
    hp_pred = res_hp["pipeline"].predict(hp.iloc[:2, :-1])
    assert len(hp_pred) == 2 and np.isfinite(hp_pred).all()
