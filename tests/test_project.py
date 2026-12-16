import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import inference
from src.pipelines import (
    build_tabular_preprocessor,
    evaluate_time_series_split,
    train_classification_pipeline,
    train_nlp_pipeline,
    train_regression_pipeline,
)


def test_data_loading():
    """Test that the Iris dataset exists and contains expected columns."""
    path = REPO_ROOT / "level_2_intermediate" / "data" / "iris.csv"
    assert path.exists(), f"Dataset not found at {path}"

    df = pd.read_csv(path)
    assert not df.empty, "Dataset is empty"
    assert "species" in df.columns or "Species" in df.columns, "Target column missing"


def test_model_artifact_exists():
    """Check legacy Level 2 SVM artifact presence when models directory exists."""
    models_dir = REPO_ROOT / "level_2_intermediate" / "models"
    model_path = models_dir / "classifier_svm.pkl"
    if models_dir.exists():
        assert model_path.exists(), "SVM model artifact missing in models/ directory"


def test_build_tabular_preprocessor():
    """ColumnTransformer handles numeric and categorical features cleanly."""
    preprocessor = build_tabular_preprocessor(
        numeric_features=["num_a", "num_b"],
        categorical_features=["cat_a"],
    )
    df = pd.DataFrame(
        {
            "num_a": [1.0, np.nan, 3.0, 4.0],
            "num_b": [10.0, 20.0, 30.0, 40.0],
            "cat_a": ["x", "y", None, "x"],
        }
    )
    transformed = preprocessor.fit_transform(df)
    assert transformed.shape[0] == 4
    assert transformed.shape[1] == 4


def test_regression_pipeline_no_leakage(tmp_path):
    """Verify regression Pipeline splits before fitting imputer/scaler and saves artifact."""
    X_arr, y_arr = make_regression(
        n_samples=60, n_features=4, noise=1.5, random_state=42
    )
    X = pd.DataFrame(X_arr, columns=[f"f{i}" for i in range(4)])
    y = pd.Series(y_arr, name="target")

    # Inject a missing value and extreme test-split outlier to check zero leakage
    _, test_idx = train_test_split(range(len(X)), test_size=0.2, random_state=42)
    X.iloc[test_idx[0], 0] = np.nan
    X.iloc[test_idx[1], 1] = 10000.0

    out_model = tmp_path / "regression_pipeline.pkl"
    result = train_regression_pipeline(
        X, y, test_size=0.2, random_state=42, n_estimators=20, model_path=out_model
    )

    assert out_model.exists()
    assert result["train_size"] == 48
    assert result["test_size"] == 12
    assert list(result["pipeline"].named_steps.keys()) == ["imputer", "scaler", "model"]
    assert set(result["metrics"].keys()) == {"rmse", "mae", "r2"}
    assert result["metrics"]["rmse"] >= 0.0
    assert result["metrics"]["mae"] >= 0.0

    # Scaler mean must match training split only (not contaminated by test outlier 10000.0)
    X_train_expected, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    assert np.allclose(
        result["pipeline"].named_steps["scaler"].mean_,
        X_train_expected.fillna(X_train_expected.median()).mean().to_numpy(),
    )


def test_classification_pipeline_iris_and_no_leakage(tmp_path):
    """Verify stratified Iris classification Pipeline metrics and zero pre-split leakage."""
    df = pd.read_csv(REPO_ROOT / "level_2_intermediate" / "data" / "iris.csv")
    target_col = "species" if "species" in df.columns else "Species"
    feature_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    X = df[feature_cols]
    y = df[target_col]

    out_model = tmp_path / "classification_pipeline.pkl"
    result = train_classification_pipeline(
        X, y, test_size=0.2, random_state=42, model_path=out_model
    )

    assert out_model.exists()
    assert result["train_size"] + result["test_size"] == len(df)
    metrics = result["metrics"]
    assert metrics["accuracy"] >= 0.85
    assert metrics["macro_f1"] >= 0.85
    assert metrics["precision"] >= 0.85
    assert metrics["recall"] >= 0.85
    assert metrics["confusion_matrix"].shape == (3, 3)

    X_train_expected, _, _, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    assert np.allclose(
        result["pipeline"].named_steps["scaler"].mean_,
        X_train_expected.mean().to_numpy(),
    )


def test_nlp_pipeline_no_leakage(tmp_path):
    """Verify TF-IDF + LogisticRegression Pipeline learns vocabulary only on training data."""
    pos_samples = [
        "amazing product loved the quality and fast delivery",
        "excellent experience great value and wonderful support",
        "fantastic service highly recommend this awesome item",
        "super happy with purchase works brilliantly every day",
    ] * 4
    neg_samples = [
        "terrible quality broken on arrival very disappointed",
        "awful experience waste of money poor customer service",
        "horrible item stopped working immediately do not buy",
        "worst purchase ever defective cheap and frustrating",
    ] * 4
    texts = pos_samples + neg_samples
    labels = ["Positive"] * len(pos_samples) + ["Negative"] * len(neg_samples)

    _, test_idx = train_test_split(
        range(len(texts)), test_size=0.25, random_state=42, stratify=labels
    )
    texts[test_idx[0]] = texts[test_idx[0]] + " zzyzxleaktestword"

    out_model = tmp_path / "nlp_pipeline.pkl"
    result = train_nlp_pipeline(
        texts, labels, test_size=0.25, random_state=42, model_path=out_model
    )

    assert out_model.exists()
    assert list(result["pipeline"].named_steps.keys()) == ["tfidf", "model"]
    assert "zzyzxleaktestword" not in result["pipeline"].named_steps["tfidf"].vocabulary_
    assert result["metrics"]["accuracy"] >= 0.85
    assert result["metrics"]["macro_f1"] >= 0.85


def test_evaluate_time_series_split():
    """Verify chronological SARIMAX split never shuffles and returns RMSE/MAE."""
    t = np.arange(48, dtype=float)
    series = pd.Series(100.0 + 1.5 * t + 8.0 * np.sin(2 * np.pi * t / 12.0))

    result = evaluate_time_series_split(series, test_size=12)
    assert result["train_size"] == 36
    assert result["test_size"] == 12
    assert len(result["forecast"]) == 12
    assert np.allclose(result["test"].to_numpy(), series.iloc[-12:].to_numpy())
    assert result["metrics"]["rmse"] >= 0.0
    assert result["metrics"]["mae"] >= 0.0


def test_inference_pipeline_fallback_and_errors(tmp_path):
    """Test inference.py with saved Pipeline, legacy fallback, and error handling."""
    df = pd.read_csv(REPO_ROOT / "level_2_intermediate" / "data" / "iris.csv")
    target_col = "species" if "species" in df.columns else "Species"
    X = df[inference.FEATURE_NAMES]
    y = df[target_col]

    pipeline_path = tmp_path / "classification_pipeline.pkl"
    train_classification_pipeline(X, y, test_size=0.2, random_state=42, model_path=pipeline_path)

    pred = inference.predict_sample([5.1, 3.5, 1.4, 0.2], pipeline_path=pipeline_path)
    assert pred in set(y)

    with pytest.raises(ValueError):
        inference.predict_sample([5.1, 3.5], pipeline_path=pipeline_path)

    with pytest.raises(FileNotFoundError):
        inference.predict_sample(
            [5.1, 3.5, 1.4, 0.2],
            pipeline_path=tmp_path / "missing_pipeline.pkl",
            legacy_model_path=tmp_path / "missing_model.pkl",
            legacy_scaler_path=tmp_path / "missing_scaler.pkl",
        )

    # Verify graceful legacy fallback when pipeline artifact does not exist
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    legacy_svm = SVC(kernel="rbf", random_state=42).fit(X_scaled, y)
    legacy_model_path = tmp_path / "classifier_svm.pkl"
    legacy_scaler_path = tmp_path / "scaler.pkl"
    joblib.dump(legacy_svm, legacy_model_path)
    joblib.dump(scaler, legacy_scaler_path)

    legacy_pred = inference.predict_sample(
        [5.9, 2.7, 4.2, 1.3],
        pipeline_path=tmp_path / "absent_pipeline.pkl",
        legacy_model_path=legacy_model_path,
        legacy_scaler_path=legacy_scaler_path,
        legacy_encoder_path=tmp_path / "absent_encoder.pkl",
    )
    assert legacy_pred in set(y)
