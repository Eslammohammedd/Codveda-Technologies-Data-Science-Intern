"""Unit tests for src/studio_helpers.py without starting Streamlit."""
from pathlib import Path
import pytest
from src.studio_helpers import DATASET_REGISTRY, load_registered_dataset, load_tracked_results

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_all_registered_datasets():
    for label in DATASET_REGISTRY:
        df, rep = load_registered_dataset(REPO_ROOT, label)
        assert rep.rows > 0 and rep.cols > 0
        assert len(df) == rep.rows


def test_load_unknown_dataset_raises():
    with pytest.raises(KeyError):
        load_registered_dataset(REPO_ROOT, "Nonexistent Dataset")


def test_load_tracked_results_matches_schema():
    res = load_tracked_results(REPO_ROOT)
    evals = res["evaluations"]
    assert set(evals.keys()) == {"house_price_regression", "iris_classification", "airline_sarimax", "sentiment_nlp_cv"}
    assert evals["house_price_regression"]["r2"] > 0.85
    assert evals["iris_classification"]["accuracy"] > 0.90
