"""Integration tests verifying Codveda streamlit_app.py uses src.studio_helpers."""

from __future__ import annotations

import ast
from pathlib import Path

from src.studio_helpers import load_registered_dataset, load_tracked_results

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_streamlit_app_imports_studio_helpers():
    source = (REPO_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "src.studio_helpers":
            imported.update(alias.name for alias in node.names)
    assert {"DATASET_REGISTRY", "load_registered_dataset", "load_tracked_results"}.issubset(imported)


def test_benchmark_table_reads_tracked_json():
    import streamlit_app

    tracked = load_tracked_results(REPO_ROOT)
    table = streamlit_app.build_benchmark_table(tracked)
    assert not table.empty
    assert "Task / Pipeline" in table.columns
    df, report = load_registered_dataset(REPO_ROOT, "Iris (Classification / EDA)")
    assert report.rows == len(df)
    assert report.is_valid is True
