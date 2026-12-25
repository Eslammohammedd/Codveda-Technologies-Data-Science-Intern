"""Reproducible CPU evaluation runner for the Codveda Data Science portfolio.

Generates tracked evaluation artifacts:
  - results/results_summary.json
  - results/evaluation_config.json
  - results/evaluation_metrics.csv
"""
from __future__ import annotations

import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import sklearn
import statsmodels

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipelines import (
    compare_nlp_models_cv,
    evaluate_time_series_split,
    train_classification_pipeline,
    train_regression_pipeline,
)


def run_all_evaluations() -> Dict[str, Any]:
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. House Price Regression
    hp = pd.read_csv(REPO_ROOT / "level_2_intermediate/data/house_prices.csv", sep=r"\s+", header=None)
    res_hp = train_regression_pipeline(hp.iloc[:, :-1], hp.iloc[:, -1], test_size=0.2, random_state=42, n_estimators=100, model_path=None)

    # 2. Iris Classification
    ir = pd.read_csv(REPO_ROOT / "level_2_intermediate/data/iris.csv")
    res_ir = train_classification_pipeline(ir.iloc[:, :-1], ir.iloc[:, -1], test_size=0.2, random_state=42, kernel="rbf", C=1.0, model_path=None)

    # 3. Airline Passengers Time-Series Forecasting (chronological 120/24 split)
    ap = pd.read_csv(REPO_ROOT / "level_3_advanced/data/airline_passengers.csv")
    res_ts = evaluate_time_series_split(ap.iloc[:, 1], test_size=24, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))

    # 4. Imbalanced Sentiment NLP (8 classes with >= 15 samples, stratified 80/20 + 5-fold CV on train only)
    sr = pd.read_csv(REPO_ROOT / "level_3_advanced/data/sentiment_reviews.csv").dropna(subset=["Text", "Sentiment"])
    sr["Sentiment"] = sr["Sentiment"].astype(str).str.strip()
    vc = sr["Sentiment"].value_counts()
    keep_classes = vc[vc >= 15].index.tolist()
    sr_sub = sr[sr["Sentiment"].isin(keep_classes)].copy()
    res_nlp = compare_nlp_models_cv(sr_sub["Text"], sr_sub["Sentiment"], test_size=0.2, random_state=42, n_splits=5)

    config = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "packages": {
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "statsmodels": statsmodels.__version__,
        },
        "random_state": 42,
        "preprocessing_policy": "Train/test split performed prior to fitting all imputers, scalers, encoders, and TF-IDF vectorizers.",
        "tasks": {
            "house_price_regression": {"dataset": "level_2_intermediate/data/house_prices.csv", "rows": int(len(hp)), "split": "80/20 random_state=42", "model": "RandomForestRegressor(n_estimators=100)"},
            "iris_classification": {"dataset": "level_2_intermediate/data/iris.csv", "rows": int(len(ir)), "split": "80/20 stratified random_state=42", "model": "SVC(kernel='rbf', C=1.0)"},
            "airline_sarimax": {"dataset": "level_3_advanced/data/airline_passengers.csv", "rows": int(len(ap)), "split": "chronological 120/24", "model": "SARIMAX(1,1,1)(1,1,1,12)"},
            "sentiment_nlp_cv": {"dataset": "level_3_advanced/data/sentiment_reviews.csv", "filtered_rows": int(len(sr_sub)), "min_samples_per_class": 15, "num_classes": len(keep_classes), "split": "80/20 stratified + 5-fold CV on train", "selected_model": res_nlp["best_model_name"]},
        },
    }

    summary = {
        "generated_utc": config["generated_utc"],
        "environment": config["packages"],
        "evaluations": {
            "house_price_regression": {
                "train_size": res_hp["train_size"],
                "test_size": res_hp["test_size"],
                "r2": round(res_hp["metrics"]["r2"], 4),
                "rmse": round(res_hp["metrics"]["rmse"], 4),
                "mae": round(res_hp["metrics"]["mae"], 4),
            },
            "iris_classification": {
                "train_size": res_ir["train_size"],
                "test_size": res_ir["test_size"],
                "accuracy": round(res_ir["metrics"]["accuracy"], 4),
                "macro_f1": round(res_ir["metrics"]["macro_f1"], 4),
                "precision": round(res_ir["metrics"]["precision"], 4),
                "recall": round(res_ir["metrics"]["recall"], 4),
            },
            "airline_sarimax": {
                "train_size": res_ts["train_size"],
                "test_size": res_ts["test_size"],
                "rmse": round(res_ts["metrics"]["rmse"], 4),
                "mae": round(res_ts["metrics"]["mae"], 4),
            },
            "sentiment_nlp_cv": {
                "train_size": res_nlp["train_size"],
                "test_size": res_nlp["test_size"],
                "num_classes": len(keep_classes),
                "selected_model": res_nlp["best_model_name"],
                "cv_macro_f1": round(res_nlp["best_cv_macro_f1"], 4),
                "test_accuracy": round(res_nlp["test_metrics"]["accuracy"], 4),
                "test_macro_f1": round(res_nlp["test_metrics"]["macro_f1"], 4),
            },
        },
    }

    (results_dir / "evaluation_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (results_dir / "results_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    csv_rows: List[Dict[str, Any]] = [
        {"task": "house_price_regression", "metric": "r2", "value": summary["evaluations"]["house_price_regression"]["r2"], "train_size": res_hp["train_size"], "test_size": res_hp["test_size"]},
        {"task": "house_price_regression", "metric": "rmse", "value": summary["evaluations"]["house_price_regression"]["rmse"], "train_size": res_hp["train_size"], "test_size": res_hp["test_size"]},
        {"task": "house_price_regression", "metric": "mae", "value": summary["evaluations"]["house_price_regression"]["mae"], "train_size": res_hp["train_size"], "test_size": res_hp["test_size"]},
        {"task": "iris_classification", "metric": "accuracy", "value": summary["evaluations"]["iris_classification"]["accuracy"], "train_size": res_ir["train_size"], "test_size": res_ir["test_size"]},
        {"task": "iris_classification", "metric": "macro_f1", "value": summary["evaluations"]["iris_classification"]["macro_f1"], "train_size": res_ir["train_size"], "test_size": res_ir["test_size"]},
        {"task": "airline_sarimax", "metric": "rmse", "value": summary["evaluations"]["airline_sarimax"]["rmse"], "train_size": res_ts["train_size"], "test_size": res_ts["test_size"]},
        {"task": "airline_sarimax", "metric": "mae", "value": summary["evaluations"]["airline_sarimax"]["mae"], "train_size": res_ts["train_size"], "test_size": res_ts["test_size"]},
        {"task": "sentiment_nlp_cv", "metric": "cv_macro_f1", "value": summary["evaluations"]["sentiment_nlp_cv"]["cv_macro_f1"], "train_size": res_nlp["train_size"], "test_size": res_nlp["test_size"]},
        {"task": "sentiment_nlp_cv", "metric": "test_macro_f1", "value": summary["evaluations"]["sentiment_nlp_cv"]["test_macro_f1"], "train_size": res_nlp["train_size"], "test_size": res_nlp["test_size"]},
        {"task": "sentiment_nlp_cv", "metric": "test_accuracy", "value": summary["evaluations"]["sentiment_nlp_cv"]["test_accuracy"], "train_size": res_nlp["train_size"], "test_size": res_nlp["test_size"]},
    ]
    with (results_dir / "evaluation_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "metric", "value", "train_size", "test_size"])
        writer.writeheader()
        writer.writerows(csv_rows)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_all_evaluations()
