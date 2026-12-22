"""Leakage-free machine learning pipelines for the Codveda Data Science portfolio.

Every supervised workflow in this module splits the dataset BEFORE fitting any
preprocessing transformer (imputer, scaler, encoder, or TF-IDF vectorizer).
Models are saved as self-contained scikit-learn Pipeline artifacts so inference
never relies on a shared scaler.pkl that can be overwritten across tasks.
"""

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC


def _save_artifact(artifact: Any, model_path: Optional[Union[str, Path]]) -> Optional[str]:
    """Persist a fitted pipeline artifact to disk when a path is provided."""
    if model_path is None:
        return None
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return str(path)


def _normalize_missing_categorical(X: Any) -> Any:
    """Normalize Python None values to np.nan in categorical inputs for sklearn compatibility."""
    if isinstance(X, pd.DataFrame):
        return X.where(pd.notna(X), np.nan)
    arr = np.asarray(X, dtype=object)
    arr[pd.isna(arr)] = np.nan
    return arr


def build_tabular_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Optional[Sequence[str]] = None,
) -> ColumnTransformer:
    """Build a ColumnTransformer for numeric and optional categorical features.

    Numeric columns use median imputation + standard scaling.
    Categorical columns (when present) normalize None/NaN, then apply
    most-frequent imputation + one-hot encoding.
    """
    transformers: List[Tuple[str, Pipeline, List[str]]] = []

    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipeline, list(numeric_features)))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("normalize_missing", FunctionTransformer(_normalize_missing_categorical, validate=False)),
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", categorical_pipeline, list(categorical_features)))

    if not transformers:
        raise ValueError("At least one numeric or categorical feature must be provided.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def train_regression_pipeline(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 100,
    model_path: Optional[Union[str, Path]] = "level_2_intermediate/models/regression_pipeline.pkl",
) -> Dict[str, Any]:
    """Train and evaluate a leakage-free regression Pipeline.

    Splits data first, then fits median imputation, standard scaling, and
    RandomForestRegressor strictly on the training fold. Saves to a dedicated
    regression_pipeline.pkl so it never overwrites classification artifacts.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))
    saved_path = _save_artifact(pipeline, model_path)

    return {
        "pipeline": pipeline,
        "metrics": {"rmse": rmse, "mae": mae, "r2": r2},
        "model_path": saved_path,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "y_test": y_test,
        "y_pred": y_pred,
    }


def train_classification_pipeline(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray, Sequence[Any]],
    test_size: float = 0.2,
    random_state: int = 42,
    kernel: str = "rbf",
    C: float = 1.0,
    model_path: Optional[Union[str, Path]] = "level_2_intermediate/models/classification_pipeline.pkl",
) -> Dict[str, Any]:
    """Train and evaluate a leakage-free stratified classification Pipeline.

    Uses stratified train/test splitting first, then fits median imputation,
    standard scaling, and an SVM classifier inside a single Pipeline.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(kernel=kernel, C=C, probability=True, random_state=random_state)),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }
    saved_path = _save_artifact(pipeline, model_path)

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "model_path": saved_path,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "y_test": y_test,
        "y_pred": y_pred,
    }


def train_nlp_pipeline(
    texts: Iterable[str],
    labels: Sequence[Any],
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: Optional[int] = 1000,
    model_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Train and evaluate a leakage-free TF-IDF + LogisticRegression NLP Pipeline.

    Splits raw text documents BEFORE vectorization so TF-IDF vocabulary and
    IDF weights are learned strictly from the training fold.
    """
    texts_series = pd.Series(list(texts), dtype="object")
    labels_series = pd.Series(list(labels))
    min_class_count = int(labels_series.value_counts().min())
    stratify_target = labels_series if min_class_count >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        texts_series,
        labels_series,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(stop_words="english", max_features=max_features)),
            ("model", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }
    saved_path = _save_artifact(pipeline, model_path)

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "model_path": saved_path,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "y_test": y_test,
        "y_pred": y_pred,
    }


def evaluate_time_series_split(
    series: Union[pd.Series, Sequence[float]],
    test_size: Union[int, float] = 12,
    order: Tuple[int, int, int] = (1, 1, 1),
    seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 12),
) -> Dict[str, Any]:
    """Evaluate seasonal SARIMAX using a chronological train/test split.

    Never shuffles observations: trains on earlier timestamps and forecasts
    the trailing holdout window.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    ts = pd.Series(series).dropna().astype(float).reset_index(drop=True)
    if isinstance(test_size, float):
        if not 0.0 < test_size < 1.0:
            raise ValueError("Fractional test_size must be between 0 and 1.")
        n_test = max(1, int(round(len(ts) * test_size)))
    else:
        n_test = int(test_size)

    if n_test <= 0 or n_test >= len(ts):
        raise ValueError(f"Invalid test_size={test_size} for series of length {len(ts)}.")

    split_idx = len(ts) - n_test
    train = ts.iloc[:split_idx]
    test = ts.iloc[split_idx:]

    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted_model = model.fit(disp=False)
    forecast = pd.Series(fitted_model.forecast(steps=len(test))).reset_index(drop=True)
    actual = test.reset_index(drop=True)

    rmse = float(np.sqrt(mean_squared_error(actual, forecast)))
    mae = float(mean_absolute_error(actual, forecast))

    return {
        "metrics": {"rmse": rmse, "mae": mae},
        "train_size": len(train),
        "test_size": len(test),
        "forecast": forecast,
        "test": actual,
        "model": fitted_model,
    }


def compare_nlp_models_cv(
    texts: Iterable[str],
    labels: Sequence[Any],
    test_size: float = 0.2,
    random_state: int = 42,
    n_splits: int = 5,
) -> Dict[str, Any]:
    """Compare TF-IDF NLP models via StratifiedKFold CV on the training split only.

    Splits raw texts into train and held-out test sets first, runs StratifiedKFold
    cross-validation strictly on the training split to compare TF-IDF +
    LogisticRegression, LinearSVC (word 1-2 and char_wb 3-5 with balanced class
    weights), and ComplementNB, selects the best pipeline by CV Macro-F1, and
    evaluates once on the untouched test set.
    """
    texts_series = pd.Series(list(texts), dtype="object")
    labels_series = pd.Series(list(labels))
    min_class_count = int(labels_series.value_counts().min())
    stratify_target = labels_series if min_class_count >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        texts_series,
        labels_series,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    train_min_class = int(y_train.value_counts().min())
    effective_splits = min(n_splits, train_min_class)
    if effective_splits < 2:
        raise ValueError(
            f"Need at least 2 samples per class in training split for StratifiedKFold CV, got {train_min_class}."
        )

    cv = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)

    candidates: Dict[str, Pipeline] = {
        "tfidf_word_logreg": Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)),
                ("model", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "tfidf_word_linearsvc": Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)),
                ("model", LinearSVC(class_weight="balanced", random_state=random_state)),
            ]
        ),
        "tfidf_char_linearsvc": Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                ("model", LinearSVC(class_weight="balanced", random_state=random_state)),
            ]
        ),
        "tfidf_word_complement_nb": Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)),
                ("model", ComplementNB()),
            ]
        ),
    }

    cv_results: Dict[str, Dict[str, float]] = {}
    for name, candidate in candidates.items():
        scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="f1_macro")
        cv_results[name] = {
            "cv_macro_f1_mean": float(np.mean(scores)),
            "cv_macro_f1_std": float(np.std(scores)),
        }

    best_model_name = max(cv_results, key=lambda name: cv_results[name]["cv_macro_f1_mean"])
    best_pipeline = candidates[best_model_name]
    best_pipeline.fit(X_train, y_train)
    y_pred = best_pipeline.predict(X_test)

    test_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }

    return {
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "best_cv_macro_f1": cv_results[best_model_name]["cv_macro_f1_mean"],
        "cv_results": cv_results,
        "test_metrics": test_metrics,
        "metrics": test_metrics,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "n_splits": effective_splits,
        "y_test": y_test,
        "y_pred": y_pred,
    }
