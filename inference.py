"""Inference utility for Iris species classification.

Prefers the self-contained scikit-learn Pipeline artifact
(`classification_pipeline.pkl`) so preprocessing and classification stay
coupled without relying on a shared `scaler.pkl`. Falls back gracefully to
legacy split artifacts (`classifier_svm.pkl` + `scaler.pkl`) when needed.
"""

from pathlib import Path
from typing import Optional, Sequence, Union

import joblib
import pandas as pd

FEATURE_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
DEFAULT_PIPELINE_PATH = Path("level_2_intermediate/models/classification_pipeline.pkl")
LEGACY_MODEL_PATH = Path("level_2_intermediate/models/classifier_svm.pkl")
LEGACY_SCALER_PATH = Path("level_2_intermediate/models/scaler.pkl")
LEGACY_ENCODER_PATH = Path("level_2_intermediate/models/label_encoder.pkl")


def _prepare_features_df(features: Sequence[float]) -> pd.DataFrame:
    """Validate a 4-feature Iris input sample and wrap it as a DataFrame."""
    values = list(features)
    if len(values) != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(FEATURE_NAMES)} features {FEATURE_NAMES}, got {len(values)}."
        )
    return pd.DataFrame([values], columns=FEATURE_NAMES)


def predict_sample(
    features: Sequence[float],
    pipeline_path: Union[str, Path] = DEFAULT_PIPELINE_PATH,
    legacy_model_path: Union[str, Path] = LEGACY_MODEL_PATH,
    legacy_scaler_path: Union[str, Path] = LEGACY_SCALER_PATH,
    legacy_encoder_path: Union[str, Path] = LEGACY_ENCODER_PATH,
) -> Union[str, int]:
    """Predict Iris species for a single sample.

    Parameters
    ----------
    features:
        Sequence of 4 numeric values:
        [sepal_length, sepal_width, petal_length, petal_width].
    pipeline_path:
        Path to the self-contained classification_pipeline.pkl artifact.
    legacy_model_path, legacy_scaler_path, legacy_encoder_path:
        Fallback paths for legacy split model artifacts.

    Raises
    ------
    FileNotFoundError
        If neither the self-contained pipeline nor legacy model + scaler exist.
    """
    features_df = _prepare_features_df(features)

    pipeline_file = Path(pipeline_path)
    if pipeline_file.exists():
        pipeline = joblib.load(pipeline_file)
        prediction = pipeline.predict(features_df)[0]
        return prediction.item() if hasattr(prediction, "item") else prediction

    model_file = Path(legacy_model_path)
    scaler_file = Path(legacy_scaler_path)
    encoder_file = Path(legacy_encoder_path)

    if model_file.exists() and scaler_file.exists():
        model = joblib.load(model_file)
        scaler = joblib.load(scaler_file)
        features_scaled = scaler.transform(features_df)
        prediction = model.predict(features_scaled)
        if encoder_file.exists():
            encoder = joblib.load(encoder_file)
            decoded = encoder.inverse_transform(prediction)[0]
            return decoded.item() if hasattr(decoded, "item") else decoded
        pred_val = prediction[0]
        return pred_val.item() if hasattr(pred_val, "item") else pred_val

    raise FileNotFoundError(
        "No Iris model artifacts found. Expected either "
        f"'{pipeline_file}' or legacy '{model_file}' + '{scaler_file}'. "
        "Run src/pipelines.py or the Level 2 Classification notebook first."
    )


def predict_iris(features: Sequence[float]) -> Optional[Union[str, int]]:
    """Backward-compatible wrapper around predict_sample."""
    try:
        return predict_sample(features)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return None


if __name__ == "__main__":
    sample_features = [5.9, 2.7, 4.2, 1.3]
    print("--- Iris Species Inference Tool ---")
    print(f"Input Features: {sample_features}")
    try:
        species = predict_sample(sample_features)
        print(f"Predicted Species: {species}")
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
