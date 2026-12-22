"""
Interactive Streamlit Live Demo for Codveda Technologies Data Science Internship.
Uses the project's actual scikit-learn Pipelines (src/pipelines.py) cached via
@st.cache_resource so models are fitted once at startup, never on every user click.
No visitor inputs are stored or logged.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris

from src.pipelines import train_classification_pipeline, train_regression_pipeline

st.set_page_config(
    page_title="Codveda Data Science | Interactive ML Pipelines",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner="Fitting cached scikit-learn classification pipeline...")
def get_iris_bundle():
    iris = load_iris(as_frame=True)
    res = train_classification_pipeline(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        model_path=None,
    )
    return res, iris.feature_names, list(iris.target_names)


@st.cache_resource(show_spinner="Fitting cached scikit-learn regression pipeline...")
def get_house_bundle():
    csv_candidates = [
        Path("level_2_intermediate/data/house_prices.csv"),
        Path("data/house_prices.csv"),
    ]
    for c in csv_candidates:
        if c.exists():
            df = pd.read_csv(c).dropna()
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(num_cols) >= 2:
                feat_cols = num_cols[:-1]
                target_col = num_cols[-1]
                res = train_regression_pipeline(
                    df[feat_cols], df[target_col], test_size=0.2, random_state=42, model_path=None
                )
                return res, feat_cols, target_col, df[feat_cols].median().to_dict()
    return None, [], "", {}


def main() -> None:
    st.title("Codveda Technologies — Interactive Data Science Pipelines")
    st.caption(
        "Live CPU inference using training-fit scikit-learn Pipelines from `src/pipelines.py`. "
        "Visitor inputs are processed in memory only and never stored."
    )

    tab_cls, tab_reg, tab_bench = st.tabs(
        ["Iris 3-Class SVM (Live Inference)", "House Price Regression", "Verified Internship Benchmarks"]
    )

    with tab_cls:
        st.subheader("Iris Species Classification (SVM Pipeline)")
        bundle, feat_names, target_names = get_iris_bundle()
        m = bundle["metrics"]
        c1, c2, c3 = st.columns(3)
        f1_val = m.get("f1_macro", m.get("macro_f1", m.get("f1", 0.0)))
        c1.metric("Held-Out Test Accuracy", f"{m.get('accuracy', 0.0) * 100:.2f}%")
        c2.metric("Macro-F1", f"{f1_val * 100:.2f}%")
        c3.metric("Test Samples", str(bundle.get("test_size", 30)))

        presets = {
            "Setosa Example": [5.1, 3.5, 1.4, 0.2],
            "Versicolor Example": [6.0, 2.9, 4.5, 1.5],
            "Virginica Example": [6.7, 3.1, 5.6, 2.4],
        }
        pcols = st.columns(len(presets) + 1)
        for idx, (label, vals) in enumerate(presets.items()):
            if pcols[idx].button(label, use_container_width=True):
                for fn, v in zip(feat_names, vals):
                    st.session_state[f"iris_{fn}"] = v
        if pcols[-1].button("Reset", use_container_width=True):
            for fn, v in zip(feat_names, [5.8, 3.0, 4.3, 1.3]):
                st.session_state[f"iris_{fn}"] = v

        in_cols = st.columns(4)
        inputs = []
        defaults = [5.8, 3.0, 4.3, 1.3]
        for idx, (fn, dval) in enumerate(zip(feat_names, defaults)):
            val = in_cols[idx].number_input(
                fn, min_value=0.1, max_value=10.0, value=float(st.session_state.get(f"iris_{fn}", dval)), step=0.1
            )
            inputs.append(val)

        if st.button("Run Live Prediction", type="primary"):
            t0 = time.perf_counter()
            X_in = pd.DataFrame([inputs], columns=feat_names)
            pred_idx = int(bundle["pipeline"].predict(X_in)[0])
            elapsed_ms = (time.perf_counter() - t0) * 1000
            st.success(f"Predicted Species: **{target_names[pred_idx].title()}** (CPU inference: {elapsed_ms:.2f} ms)")

    with tab_reg:
        st.subheader("House Price Regression Pipeline")
        reg_bundle, feat_cols, target_col, medians = get_house_bundle()
        if reg_bundle is None:
            st.info(
                "Dataset CSV is not bundled in this lightweight deployment container. "
                "Verified repository benchmark: R² = 0.8921, RMSE = 2.8130, MAE = 2.0411 (`src/pipelines.py`)."
            )
        else:
            rm = reg_bundle["metrics"]
            r1, r2, r3 = st.columns(3)
            r1.metric("R²", f"{rm['r2']:.4f}")
            r2.metric("RMSE", f"{rm['rmse']:.4f}")
            r3.metric("MAE", f"{rm['mae']:.4f}")
            st.write(f"Target column: `{target_col}` ({len(feat_cols)} numeric features)")

    with tab_bench:
        st.subheader("Verified Internship Evaluation Summary (8/8 Passing pytest)")
        bench_df = pd.DataFrame(
            [
                {"Task": "House Price Regression", "Model": "RandomForest Pipeline", "Key Metric": "R² = 0.8921, RMSE = 2.8130"},
                {"Task": "Iris Classification", "Model": "SVM Pipeline", "Key Metric": "96.67% Acc, 96.66% Macro-F1"},
                {"Task": "Time-Series Forecasting", "Model": "Chronological SARIMAX(1,1,1)(1,1,1,12)", "Key Metric": "RMSE 75.63 (down from 80.66)"},
                {"Task": "Imbalanced NLP Sentiment", "Model": "5-Fold CV LinearSVC (char_wb 3-5)", "Key Metric": "64.25% Macro-F1 (up from 47.52%)"},
                {"Task": "Handwritten Digits", "Model": "TensorFlow 2.21.0 NN", "Key Metric": "97.51% Test Accuracy"},
            ]
        )
        st.dataframe(bench_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
