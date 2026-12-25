"""
Codveda Technologies — Interactive Data Science Studio (UI Redesign v2)

Integrates:
- ``src.studio_helpers`` for validated repository dataset loading and tracked
  ``results/results_summary.json`` benchmark ingestion (no hardcoded metrics).
- ``src.pipelines`` for cached scikit-learn classification & regression pipelines.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris

from src.pipelines import train_classification_pipeline, train_regression_pipeline
from src.studio_helpers import DATASET_REGISTRY, load_registered_dataset, load_tracked_results

REPO_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Codveda Data Science Studio | Interactive ML Pipelines",
    layout="wide",
)

STUDIO_CSS = """
<style>
  .stApp { background-color: #FFFFFF; color: #111827; }
  h1, h2, h3 { color: #111827 !important; font-family: 'Segoe UI', system-ui, sans-serif; letter-spacing: -0.02em; }
  p, li, label, span { color: #1F2937; }
  div[data-testid="stMetric"] {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #1D4ED8;
    border-radius: 8px;
    padding: 12px 14px;
  }
  div[data-testid="stMetricValue"] { color: #111827 !important; font-weight: 700; }
  div[data-testid="stMetricLabel"] { color: #475569 !important; font-weight: 600; }
  .studio-header {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #1D4ED8;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 14px;
  }
  .stButton > button[kind="primary"] {
    background-color: #1D4ED8;
    border-color: #1D4ED8;
    color: #FFFFFF;
    font-weight: 600;
  }
</style>
"""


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
    try:
        df, report = load_registered_dataset(REPO_ROOT, "House Prices (Regression)")
    except FileNotFoundError:
        return None, [], "", {}, None
    df_clean = df.dropna()
    num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) < 2:
        return None, [], "", {}, report
    feat_cols = num_cols[:-1]
    target_col = num_cols[-1]
    res = train_regression_pipeline(
        df_clean[feat_cols], df_clean[target_col], test_size=0.2, random_state=42, model_path=None
    )
    return res, feat_cols, target_col, df_clean[feat_cols].median().to_dict(), report


def build_benchmark_table(summary: Dict[str, Any]) -> pd.DataFrame:
    """Format tracked ``results/results_summary.json`` into a clean display table."""
    rows = []
    for task_key, payload in summary.items():
        if isinstance(payload, dict):
            metric_parts = [
                f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                for k, v in payload.items()
                if k not in {"notes", "dataset"}
            ]
            rows.append(
                {
                    "Task / Pipeline": task_key.replace("_", " ").title(),
                    "Verified Metrics (Tracked JSON)": " | ".join(metric_parts[:5]),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    st.markdown(STUDIO_CSS, unsafe_allow_html=True)
    st.title("Codveda Technologies — Interactive Data Science Studio")
    st.markdown(
        '<div class="studio-header">'
        "Interactive dataset validation, exploratory distributions, and live CPU scikit-learn pipelines "
        "backed by <code>src/studio_helpers.py</code>, <code>src/data_validation.py</code>, and tracked "
        "<code>results/results_summary.json</code>. Visitor inputs remain strictly in memory."
        "</div>",
        unsafe_allow_html=True,
    )

    tab_explore, tab_cls, tab_reg, tab_bench = st.tabs(
        [
            "Dataset Explorer & Quality",
            "Iris 3-Class SVM (Live)",
            "House Price Regression (Live)",
            "Tracked Benchmarks (JSON)",
        ]
    )

    with tab_explore:
        st.subheader("Validated Dataset Explorer")
        dataset_label = st.selectbox("Select bundled repository dataset", list(DATASET_REGISTRY.keys()))
        try:
            df, report = load_registered_dataset(REPO_ROOT, dataset_label)
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Rows", str(report.rows))
            q2.metric("Columns", str(report.cols))
            q3.metric("Missing Cells", str(sum(report.null_counts.values())))
            q4.metric("Duplicate Rows", str(report.duplicate_rows))

            col_meta = pd.DataFrame(
                {
                    "Column": df.columns,
                    "Dtype": [str(dt) for dt in df.dtypes],
                    "Missing": [int(df[c].isna().sum()) for c in df.columns],
                    "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
                }
            )
            c_left, c_right = st.columns([1, 1.3], gap="large")
            with c_left:
                st.caption("Schema & Data Quality Summary")
                st.dataframe(col_meta, use_container_width=True, hide_index=True)
            with c_right:
                num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                if num_cols:
                    chosen_col = st.selectbox("Inspect numeric feature distribution", num_cols)
                    series = df[chosen_col].dropna()
                    min_v, max_v = float(series.min()), float(series.max())
                    if max_v > min_v:
                        lo, hi = st.slider(
                            f"Filter `{chosen_col}` range",
                            min_value=min_v,
                            max_value=max_v,
                            value=(min_v, max_v),
                        )
                        filtered = series[(series >= lo) & (series <= hi)]
                    else:
                        filtered = series
                    if len(filtered) > 0:
                        hist_vals, bin_edges = np.histogram(filtered, bins=12)
                        hist_df = pd.DataFrame(
                            {"Bin": [f"{bin_edges[i]:.2f}" for i in range(len(hist_vals))], "Count": hist_vals}
                        ).set_index("Bin")
                        st.bar_chart(hist_df)
            st.caption("Sample Records (First 15 Rows)")
            st.dataframe(df.head(15), use_container_width=True)
        except FileNotFoundError as exc:
            st.warning(f"Dataset file unavailable in this container: {exc}")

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

        if st.button("Run Live Iris Prediction", type="primary"):
            t0 = time.perf_counter()
            X_in = pd.DataFrame([inputs], columns=feat_names)
            pred_idx = int(bundle["pipeline"].predict(X_in)[0])
            elapsed_ms = (time.perf_counter() - t0) * 1000
            species = target_names[pred_idx].title()
            st.success(f"Predicted Species: **{species}** (CPU inference: {elapsed_ms:.2f} ms)")
            st.caption(
                f"Prediction produced by training-fit StandardScaler + RBF SVM pipeline on petal/sepal vector {inputs}."
            )

    with tab_reg:
        st.subheader("House Price Regression Pipeline")
        reg_bundle, feat_cols, target_col, medians, reg_report = get_house_bundle()
        if reg_bundle is None:
            st.info(
                "House Prices CSV is not bundled in this lightweight container. "
                "See the Tracked Benchmarks tab for reproducible results from `scripts/evaluate_all.py`."
            )
        else:
            rm = reg_bundle["metrics"]
            r1, r2, r3 = st.columns(3)
            r1.metric("Held-Out R²", f"{rm['r2']:.4f}")
            r2.metric("RMSE", f"{rm['rmse']:.4f}")
            r3.metric("MAE", f"{rm['mae']:.4f}")
            st.caption(f"Validated dataset: {reg_report.rows} rows × {reg_report.cols} columns (`target={target_col}`).")
            if st.button("Predict Median Feature Vector", type="primary"):
                X_med = pd.DataFrame([medians], columns=feat_cols)
                pred_val = float(reg_bundle["pipeline"].predict(X_med)[0])
                st.success(f"Predicted Median Home Value (`{target_col}`): **{pred_val:.2f}**")
                st.caption("Computed live from the fitted RandomForest regression pipeline using dataset median feature values.")

    with tab_bench:
        st.subheader("Verified Reproducible Evaluation Summary (`results/results_summary.json`)")
        try:
            tracked = load_tracked_results(REPO_ROOT)
            bench_df = build_benchmark_table(tracked)
            st.dataframe(bench_df, use_container_width=True, hide_index=True)
            with st.expander("View Raw Tracked JSON Artifact"):
                st.json(tracked)
        except FileNotFoundError as exc:
            st.error(str(exc))


if __name__ == "__main__":
    main()
