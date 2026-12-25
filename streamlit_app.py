"""
Codveda Technologies — Interactive Data Science Workspace.

Ensures consistent filtering across ALL statistics, charts (histogram, box plot,
scatter plot, correlation heatmap, missing values), sample records, and CSV export.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris

from src.pipelines import train_classification_pipeline, train_regression_pipeline
from src.studio_helpers import (
    DATASET_REGISTRY,
    apply_explorer_filters,
    load_registered_dataset,
    load_tracked_results,
)
from ui.styles import STUDIO_CSS

REPO_ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Codveda Data Science Studio", layout="wide")


@st.cache_resource(show_spinner="Fitting cached Iris SVM pipeline...")
def get_iris_bundle():
    iris = load_iris(as_frame=True)
    res = train_classification_pipeline(iris.data, iris.target, test_size=0.2, random_state=42, model_path=None)
    return res, iris.feature_names, list(iris.target_names)


@st.cache_resource(show_spinner="Fitting cached House Prices pipeline...")
def get_house_bundle():
    try:
        df, report = load_registered_dataset(REPO_ROOT, "House Prices (Regression)")
    except FileNotFoundError:
        return None, [], "", {}, None
    df_clean = df.dropna()
    num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) < 2:
        return None, [], "", {}, report
    feat_cols, target_col = num_cols[:-1], num_cols[-1]
    res = train_regression_pipeline(df_clean[feat_cols], df_clean[target_col], test_size=0.2, random_state=42, model_path=None)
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
            rows.append({"Task / Pipeline": task_key.replace("_", " ").title(), "Verified Metrics (Tracked JSON)": " | ".join(metric_parts[:5])})
    return pd.DataFrame(rows)


def _render_explorer_tab() -> None:
    dataset_label = st.selectbox("Select Dataset", list(DATASET_REGISTRY.keys()), key="cod_ds")
    try:
        df, report = load_registered_dataset(REPO_ROOT, dataset_label)
    except FileNotFoundError as exc:
        st.warning(f"Dataset file unavailable in this container: {exc}")
        return

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]

    # Unified Filter Bar (independent categorical & numeric selectors + NaN-safe default)
    f1, f2, f3, f4 = st.columns([1.3, 1.3, 1.1, 0.8])
    search_q = f1.text_input("Search rows (case-insensitive)", value="", key=f"search_{dataset_label}")
    selected_cols = f2.multiselect("Visible columns", options=list(df.columns), default=list(df.columns), key=f"cols_{dataset_label}")
    if not selected_cols:
        selected_cols = list(df.columns)

    cat_col_choice: str | None = None
    chosen_cat_vals: list[str] | None = None
    if cat_cols:
        cat_pick = f3.selectbox("Categorical filter", ["(None)"] + cat_cols, key=f"catcol_{dataset_label}")
        if cat_pick != "(None)":
            cat_col_choice = cat_pick
            all_uniq = sorted(df[cat_pick].dropna().astype(str).unique().tolist())
            shown_uniq = all_uniq[:50]
            if len(all_uniq) > 50:
                st.caption(f"Showing first 50 of {len(all_uniq)} unique `{cat_pick}` categories. Use the search box above for full-text filtering.")
            chosen_cat_vals = st.multiselect(f"Keep `{cat_pick}` values", options=shown_uniq, default=shown_uniq, key=f"catvals_{dataset_label}")

    if f4.button("Reset Filters", use_container_width=True):
        for k in list(st.session_state.keys()):
            if any(k.startswith(p) for p in ("search_", "cols_", "catcol_", "catvals_", "numcol_", "rng_", "incna_")):
                del st.session_state[k]
        st.rerun()

    num_col_choice: str | None = None
    num_range_choice: tuple[float, float] | None = None
    include_missing = True
    if num_cols:
        nc1, nc2, nc3 = st.columns([1.2, 2.0, 1.0])
        num_pick = nc1.selectbox("Numeric range filter column", ["(None)"] + num_cols, key=f"numcol_{dataset_label}")
        if num_pick != "(None)":
            num_col_choice = num_pick
            series = df[num_pick].dropna()
            if len(series) > 0:
                mn, mx = float(series.min()), float(series.max())
                if mx > mn:
                    num_range_choice = nc2.slider(f"Range for `{num_pick}`", min_value=mn, max_value=mx, value=(mn, mx), key=f"rng_{dataset_label}_{num_pick}")
                    include_missing = nc3.checkbox("Include NaN rows", value=True, key=f"incna_{dataset_label}_{num_pick}")
                else:
                    nc2.caption(f"`{num_pick}` is constant ({mn}); range filter skipped.")

    filtered = apply_explorer_filters(
        df,
        search_query=search_q,
        cat_col=cat_col_choice,
        cat_values=chosen_cat_vals,
        num_col=num_col_choice,
        num_range=num_range_choice,
        include_missing_numeric=include_missing,
    )

    # Filtered KPIs (clearly reflect filtered subset vs total)
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Filtered / Total Rows", f"{len(filtered)} / {report.rows}")
    q2.metric("Visible Columns", str(len(selected_cols)))
    q3.metric("Missing Cells (Filtered)", str(int(filtered[selected_cols].isna().sum().sum())))
    q4.metric("Duplicate Rows (Filtered)", str(int(filtered[selected_cols].duplicated().sum())))

    if filtered.empty:
        st.warning("No rows match the active filters. Click **Reset Filters** to restore all records.")
        return

    # Visual Analytics Tabs on filtered_df
    v_dist, v_box_scat, v_corr, v_table = st.tabs(["Distribution & Missing", "Box & Scatter Plots", "Correlation & Stats", "Filtered Records & Export"])
    f_num_cols = [c for c in selected_cols if c in num_cols]

    with v_dist:
        c_l, c_r = st.columns(2, gap="large")
        with c_l:
            if f_num_cols:
                hist_col = st.selectbox("Histogram feature", f_num_cols, key=f"hist_{dataset_label}")
                vals = filtered[hist_col].dropna()
                if vals.nunique() > 1:
                    fig, ax = plt.subplots(figsize=(5.5, 3.2))
                    ax.hist(vals, bins=15, color="#1D4ED8", edgecolor="white")
                    ax.set_title(f"Distribution of {hist_col} (n={len(vals)})")
                    ax.set_xlabel(hist_col)
                    ax.set_ylabel("Count")
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.info(f"`{hist_col}` has a single unique value in the filtered subset.")
        with c_r:
            miss = filtered[selected_cols].isna().sum()
            miss_df = pd.DataFrame({"Column": miss.index, "Missing Count": miss.values}).set_index("Column")
            st.caption("Missing Values per Visible Column (Filtered)")
            st.bar_chart(miss_df)

    with v_box_scat:
        if len(f_num_cols) >= 1:
            b_l, b_r = st.columns(2, gap="large")
            with b_l:
                box_col = st.selectbox("Box plot feature", f_num_cols, key=f"box_{dataset_label}")
                fig, ax = plt.subplots(figsize=(5.2, 3.2))
                ax.boxplot(filtered[box_col].dropna(), orientation="horizontal")
                ax.set_title(f"Box Plot: {box_col}")
                ax.set_xlabel(box_col)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            with b_r:
                if len(f_num_cols) >= 2:
                    x_col = st.selectbox("Scatter X-axis", f_num_cols, index=0, key=f"sx_{dataset_label}")
                    y_col = st.selectbox("Scatter Y-axis", f_num_cols, index=1, key=f"sy_{dataset_label}")
                    fig, ax = plt.subplots(figsize=(5.2, 3.2))
                    ax.scatter(filtered[x_col], filtered[y_col], alpha=0.7, color="#0F766E", s=24)
                    ax.set_title(f"{y_col} vs {x_col}")
                    ax.set_xlabel(x_col)
                    ax.set_ylabel(y_col)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.info("Select at least two numeric columns to render a scatter plot.")
        else:
            st.info("No numeric columns selected for box/scatter plots.")

    with v_corr:
        if len(f_num_cols) >= 2:
            corr = filtered[f_num_cols].corr(numeric_only=True)
            fig, ax = plt.subplots(figsize=(6.2, 3.8))
            im = ax.imshow(corr.fillna(0.0), cmap="coolwarm", vmin=-1, vmax=1)
            ax.set_xticks(range(len(corr.columns)))
            ax.set_yticks(range(len(corr.columns)))
            ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(corr.columns, fontsize=8)
            ax.set_title("Pearson Correlation Heatmap (Filtered Numeric Columns)")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        st.caption("Descriptive Statistics (Filtered Subset)")
        st.dataframe(filtered[selected_cols].describe(include="all").transpose(), use_container_width=True)

    with v_table:
        st.caption(f"Showing up to 50 filtered records (total matching: {len(filtered)}).")
        st.dataframe(filtered[selected_cols].head(50), use_container_width=True)
        st.download_button(
            "Download Filtered CSV",
            data=filtered[selected_cols].to_csv(index=False).encode("utf-8"),
            file_name="codveda_filtered_dataset.csv",
            mime="text/csv",
        )


def main() -> None:
    st.markdown(STUDIO_CSS, unsafe_allow_html=True)
    st.title("Codveda Technologies — Interactive Data Science Studio")
    st.markdown(
        '<div class="studio-top">'
        "<p>Consistent filtered dataset analytics, live CPU scikit-learn pipelines (<code>src/pipelines.py</code>), "
        "and verified evaluation benchmarks from <code>results/results_summary.json</code>.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    tab_explore, tab_cls, tab_reg, tab_bench = st.tabs(
        ["Dataset Explorer & Quality", "Iris 3-Class SVM (Live)", "House Price Regression (Live)", "Tracked Benchmarks (JSON)"]
    )

    with tab_explore:
        _render_explorer_tab()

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
        for idx, (fn, dval) in enumerate(zip(feat_names, [5.8, 3.0, 4.3, 1.3])):
            val = in_cols[idx].number_input(fn, min_value=0.1, max_value=10.0, value=float(st.session_state.get(f"iris_{fn}", dval)), step=0.1)
            inputs.append(val)

        if st.button("Run Live Iris Prediction", type="primary"):
            t0 = time.perf_counter()
            pred_idx = int(bundle["pipeline"].predict(pd.DataFrame([inputs], columns=feat_names))[0])
            elapsed_ms = (time.perf_counter() - t0) * 1000
            st.success(f"Predicted Species: **{target_names[pred_idx].title()}** (CPU inference: {elapsed_ms:.2f} ms)")
            st.caption(f"Computed live via StandardScaler + RBF SVM pipeline on feature vector {inputs}.")

    with tab_reg:
        st.subheader("House Price Regression Pipeline")
        reg_bundle, feat_cols, target_col, medians, reg_report = get_house_bundle()
        if reg_bundle is None:
            st.info("House Prices CSV is not bundled in this container. See Tracked Benchmarks tab.")
        else:
            rm = reg_bundle["metrics"]
            r1, r2, r3 = st.columns(3)
            r1.metric("Held-Out R²", f"{rm['r2']:.4f}")
            r2.metric("RMSE", f"{rm['rmse']:.4f}")
            r3.metric("MAE", f"{rm['mae']:.4f}")
            st.caption(f"Validated dataset: {reg_report.rows} rows × {reg_report.cols} columns (`target={target_col}`).")
            if st.button("Predict Median Feature Vector", type="primary"):
                pred_val = float(reg_bundle["pipeline"].predict(pd.DataFrame([medians], columns=feat_cols))[0])
                st.success(f"Predicted Median Home Value (`{target_col}`): **{pred_val:.2f}**")

    with tab_bench:
        st.subheader("Verified Reproducible Evaluation Summary (`results/results_summary.json`)")
        try:
            tracked = load_tracked_results(REPO_ROOT)
            st.dataframe(build_benchmark_table(tracked), use_container_width=True, hide_index=True)
            with st.expander("View Raw Tracked JSON Artifact"):
                st.json(tracked)
        except FileNotFoundError as exc:
            st.error(str(exc))


if __name__ == "__main__":
    main()
