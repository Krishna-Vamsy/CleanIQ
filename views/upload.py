import streamlit as st
import pandas as pd
from src.data_loader import load_uploaded_file, validate_dataset, suggest_problem_type
from src.data_profiler import identify_identifiers


def render():
    st.title("Upload Dataset")
    tab_upload, tab_sample = st.tabs(["Upload file", "Load sample"])
    with tab_upload:
        file = st.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls"])
        if file:
            try:
                df = load_uploaded_file(file)
                validate_dataset(df)
                st.session_state.df = df
                st.session_state.dataset_name = file.name
                st.session_state.dataset_source = "Uploaded by user"
                st.session_state.clean_df = df.copy()
                st.session_state.quality = None
                st.session_state.clean_history = []
                st.session_state.ranking = None
                st.session_state.best_pipeline = None
                st.session_state.model_results = None
                st.session_state.final_pipeline = None
                st.success(f"Loaded {df.shape[0]:,} rows and {df.shape[1]:,} columns.")
            except Exception as exc:
                st.error(str(exc))
    with tab_sample:
        if st.button("Load reproducible synthetic sample", use_container_width=True):
            from scripts.generate_sample_data import rng
            import runpy
            runpy.run_path("scripts/generate_sample_data.py", run_name="not_main")
            df = pd.read_csv("data/sample_dataset.csv")
            st.session_state.df = df
            st.session_state.dataset_name = "sample_dataset.csv"
            st.session_state.dataset_source = "Synthetic demonstration data"
            st.session_state.clean_df = df.copy()
            st.session_state.quality = None
            st.session_state.clean_history = []
            st.session_state.ranking = None
            st.session_state.best_pipeline = None
            st.session_state.model_results = None
            st.session_state.final_pipeline = None
            st.success("Synthetic sample loaded. It is not real experimental data.")

    df = st.session_state.get("df")
    if df is None:
        st.info("Upload a CSV or Excel file, or load the synthetic sample to begin.")
        return
    preview = st.select_slider("Preview rows", options=[10, 25, 50, 100], value=10)
    st.dataframe(df.head(preview), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(df):,}"); c2.metric("Columns", f"{len(df.columns):,}")
    c3.metric("Source", st.session_state.get("dataset_source", "Local file"))
    st.markdown("### Configure target")
    target = st.selectbox("Target variable", df.columns, index=len(df.columns)-1)
    suggested = suggest_problem_type(df, target)
    manual = st.radio("Problem type", ["classification", "regression"],
                      index=0 if suggested == "classification" else 1,
                      horizontal=True, help=f"Automatically suggested: {suggested}")
    excluded = st.multiselect("Exclude columns", [c for c in df.columns if c != target])
    identifiers = identify_identifiers(df)
    st.caption("Potential identifier columns: " + (", ".join(identifiers) if identifiers else "None detected"))
    st.session_state.target = target
    st.session_state.problem_type = manual
    st.session_state.excluded_columns = excluded

    st.divider()
    usable_values = df[target].dropna().nunique()
    if usable_values < 2:
        st.warning("The selected target needs at least two usable values to proceed.")
    else:
        if st.button("Continue to Data Quality Assessment", type="primary", use_container_width=True):
            st.session_state.page_override = "Data Quality Assessment"
            st.rerun()
