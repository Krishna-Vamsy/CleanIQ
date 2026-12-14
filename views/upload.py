import hashlib
from pathlib import Path
import streamlit as st
import pandas as pd
from src.data_loader import load_uploaded_file, validate_dataset, suggest_problem_type
from src.data_profiler import identify_identifiers
from views.session_state import clear_experiment_state, initialize_dataset


def render():
    st.title("Upload Dataset")
    tab_upload, tab_sample = st.tabs(["Upload file", "Load sample"])
    with tab_upload:
        file = st.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls"])
        if file:
            try:
                fingerprint = hashlib.sha256(file.getvalue()).hexdigest()
                fingerprint = f"{file.name}:{fingerprint}"
                if fingerprint != st.session_state.get("dataset_fingerprint"):
                    file.seek(0)
                    df = load_uploaded_file(file)
                    validate_dataset(df)
                    removed = initialize_dataset(
                        st.session_state, df, file.name, "Uploaded by user", fingerprint,
                    )
                    st.session_state.quality = None
                    st.success(
                        f"Loaded {df.shape[0]:,} rows and {df.shape[1]:,} columns; "
                        f"removed {removed:,} exact duplicate rows."
                    )
            except Exception as exc:
                st.error(str(exc))
    with tab_sample:
        if st.button("Load reproducible synthetic sample", use_container_width=True):
            sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"
            if not sample_path.exists():
                st.error("The synthetic sample file is missing. Run scripts/generate_sample_data.py to create it.")
                return
            df = pd.read_csv(sample_path)
            removed = initialize_dataset(
                st.session_state, df, "sample_dataset.csv", "Synthetic demonstration data",
            )
            st.session_state.quality = None
            st.success(f"Synthetic sample loaded; removed {removed:,} exact duplicate rows. It is not real experimental data.")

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
    target_options = ["— Select a target —"] + list(df.columns)
    target_choice = st.selectbox("Target variable", target_options, index=0, key="target_select")
    target = None if target_choice == target_options[0] else target_choice
    if target is None:
        if st.session_state.get("selection_config") is not None:
            clear_experiment_state(st.session_state)
        st.session_state.selection_config = None
        st.session_state.target = None
        st.session_state.problem_type = None
        st.session_state.excluded_columns = []
        st.info("Select the column you want the model to predict.")
        return
    suggested = suggest_problem_type(df, target)
    manual = st.radio("Problem type", ["classification", "regression"],
                      index=0 if suggested == "classification" else 1,
                      horizontal=True, help=f"Automatically suggested: {suggested}",
                      key="problem_type_select")
    excluded = st.multiselect("Exclude columns", [c for c in df.columns if c != target],
                              key="excluded_columns_select")
    selection_config = (target, manual, tuple(excluded))
    if (st.session_state.get("selection_config") is not None
            and st.session_state.selection_config != selection_config):
        clear_experiment_state(st.session_state)
    st.session_state.selection_config = selection_config
    identifiers = identify_identifiers(df)
    st.caption("Potential identifier columns: " + (", ".join(map(str, identifiers)) if identifiers else "None detected"))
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
