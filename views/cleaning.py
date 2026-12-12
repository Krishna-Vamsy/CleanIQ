import streamlit as st
import pandas as pd
from src.data_cleaner import trim_whitespace, remove_duplicates, remove_constant_columns, standardize_categorical_text


def render():
    st.title("Data Cleaning")
    df = st.session_state.get("df")
    if df is None:
        st.warning("Upload or load a dataset first."); return
    if "clean_df" not in st.session_state:
        st.session_state.clean_df = df.copy()

    mode = st.radio("Cleaning mode", ["Manual Cleaning", "Intelligent Automated Cleaning"], horizontal=True)
    if mode == "Manual Cleaning":
        tab1, tab2, tab3, tab4 = st.columns(4)
        with tab1:
            impute = st.selectbox("Missing values", ["No action", "Mean", "Median", "Mode", "KNN", "Constant"])
        with tab2:
            outlier = st.selectbox("Outliers", ["Retain", "IQR cap", "Z-score remove"])
        with tab3:
            cat = st.selectbox("Categorical", ["No action", "Trim whitespace", "Standardise lowercase", "One-hot encoding"])
        with tab4:
            scaling = st.selectbox("Scaling", ["No scaling", "StandardScaler", "MinMaxScaler", "RobustScaler"])

        c1, c2 = st.columns(2)
        if c1.button("Preview transformation", use_container_width=True):
            out = st.session_state.clean_df.copy()
            num = out.select_dtypes(include="number").columns
            if impute == "Mean": out[num] = out[num].fillna(out[num].mean())
            elif impute == "Median": out[num] = out[num].fillna(out[num].median())
            elif impute == "Mode":
                for col in out.columns: out[col] = out[col].fillna(out[col].mode().iloc[0])
            elif impute == "Constant":
                for col in num: out[col] = out[col].fillna(0)
            if cat == "Trim whitespace": out = trim_whitespace(out)
            elif cat == "Standardise lowercase": out = standardize_categorical_text(out, "lower")
            st.session_state.manual_preview = out
        if c2.button("Reset transformations", use_container_width=True):
            st.session_state.clean_df = df.copy()
            st.session_state.manual_preview = df.copy()
            st.session_state.clean_history = []
            st.success("Transformations reset; original dataset is unchanged.")

        if st.button("Apply selected transformations", type="primary"):
            out = st.session_state.clean_df.copy()
            num = out.select_dtypes(include="number").columns
            if impute == "Mean": out[num] = out[num].fillna(out[num].mean())
            elif impute == "Median": out[num] = out[num].fillna(out[num].median())
            elif impute == "Mode":
                for col in out.columns:
                    if out[col].isna().any() and not out[col].mode().empty:
                        out[col] = out[col].fillna(out[col].mode().iloc[0])
            elif impute == "Constant":
                for col in num: out[col] = out[col].fillna(0)
            if cat == "Trim whitespace": out = trim_whitespace(out)
            elif cat == "Standardise lowercase": out = standardize_categorical_text(out, "lower")
            st.session_state.clean_df = out
            st.session_state.clean_history.append({"action": "Manual cleaning", "missing": impute,
                                                    "outliers": outlier, "categorical": cat, "scaling": scaling,
                                                    "rows_after": len(out), "columns_after": len(out.columns)})
            st.success("Transformations applied to a copy of the original dataset.")

        st.markdown("### Duplicate handling")
        if st.checkbox("Remove exact duplicates"):
            if st.button("Confirm remove duplicates"):
                out, affected = remove_duplicates(st.session_state.clean_df)
                st.session_state.clean_df = out
                st.session_state.clean_history.append({"action":"Removed exact duplicates", "affected":affected})
                st.warning(f"Removed {affected} duplicate rows.")

        if st.checkbox("Remove constant columns"):
            out, cols = remove_constant_columns(st.session_state.clean_df)
            st.session_state.clean_df = out
            if cols:
                st.session_state.clean_history.append({"action":"Removed constant columns", "columns":cols})
                st.warning("Removed: " + ", ".join(cols))

        preview = st.session_state.get("manual_preview", st.session_state.clean_df)
        left, right = st.columns(2)
        left.markdown("**Before**"); left.dataframe(df.head(25), use_container_width=True)
        right.markdown("**After**"); right.dataframe(preview.head(25), use_container_width=True)
    else:
        st.info("Intelligent optimisation generates, cross-validates and ranks multiple leakage-aware pipelines in the next page.")
    st.markdown("### Cleaning history")
    st.dataframe(pd.DataFrame(st.session_state.clean_history), use_container_width=True, hide_index=True) if st.session_state.clean_history else st.caption("No transformations recorded yet.")
