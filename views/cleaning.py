import streamlit as st
import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from src.data_cleaner import trim_whitespace, remove_duplicates, standardize_categorical_text
from src.resource_monitor import sklearn_working_memory_context


def _invalidate_cleaned_quality() -> None:
    st.session_state.pop("best_cleaned_dataset", None)
    st.session_state.pop("best_cleaned_csv", None)
    st.session_state.pop("best_cleaned_csv_metadata", None)
    st.session_state.pop("best_cleaned_csv_signature", None)
    st.session_state.pop("analysis_report_pdf", None)
    st.session_state.pop("cleaned_quality", None)
    st.session_state.pop("cleaned_quality_dataset", None)


def apply_manual_transformations(df: pd.DataFrame, target: str | None, impute: str,
                                outlier: str, categorical: str, scaling: str) -> pd.DataFrame:
    out = df.copy()
    features = [column for column in out.columns if column != target]
    numeric = out[features].select_dtypes(include="number").columns.tolist()

    if impute == "Mean":
        out[numeric] = out[numeric].fillna(out[numeric].mean())
    elif impute == "Median":
        out[numeric] = out[numeric].fillna(out[numeric].median())
    elif impute == "Mode":
        for column in features:
            mode = out[column].mode()
            if out[column].isna().any() and not mode.empty:
                out[column] = out[column].fillna(mode.iloc[0])
    elif impute == "KNN" and numeric:
        if len(out) < 2:
            raise ValueError("KNN imputation requires at least two rows.")
        if len(out) > 10000 or len(numeric) > 100:
            raise ValueError("KNN imputation is limited to 10,000 rows and 100 numeric columns.")
        with sklearn_working_memory_context():
            out[numeric] = KNNImputer(
                n_neighbors=min(5, len(out) - 1), keep_empty_features=True,
            ).fit_transform(out[numeric])
    elif impute == "Constant":
        out[numeric] = out[numeric].fillna(0)

    numeric = out[features].select_dtypes(include="number").columns.tolist()
    if outlier == "IQR cap":
        for column in numeric:
            q1, q3 = out[column].quantile([0.25, 0.75])
            spread = q3 - q1
            out[column] = out[column].clip(q1 - 1.5 * spread, q3 + 1.5 * spread)
    elif outlier == "Z-score remove" and numeric:
        deviation = out[numeric].std().replace(0, np.nan)
        z_scores = (out[numeric] - out[numeric].mean()).div(deviation).abs()
        keep = z_scores.le(3).all(axis=1).fillna(True)
        out = out.loc[keep].copy()

    if categorical == "Trim whitespace":
        out = trim_whitespace(out)
    elif categorical == "Standardise lowercase":
        out = standardize_categorical_text(out, "lower")
    elif categorical == "One-hot encoding":
        categorical_features = [column for column in features
                                if not pd.api.types.is_numeric_dtype(out[column])]
        if categorical_features:
            out = pd.get_dummies(out, columns=categorical_features, dtype=int)

    numeric = [column for column in out.select_dtypes(include="number").columns if column != target]
    scaler = {
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler(),
    }.get(scaling)
    if scaler is not None and numeric:
        out[numeric] = scaler.fit_transform(out[numeric])
    return out


def render():
    st.title("Data Cleaning")
    df = st.session_state.get("df")
    if df is None:
        st.warning("Upload or load a dataset first."); return
    target = st.session_state.get("target")
    if target not in df.columns:
        st.info("Select a target variable on the Upload Dataset page before applying manual cleaning.")
        return
    if "clean_df" not in st.session_state:
        st.session_state.clean_df, removed = remove_duplicates(df)
        st.session_state.clean_history = (
            [{"action": "Removed exact duplicates", "affected": removed}] if removed else []
        )

    mode = st.radio("Cleaning mode", ["Manual Cleaning", "Intelligent Automated Cleaning"], horizontal=True)
    if mode == "Intelligent Automated Cleaning":
        st.session_state.page_override = "Intelligent Pipeline Optimisation"
        st.rerun()

    if mode == "Manual Cleaning":
        st.caption("Manual transformations are for the cleaned-data export. Model evaluation always starts from the original dataset and fits preprocessing inside training folds.")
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
            try:
                st.session_state.manual_preview = apply_manual_transformations(
                    st.session_state.clean_df, st.session_state.get("target"),
                    impute, outlier, cat, scaling,
                )
            except (ValueError, TypeError) as exc:
                st.error(f"Preview could not be generated: {exc}")
        if c2.button("Reset transformations", use_container_width=True):
            st.session_state.clean_df, removed = remove_duplicates(df)
            st.session_state.manual_preview = st.session_state.clean_df.copy()
            st.session_state.clean_history = ([{"action": "Removed exact duplicates", "affected": removed}]
                                              if removed else [])
            _invalidate_cleaned_quality()
            st.success("Transformations reset; original dataset is unchanged.")

        if st.button("Apply selected transformations", type="primary"):
            try:
                out = apply_manual_transformations(
                    st.session_state.clean_df, st.session_state.get("target"),
                    impute, outlier, cat, scaling,
                )
            except (ValueError, TypeError) as exc:
                st.error(f"Transformations could not be applied: {exc}")
            else:
                st.session_state.clean_df = out
                st.session_state.manual_preview = out.copy()
                _invalidate_cleaned_quality()
                st.session_state.clean_history.append({"action": "Manual cleaning", "missing": impute,
                                                        "outliers": outlier, "categorical": cat, "scaling": scaling,
                                                        "rows_after": len(out), "columns_after": len(out.columns)})
                st.success("Transformations applied to a copy of the original dataset.")

        st.markdown("### Duplicate handling")
        if st.checkbox("Remove exact duplicates"):
            if st.button("Confirm remove duplicates"):
                out, affected = remove_duplicates(st.session_state.clean_df)
                st.session_state.clean_df = out
                st.session_state.manual_preview = out.copy()
                _invalidate_cleaned_quality()
                st.session_state.clean_history.append({"action":"Removed exact duplicates", "affected":affected})
                st.warning(f"Removed {affected} duplicate rows.")

        if st.checkbox("Remove constant columns"):
            removable = [column for column in st.session_state.clean_df.columns
                         if column != st.session_state.get("target")
                         and st.session_state.clean_df[column].nunique(dropna=True) <= 1]
            cols = removable
            out = st.session_state.clean_df.drop(columns=cols).copy()
            st.session_state.clean_df = out
            st.session_state.manual_preview = out.copy()
            _invalidate_cleaned_quality()
            if cols:
                st.session_state.clean_history.append({"action":"Removed constant columns", "columns":cols})
                st.warning("Removed: " + ", ".join(map(str, cols)))

        preview = st.session_state.get("manual_preview", st.session_state.clean_df)
        left, right = st.columns(2)
        left.markdown("**Before**"); left.dataframe(df.head(25), use_container_width=True)
        right.markdown("**After**"); right.dataframe(preview.head(25), use_container_width=True)
    st.markdown("### Cleaning history")
    st.dataframe(pd.DataFrame(st.session_state.clean_history), use_container_width=True, hide_index=True) if st.session_state.clean_history else st.caption("No transformations recorded yet.")
