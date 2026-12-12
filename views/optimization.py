import time
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from src.pipeline_optimizer import optimize


def render():
    st.title("Intelligent Pipeline Optimisation")
    df = st.session_state.get("df")
    target = st.session_state.get("target")
    problem = st.session_state.get("problem_type")
    if df is None or target is None:
        st.warning("Upload a dataset and select a target first."); return
    if df[target].dropna().nunique() < 2:
        st.error("The target must contain at least two usable values."); return

    c1, c2, c3 = st.columns(3)
    mode = c1.selectbox("Optimisation mode", ["Quick", "Balanced", "Advanced"])
    cv = c2.slider("Cross-validation folds", 3, 10, 3)
    reference = c3.selectbox("Reference model", ["Logistic Regression"] if problem == "classification" else ["Linear Regression"])
    metric = st.selectbox("Primary metric", ["macro_f1", "accuracy", "precision", "recall"] if problem == "classification" else ["rmse", "mae", "mse", "r2"])

    if st.button("Run genuine optimisation", type="primary", use_container_width=True):
        clean_df = st.session_state.get("clean_df", df).copy()
        excluded = st.session_state.get("excluded_columns", [])
        X = clean_df.drop(columns=[target] + [c for c in excluded if c in clean_df.columns])
        y = clean_df[target].dropna()
        X = X.loc[y.index]
        if len(X) < 20:
            st.error("At least 20 rows are required for a reliable experiment."); return
        try:
            stratify = y if problem == "classification" and y.value_counts().min() >= 2 else None
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42,
                                                                  stratify=stratify)
            st.session_state.X_train, st.session_state.X_test = X_train, X_test
            st.session_state.y_train, st.session_state.y_test = y_train, y_test
            progress = st.progress(0)
            status = st.empty()
            def callback(index, total, result):
                progress.progress(index / total)
                status.caption(f"Evaluated {index}/{total}: {result['pipeline']} — {result['status']}")
            cleaned_versions = {}
            ranking, best = optimize(X_train, y_train, problem, reference, metric, mode, cv, 42, callback,
                                     cleaned_versions=cleaned_versions)
            st.session_state.cleaned_versions = cleaned_versions
            st.session_state.ranking = ranking
            st.session_state.best_pipeline = best
            st.session_state.optimisation_metric = metric
            st.success("Optimisation completed using training-set cross-validation only.")
        except Exception as exc:
            st.error(f"Optimisation could not run: {exc}")

    ranking = st.session_state.get("ranking")
    best = st.session_state.get("best_pipeline")
    if ranking is not None:
        st.markdown("### Pipeline ranking")
        st.dataframe(ranking, use_container_width=True, hide_index=True)
        if best:
            st.success(f"Recommended pipeline: **{best['pipeline']}** — mean score {best['mean_score']:.4f} ± {best['std_score']:.4f}")
        completed_count = int(ranking["status"].eq("completed").sum()) if "status" in ranking else 0
        if completed_count == 0:
            st.error("All candidate pipelines failed. Review the Reasons shown in the ranking table and correct the target or feature configuration.")
            if "reason" in ranking:
                reasons = ranking[ranking["reason"].notna()][["pipeline", "reason"]]
                if not reasons.empty:
                    st.dataframe(reasons, use_container_width=True, hide_index=True)
