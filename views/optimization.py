import gc

import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from src.pipeline_optimizer import optimize
from src.resource_monitor import (
    PeakMemoryMonitor,
    lightweight_mode,
    memory_preflight,
    process_rss_mb,
)
from views.session_state import clear_experiment_state


def render():
    st.title("Intelligent Pipeline Optimisation")
    df = st.session_state.get("df")
    target = st.session_state.get("target")
    problem = st.session_state.get("problem_type")
    if df is None or target is None or problem is None:
        st.warning("Upload a dataset and select a target first."); return
    if target not in df.columns:
        st.error("The selected target no longer exists in the loaded dataset. Select a target again.")
        return
    if df[target].dropna().nunique() < 2:
        st.error("The target must contain at least two usable values."); return

    c1, c2, c3 = st.columns(3)
    mode = c1.selectbox("Optimisation mode", ["Quick", "Balanced", "Advanced"])
    cv = c2.slider("Cross-validation folds", 3, 10, 3)
    reference = c3.selectbox("Reference model", ["Logistic Regression"] if problem == "classification" else ["Linear Regression"])
    metric = st.selectbox(
        "Primary metric",
        ["macro_f1", "accuracy", "macro_precision", "macro_recall"]
        if problem == "classification" else ["rmse", "mae", "mse", "r2"],
    )
    current_settings = {
        "mode": mode, "cv_folds": cv, "reference_model": reference,
        "metric": metric, "problem_type": problem,
    }
    if (st.session_state.get("optimization_settings") is not None
            and st.session_state.optimization_settings != current_settings):
        clear_experiment_state(st.session_state)

    if st.button("Run genuine optimisation", type="primary", use_container_width=True):
        clear_experiment_state(st.session_state)
        duplicate_mask = ~df.duplicated()
        removed_duplicates = int((~duplicate_mask).sum())
        if removed_duplicates:
            st.info(f"Removed {removed_duplicates:,} exact duplicate rows before splitting the data.")
        excluded = st.session_state.get("excluded_columns", [])
        feature_columns = [
            column for column in df.columns if column != target and column not in excluded
        ]
        valid_rows = duplicate_mask & df[target].notna()
        X = df.loc[valid_rows, feature_columns].reset_index(drop=True)
        y = df.loc[valid_rows, target].reset_index(drop=True)
        del duplicate_mask, valid_rows
        if len(X) < 20:
            st.error("At least 20 rows are required for a reliable experiment."); return
        try:
            stratify = None
            if problem == "classification":
                class_counts = y.value_counts()
                test_rows = int(np.ceil(len(y) * .2))
                train_rows = len(y) - test_rows
                can_stratify = (
                    class_counts.min() >= 2
                    and class_counts.size <= test_rows
                    and class_counts.size <= train_rows
                )
                if can_stratify:
                    stratify = y
                elif class_counts.min() >= 2:
                    st.warning("Stratification is not feasible with this class count and test size; using a seeded random split.")
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42,
                                                                  stratify=stratify)
            del X, y
            st.session_state.X_train, st.session_state.X_test = X_train, X_test
            st.session_state.y_train, st.session_state.y_test = y_train, y_test
            memory_message, memory_risk = memory_preflight(
                X_train, "cross-validation pipeline optimization",
            )
            if memory_risk:
                st.warning(memory_message)
            else:
                st.caption(memory_message)
            if lightweight_mode():
                st.caption(
                    "Low-memory mode runs one CV fold at a time; dataset rows and candidate pipelines are unchanged."
                )
            if mode != "Quick" and (
                len(X_train) > 8000
                or len(X_train.select_dtypes(include="number").columns) > 100
            ):
                st.warning(
                    "KNN-imputation candidates will be marked skipped above 8,000 training rows "
                    "or 100 numeric features. No rows are removed; the ranking will show the reason."
                )
            progress = st.progress(0)
            status = st.empty()
            def callback(index, total, result):
                progress.progress(index / total)
                rss = process_rss_mb()
                memory = f" — RSS {rss:.1f} MB" if rss is not None else ""
                status.caption(
                    f"Evaluated {index}/{total}: {result['pipeline']} — {result['status']}{memory}"
                )
            with PeakMemoryMonitor() as memory_monitor:
                ranking, best = optimize(
                    X_train, y_train, problem, reference, metric, mode, cv, 42, callback,
                    cleaned_versions=None,
                )
            st.session_state.optimization_removed_duplicates = removed_duplicates
            st.session_state.ranking = ranking
            st.session_state.best_pipeline = best
            st.session_state.optimisation_metric = metric
            st.session_state.optimization_metric = metric
            st.session_state.optimization_settings = current_settings
            st.session_state.experiment_config = (
                st.session_state.get("dataset_fingerprint"), target, problem, tuple(excluded),
                mode, cv, reference, metric,
            )
            st.success("Optimisation completed using training-set cross-validation only.")
            if memory_monitor.peak_mb is not None:
                st.caption(f"Peak process RSS during optimisation: {memory_monitor.peak_mb:.1f} MB.")
        except Exception as exc:
            clear_experiment_state(st.session_state)
            X = None
            y = None
            X_train = None
            X_test = None
            y_train = None
            y_test = None
            gc.collect()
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
            st.error("No candidate pipeline completed. Review the status and reason shown in the ranking table.")
            if "reason" in ranking:
                reasons = ranking[ranking["reason"].notna()][["pipeline", "reason"]]
                if not reasons.empty:
                    st.dataframe(reasons, use_container_width=True, hide_index=True)
