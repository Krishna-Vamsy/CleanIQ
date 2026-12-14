import gc
from contextlib import nullcontext

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.model_evaluation import classification_metrics, regression_metrics
from src.model_training import get_model
from src.pipeline_generator import build_preprocessor
from src.pipeline_optimizer import PIPELINE_CONFIGURATIONS
from src.resource_monitor import (
    PeakMemoryMonitor,
    lightweight_mode,
    memory_preflight,
    process_rss_mb,
    sklearn_working_memory_context,
)


def _rss_label() -> str:
    current = process_rss_mb()
    return f"{current:.1f} MB" if current is not None else "unavailable"


def _prepare_strategy(X_train, X_test, y_train, strategy):
    imputer, encoding, scaler, outlier = PIPELINE_CONFIGURATIONS[strategy]
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = [column for column in X_train.columns if column not in num_cols]
    cat_low = [column for column in cat_cols if X_train[column].nunique(dropna=True) <= 50]
    cat_high = [column for column in cat_cols if column not in cat_low]
    preprocessor = build_preprocessor(
        num_cols, cat_low, imputer, scaler, encoding, cat_high, outlier,
    )
    thread_limit = threadpool_limits(limits=1) if lightweight_mode() else nullcontext()
    with thread_limit, sklearn_working_memory_context():
        transformed_train = preprocessor.fit_transform(X_train, y_train)
        transformed_test = preprocessor.transform(X_test)
    return transformed_train, transformed_test


def _evaluate_transformed_model(name, strategy, X_train, X_test, y_train, y_test,
                                problem, metric):
    try:
        model = get_model(name, problem)
        thread_limit = threadpool_limits(limits=1) if lightweight_mode() else nullcontext()
        with thread_limit, sklearn_working_memory_context():
            model.fit(X_train, y_train)
            prediction = model.predict(X_test)
        metrics = (
            classification_metrics(y_test, prediction)
            if problem == "classification"
            else regression_metrics(y_test, prediction)
        )
        return {
            "model": name,
            "preprocessing": strategy,
            **metrics,
            "primary_metric": metric,
            "primary_score": _primary_metric(metrics, problem, metric),
            "status": "completed",
        }
    except MemoryError:
        return {
            "model": name,
            "preprocessing": strategy,
            "primary_metric": metric,
            "primary_score": np.nan,
            "status": "failed",
            "reason": "Insufficient memory during model evaluation. No rows were removed; try fewer selected models or a larger instance.",
        }
    except Exception as exc:
        return {
            "model": name,
            "preprocessing": strategy,
            "primary_metric": metric,
            "primary_score": np.nan,
            "status": "failed",
            "reason": str(exc)[:300],
        }


def _release_diagnostic_model() -> None:
    for key in (
        "final_pipeline",
        "final_pipelines",
        "fitted_diagnostic_choice",
        "diagnostic_prediction",
        "diagnostic_prediction_key",
        "analysis_report_pdf",
    ):
        st.session_state.pop(key, None)
    gc.collect()


def _primary_metric(metrics: dict, problem: str, metric: str) -> float:
    if problem == "classification":
        metric_key = {"precision": "macro_precision", "recall": "macro_recall"}.get(metric, metric)
    else:
        metric_key = metric
    return float(metrics[metric_key])


def render():
    st.title("Model Performance Comparison")
    st.caption(
        "Low-memory mode runs fits sequentially and retains only the selected diagnostic model; "
        "it does not reduce rows, features or model candidates."
    )
    if "final_pipelines" in st.session_state:
        _release_diagnostic_model()
    best = st.session_state.get("best_pipeline")
    if best is None:
        st.warning("Run pipeline optimisation before final model comparison.")
        return
    problem = st.session_state.get("problem_type")
    metric = st.session_state.get("optimization_metric", "macro_f1" if problem == "classification" else "rmse")
    model_names = (
        ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "K-Nearest Neighbours"]
        if problem == "classification"
        else ["Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "K-Nearest Neighbours"]
    )
    selected = st.multiselect("Models", model_names, default=model_names[:3], key="models_select")
    if not selected:
        st.info("Select at least one model.")
        return
    evaluated_models = st.session_state.get("evaluated_models")
    if evaluated_models is not None and tuple(selected) != evaluated_models:
        for key in ("model_results", "comparison_selection", "evaluated_models"):
            st.session_state.pop(key, None)
        _release_diagnostic_model()

    if st.button("Evaluate on held-out test set", type="primary"):
        X_train = st.session_state.get("X_train")
        X_test = st.session_state.get("X_test")
        y_train = st.session_state.get("y_train")
        y_test = st.session_state.get("y_test")
        if any(value is None for value in (X_train, X_test, y_train, y_test)):
            st.error("The current experiment has no complete train/test split. Run optimisation again.")
            return
        if best["pipeline"] not in PIPELINE_CONFIGURATIONS:
            st.error(f"Unknown selected preprocessing pipeline: {best['pipeline']}")
            return

        _release_diagnostic_model()
        st.session_state.pop("model_results", None)
        st.session_state.pop("evaluated_models", None)
        memory_message, memory_risk = memory_preflight(
            X_train, "held-out model comparison", selected,
        )
        if memory_risk:
            st.warning(memory_message)
        else:
            st.caption(memory_message)
        if lightweight_mode():
            st.caption("Model fits are sequential with one native compute thread.")

        strategies = ["Baseline"]
        if best["pipeline"] != "Baseline":
            strategies.append(best["pipeline"])
        records = []
        status = st.empty()
        with PeakMemoryMonitor() as memory_monitor:
            for strategy in strategies:
                status.caption(f"Preparing {strategy}; RSS {_rss_label()}")
                try:
                    transformed_train, transformed_test = _prepare_strategy(
                        X_train, X_test, y_train, strategy,
                    )
                except MemoryError:
                    reason = (
                        "Insufficient memory while fitting preprocessing. No rows were removed; "
                        "try fewer selected models or a larger instance."
                    )
                    records.extend({
                        "model": name,
                        "preprocessing": strategy,
                        "primary_metric": metric,
                        "primary_score": np.nan,
                        "status": "failed",
                        "reason": reason,
                    } for name in selected)
                    continue
                except Exception as exc:
                    records.extend({
                        "model": name,
                        "preprocessing": strategy,
                        "primary_metric": metric,
                        "primary_score": np.nan,
                        "status": "failed",
                        "reason": str(exc)[:300],
                    } for name in selected)
                    continue

                for name in selected:
                    records.append(_evaluate_transformed_model(
                        name, strategy, transformed_train, transformed_test,
                        y_train, y_test, problem, metric,
                    ))
                    status.caption(
                        f"Evaluated {name} with {strategy}; "
                        f"RSS {_rss_label()}"
                    )
                del transformed_train, transformed_test

        st.session_state.model_results = pd.DataFrame(records)
        st.session_state.comparison_selection = None
        st.session_state.evaluated_models = tuple(selected)
        if memory_monitor.peak_mb is not None:
            st.caption(f"Peak process RSS during comparison: {memory_monitor.peak_mb:.1f} MB.")

    results = st.session_state.get("model_results")
    if results is None:
        return
    completed = results[results["status"].eq("completed")].copy()
    st.markdown("### Held-out test performance")
    st.caption(f"Baseline and selected preprocessing use the same held-out split, models, and primary metric ({metric}).")
    if completed.empty:
        st.error("No model completed held-out evaluation. Review the failure details below.")
        st.dataframe(results, use_container_width=True, hide_index=True)
        return

    st.dataframe(results, use_container_width=True, hide_index=True)
    st.plotly_chart(
        px.bar(
            completed, x="model", y="primary_score", color="preprocessing", barmode="group",
            title=f"Baseline vs selected preprocessing ({metric})",
            labels={"primary_score": metric, "model": "Model"},
        ),
        use_container_width=True,
    )

    choices = [
        (row["model"], row["preprocessing"])
        for _, row in completed.iterrows()
    ]
    choice_labels = [f"{model} — {strategy}" for model, strategy in choices]
    best_index = 0
    higher_is_better = metric not in {"rmse", "mse", "mae"}
    sorted_completed = completed.sort_values("primary_score", ascending=not higher_is_better)
    if not sorted_completed.empty:
        top = sorted_completed.iloc[0]
        preferred = (top["model"], top["preprocessing"])
        if preferred in choices:
            best_index = choices.index(preferred)
    previous_choice = st.session_state.get("comparison_selection")
    if previous_choice in choice_labels:
        best_index = choice_labels.index(previous_choice)
    selected_label = st.selectbox("Model and preprocessing for diagnostics", choice_labels,
                                  index=best_index, key="diagnostic_pipeline")
    st.session_state.comparison_selection = selected_label
    selected_index = choice_labels.index(selected_label)
    model_name, strategy = choices[selected_index]
    diagnostic_choice = (model_name, strategy)
    if (
        st.session_state.get("fitted_diagnostic_choice") != diagnostic_choice
        or st.session_state.get("final_pipeline") is None
    ):
        _release_diagnostic_model()
        memory_message, memory_risk = memory_preflight(
            st.session_state.X_train, "fitting the selected diagnostic model",
            [model_name],
        )
        if memory_risk:
            st.warning(memory_message)
        else:
            st.caption(memory_message)
        try:
            num_cols = st.session_state.X_train.select_dtypes(include="number").columns.tolist()
            cat_cols = [column for column in st.session_state.X_train.columns if column not in num_cols]
            cat_low = [column for column in cat_cols if st.session_state.X_train[column].nunique(dropna=True) <= 50]
            cat_high = [column for column in cat_cols if column not in cat_low]
            imputer, encoding, scaler, outlier = PIPELINE_CONFIGURATIONS[strategy]
            preprocessor = build_preprocessor(
                num_cols, cat_low, imputer, scaler, encoding, cat_high, outlier,
            )
            pipe = Pipeline([
                ("preprocessor", preprocessor),
                ("model", get_model(model_name, problem)),
            ])
            with PeakMemoryMonitor() as diagnostic_memory:
                thread_limit = (
                    threadpool_limits(limits=1)
                    if lightweight_mode()
                    else nullcontext()
                )
                with thread_limit, sklearn_working_memory_context():
                    pipe.fit(st.session_state.X_train, st.session_state.y_train)
            st.session_state.final_pipeline = pipe
            st.session_state.fitted_diagnostic_choice = diagnostic_choice
            if diagnostic_memory.peak_mb is not None:
                st.caption(
                    f"Peak process RSS while fitting diagnostics: {diagnostic_memory.peak_mb:.1f} MB."
                )
        except MemoryError:
            st.error(
                "The selected diagnostic model could not be fitted within available memory. "
                "No rows were removed; choose fewer models or use a larger instance."
            )
            return
        except Exception as exc:
            st.error(f"The selected diagnostic model could not be fitted: {exc}")
            return

    if st.session_state.get("diagnostic_prediction_key") != diagnostic_choice:
        try:
            with threadpool_limits(limits=1) if lightweight_mode() else nullcontext():
                prediction = st.session_state.final_pipeline.predict(st.session_state.X_test)
            st.session_state.diagnostic_prediction = prediction
            st.session_state.diagnostic_prediction_key = diagnostic_choice
        except MemoryError:
            st.error("The selected diagnostic model could not predict within available memory.")
            return
    pred = st.session_state.diagnostic_prediction
    if problem == "classification":
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(st.session_state.y_test, pred)
        st.plotly_chart(
            px.imshow(cm, text_auto=True, title=f"Confusion Matrix — {model_name} ({strategy})",
                      labels={"x": "Predicted", "y": "Actual"}),
            use_container_width=True,
        )
    else:
        chart = pd.DataFrame({"Actual": st.session_state.y_test, "Predicted": pred})
        st.plotly_chart(
            px.scatter(chart, x="Actual", y="Predicted",
                       title=f"Actual vs Predicted — {model_name} ({strategy})"),
            use_container_width=True,
        )
