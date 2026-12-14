import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.pipeline import Pipeline

from src.model_evaluation import classification_metrics, regression_metrics
from src.model_training import get_model
from src.pipeline_generator import build_preprocessor
from src.pipeline_optimizer import PIPELINE_CONFIGURATIONS


def _primary_metric(metrics: dict, problem: str, metric: str) -> float:
    if problem == "classification":
        metric_key = {"precision": "macro_precision", "recall": "macro_recall"}.get(metric, metric)
    else:
        metric_key = metric
    return float(metrics[metric_key])


def render():
    st.title("Model Performance Comparison")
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
        for key in ("model_results", "final_pipeline", "final_pipelines",
                    "comparison_selection", "evaluated_models"):
            st.session_state.pop(key, None)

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

        num_cols = X_train.select_dtypes(include="number").columns.tolist()
        cat_cols = [column for column in X_train.columns if column not in num_cols]
        cat_low = [column for column in cat_cols if X_train[column].nunique(dropna=True) <= 50]
        cat_high = [column for column in cat_cols if column not in cat_low]
        strategies = ["Baseline"]
        if best["pipeline"] != "Baseline":
            strategies.append(best["pipeline"])
        records = []
        fitted_pipelines = {}

        for strategy in strategies:
            imputer, encoding, scaler, outlier = PIPELINE_CONFIGURATIONS[strategy]
            for name in selected:
                try:
                    preprocessor = build_preprocessor(
                        num_cols, cat_low, imputer, scaler, encoding, cat_high, outlier,
                    )
                    pipe = Pipeline([
                        ("preprocessor", preprocessor),
                        ("model", get_model(name, problem)),
                    ])
                    pipe.fit(X_train, y_train)
                    pred = pipe.predict(X_test)
                    metrics = (
                        classification_metrics(y_test, pred)
                        if problem == "classification"
                        else regression_metrics(y_test, pred)
                    )
                    primary_score = _primary_metric(metrics, problem, metric)
                    fitted_pipelines[(name, strategy)] = pipe
                    records.append({
                        "model": name, "preprocessing": strategy, **metrics,
                        "primary_metric": metric, "primary_score": primary_score,
                        "status": "completed",
                    })
                except Exception as exc:
                    records.append({
                        "model": name, "preprocessing": strategy,
                        "primary_metric": metric, "primary_score": np.nan,
                        "status": "failed", "reason": str(exc)[:300],
                    })
        st.session_state.model_results = pd.DataFrame(records)
        st.session_state.final_pipelines = fitted_pipelines
        st.session_state.final_pipeline = None
        st.session_state.comparison_selection = None
        st.session_state.evaluated_models = tuple(selected)

    results = st.session_state.get("model_results")
    pipelines = st.session_state.get("final_pipelines", {})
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
        if (row["model"], row["preprocessing"]) in pipelines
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
    pipe = pipelines[(model_name, strategy)]
    st.session_state.final_pipeline = pipe
    pred = pipe.predict(st.session_state.X_test)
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
