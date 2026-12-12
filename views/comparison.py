import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate
from src.pipeline_generator import build_preprocessor
from src.model_training import get_model
from src.model_evaluation import classification_metrics, regression_metrics


def config_from_name(name: str):
    return {
        "Baseline": ("median", "onehot", "none"),
        "Median + One-hot + Standard": ("median", "onehot", "standard"),
        "Mean + One-hot + MinMax": ("mean", "onehot", "minmax"),
        "Median + One-hot + Robust": ("median", "onehot", "robust"),
        "Most-frequent + One-hot + Standard": ("mode", "onehot", "standard"),
        "KNN + One-hot + Robust": ("knn", "onehot", "robust"),
        "Median + One-hot + MinMax": ("median", "onehot", "minmax"),
        "Mean + One-hot + Standard": ("mean", "onehot", "standard"),
        "Median + One-hot + No scaling": ("median", "onehot", "none"),
        "KNN + One-hot + Standard": ("knn", "onehot", "standard"),
        "Mean + One-hot + Robust": ("mean", "onehot", "robust"),
        "KNN + One-hot + MinMax": ("knn", "onehot", "minmax"),
    }.get(name, ("median", "onehot", "none"))


def render():
    st.title("Model Performance Comparison")
    best = st.session_state.get("best_pipeline")
    if best is None:
        st.warning("Run pipeline optimisation before final model comparison."); return
    problem = st.session_state.problem_type
    model_names = (["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "K-Nearest Neighbours"]
                   if problem == "classification" else ["Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "K-Nearest Neighbours"])
    selected = st.multiselect("Models", model_names, default=model_names[:3])
    if not selected:
        st.info("Select at least one model."); return

    if st.button("Evaluate on held-out test set", type="primary"):
        X_train = st.session_state.X_train; X_test = st.session_state.X_test
        y_train = st.session_state.y_train; y_test = st.session_state.y_test
        num_cols = X_train.select_dtypes(include="number").columns.tolist()
        cat_cols = [c for c in X_train.columns if c not in num_cols]
        imputer, encoding, scaler = config_from_name(best["pipeline"])
        cat_low = [col for col in cat_cols if X_train[col].nunique(dropna=True) <= 50]
        cat_high = [col for col in cat_cols if X_train[col].nunique(dropna=True) > 50]
        preprocessor = build_preprocessor(num_cols, cat_low, imputer, scaler, encoding, cat_high)
        records = []
        for name in selected:
            pipe = Pipeline([("preprocessor", preprocessor), ("model", get_model(name, problem))])
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            metrics = classification_metrics(y_test, pred) if problem == "classification" else regression_metrics(y_test, pred)
            record = {"model":name, **metrics}
            records.append(record)
        st.session_state.model_results = pd.DataFrame(records)
        st.session_state.final_pipeline = pipe

    results = st.session_state.get("model_results")
    if results is not None:
        st.markdown("### Held-out test performance")
        st.dataframe(results, use_container_width=True, hide_index=True)
        ycol = "macro_f1" if problem == "classification" else "rmse"
        st.plotly_chart(px.bar(results, x="model", y=ycol, title=f"Final Model Comparison ({ycol})"), use_container_width=True)
        if problem == "classification":
            from sklearn.metrics import confusion_matrix
            pred = st.session_state.final_pipeline.predict(st.session_state.X_test)
            cm = confusion_matrix(st.session_state.y_test, pred)
            st.plotly_chart(px.imshow(cm, text_auto=True, title="Confusion Matrix", labels={"x":"Predicted","y":"Actual"}), use_container_width=True)
        else:
            pred = st.session_state.final_pipeline.predict(st.session_state.X_test)
            chart = pd.DataFrame({"Actual":st.session_state.y_test, "Predicted":pred})
            st.plotly_chart(px.scatter(chart, x="Actual", y="Predicted", title="Actual vs Predicted"), use_container_width=True)
