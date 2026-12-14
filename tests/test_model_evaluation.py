import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.model_evaluation import classification_metrics, regression_metrics
from src.model_training import get_model
from src.pipeline_generator import build_preprocessor
from src.pipeline_optimizer import PIPELINE_CONFIGURATIONS
from views.comparison import (
    _evaluate_transformed_model,
    _prepare_strategy,
    _primary_metric,
)


def test_classification_metrics():
    metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert set(["accuracy", "macro_f1", "macro_precision", "macro_recall"]).issubset(metrics)


def test_regression_metrics():
    metrics = regression_metrics([1, 2, 3], [1.1, 1.9, 3.2])
    assert "rmse" in metrics
    assert metrics["rmse"] >= 0


def test_selected_classification_precision_uses_macro_averaging():
    metrics = classification_metrics([0, 0, 0, 1], [0, 1, 0, 1])

    assert _primary_metric(metrics, "classification", "macro_precision") == metrics["macro_precision"]
    assert _primary_metric(metrics, "classification", "macro_recall") == metrics["macro_recall"]


def test_comparison_records_memory_failure_and_continues(monkeypatch):
    def fail_model(*_args, **_kwargs):
        raise MemoryError

    monkeypatch.setattr("views.comparison.get_model", fail_model)

    result = _evaluate_transformed_model(
        "Random Forest", "Baseline", [[0.0], [1.0]], [[0.5]],
        [0, 1], [1], "classification", "accuracy",
    )

    assert result["status"] == "failed"
    assert "Insufficient memory" in result["reason"]


def test_preprocessed_comparison_matches_pipeline_evaluation():
    features = pd.DataFrame({
        "numeric": list(range(120)),
        "category": ["A", "B", "C"] * 40,
    })
    target = pd.Series([int(value % 5 < 2) for value in range(120)])
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target,
    )
    imputer, encoding, scaler, outlier = PIPELINE_CONFIGURATIONS["Baseline"]
    preprocessor = build_preprocessor(
        ["numeric"], ["category"], imputer, scaler, encoding, [], outlier,
    )
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", get_model("Logistic Regression", "classification")),
    ])
    pipeline.fit(X_train, y_train)
    expected_metrics = classification_metrics(y_test, pipeline.predict(X_test))

    transformed_train, transformed_test = _prepare_strategy(
        X_train, X_test, y_train, "Baseline",
    )
    actual = _evaluate_transformed_model(
        "Logistic Regression", "Baseline", transformed_train, transformed_test,
        y_train, y_test, "classification", "accuracy",
    )

    assert actual["status"] == "completed"
    assert actual["accuracy"] == expected_metrics["accuracy"]
    assert actual["macro_f1"] == expected_metrics["macro_f1"]
