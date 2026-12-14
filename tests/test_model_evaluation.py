from src.model_evaluation import classification_metrics, regression_metrics
from views.comparison import _primary_metric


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
