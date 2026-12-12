from src.model_evaluation import classification_metrics, regression_metrics


def test_classification_metrics():
    metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert set(["accuracy", "macro_f1"]).issubset(metrics)


def test_regression_metrics():
    metrics = regression_metrics([1, 2, 3], [1.1, 1.9, 3.2])
    assert "rmse" in metrics
    assert metrics["rmse"] >= 0
