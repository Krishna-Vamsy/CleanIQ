import pandas as pd
import pytest
from src.pipeline_optimizer import optimize


def test_all_missing_features_are_rejected():
    X = pd.DataFrame({"a": [None] * 20, "b": [None] * 20})
    y = pd.Series([0] * 10 + [1] * 10)
    with pytest.raises(ValueError):
        optimize(X, y, "classification", "Logistic Regression", "macro_f1")


def test_tiny_minority_class_is_rejected():
    X = pd.DataFrame({"a": list(range(20)), "b": list(range(20))})
    y = pd.Series([0] * 19 + [1])
    with pytest.raises(ValueError):
        optimize(X, y, "classification", "Logistic Regression", "macro_f1")
