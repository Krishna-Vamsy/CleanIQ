import pandas as pd
from sklearn.datasets import make_classification
from src.pipeline_optimizer import optimize


def test_pipeline_ranking():
    X_array, y_array = make_classification(n_samples=80, n_features=5, random_state=42)
    X = pd.DataFrame(X_array, columns=[f"f{i}" for i in range(5)])
    y = pd.Series(y_array)
    ranking, best = optimize(X, y, "classification", "Logistic Regression", "macro_f1", "Quick", 3, 42)
    assert not ranking.empty
    assert best is not None
