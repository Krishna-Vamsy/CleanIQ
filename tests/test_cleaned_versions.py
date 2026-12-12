import pandas as pd
from src.pipeline_optimizer import optimize, create_cleaned_dataset


def test_completed_candidate_creates_cleaned_version():
    X = pd.DataFrame({
        "number": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        "category": ["A", "B"] * 10,
    })
    y = pd.Series([0, 1] * 10)
    cleaned = {}
    ranking, best = optimize(X, y, "classification", "Logistic Regression", "accuracy",
                             "Quick", 3, 42, cleaned_versions=cleaned)
    assert not ranking.empty
    assert best is not None
    assert cleaned


def test_full_data_cleaned_dataset_is_created():
    df = pd.DataFrame({
        "number": [1, 2, 3, 4, 5, 6],
        "category": ["A", "B", "A", "C", "B", "C"],
        "label": [0, 1, 0, 1, 1, 0],
    })
    cleaned = create_cleaned_dataset(df, "label", [], "Baseline")
    assert "label" in cleaned.columns
    assert len(cleaned) == len(df)
