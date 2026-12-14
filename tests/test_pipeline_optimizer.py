from io import BytesIO

import numpy as np
import pandas as pd
from sklearn import get_config
from sklearn.datasets import make_classification

import src.pipeline_optimizer as pipeline_optimizer
from src.pipeline_optimizer import create_cleaned_dataset_csv, optimize


def test_pipeline_ranking():
    X_array, y_array = make_classification(n_samples=80, n_features=5, random_state=42)
    X = pd.DataFrame(X_array, columns=[f"f{i}" for i in range(5)])
    y = pd.Series(y_array)
    ranking, best = optimize(X, y, "classification", "Logistic Regression", "macro_f1", "Quick", 3, 42)
    assert not ranking.empty
    assert best is not None


def test_optimizer_uses_sequential_cv_in_lightweight_mode(monkeypatch):
    X_array, y_array = make_classification(n_samples=80, n_features=5, random_state=42)
    X = pd.DataFrame(X_array, columns=[f"f{i}" for i in range(5)])
    y = pd.Series(y_array)
    original_cross_validate = pipeline_optimizer.cross_validate
    original_working_memory = get_config()["working_memory"]

    def checked_cross_validate(*args, **kwargs):
        assert kwargs["n_jobs"] == 1
        assert kwargs["pre_dispatch"] == 1
        assert get_config()["working_memory"] == 32
        return original_cross_validate(*args, **kwargs)

    monkeypatch.setenv("CLEANIQ_LIGHTWEIGHT_MODE", "1")
    monkeypatch.setattr(pipeline_optimizer, "cross_validate", checked_cross_validate)

    ranking, best = optimize(X, y, "classification", "Logistic Regression", "accuracy")

    assert not ranking.empty
    assert best is not None
    assert get_config()["working_memory"] == original_working_memory


def test_optimizer_does_not_mutate_input_features():
    X_array, y_array = make_classification(n_samples=80, n_features=5, random_state=42)
    X = pd.DataFrame(X_array, columns=[f"f{i}" for i in range(5)])
    X.loc[0, "f0"] = np.inf
    original = X.copy(deep=True)

    ranking, best = optimize(X, pd.Series(y_array), "classification", "Logistic Regression", "accuracy")

    assert not ranking.empty
    assert best is not None
    pd.testing.assert_frame_equal(X, original)


def test_knn_candidates_remain_evaluable_in_lightweight_mode(monkeypatch):
    X_array, y_array = make_classification(n_samples=90, n_features=5, random_state=42)
    X = pd.DataFrame(X_array, columns=[f"f{i}" for i in range(5)])
    X.loc[::7, "f0"] = np.nan
    y = pd.Series(y_array)
    original_working_memory = get_config()["working_memory"]
    monkeypatch.setenv("CLEANIQ_LIGHTWEIGHT_MODE", "1")

    ranking, best = optimize(
        X, y, "classification", "Logistic Regression", "accuracy", "Balanced", 3,
    )
    knn_candidates = ranking[ranking["pipeline"].str.startswith("KNN")]

    assert best is not None
    assert len(knn_candidates) == 2
    assert knn_candidates["status"].eq("completed").all()
    assert get_config()["working_memory"] == original_working_memory


def test_cleaned_dataset_csv_is_generated_without_retaining_dataframe():
    df = pd.DataFrame({
        "number": [1.0, 2.0, 3.0],
        "category": ["A", "B", "A"],
        "target": [0, 1, 0],
    })

    csv_bytes, metadata = create_cleaned_dataset_csv(df, "target", [], "Baseline")
    exported = pd.read_csv(BytesIO(csv_bytes))

    assert metadata == {"rows": 3, "columns": 4, "duplicate_rows": 0}
    assert list(exported["target"]) == [0, 1, 0]
