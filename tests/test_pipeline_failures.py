import pandas as pd
import pytest
import numpy as np
from src.pipeline_optimizer import optimize, candidate_definitions


def test_candidate_definitions_have_no_duplicate_configurations():
    candidates = candidate_definitions("Advanced")
    configurations = [candidate[1:] for candidate in candidates]

    assert len(configurations) == len(set(configurations))
    assert len([candidate[0] for candidate in candidates]) == len(set(candidate[0] for candidate in candidates))


def test_failed_pipeline_is_not_scored_as_a_successful_fallback(monkeypatch):
    def fail_pipeline(*args, **kwargs):
        raise ValueError("intentional pipeline failure")

    monkeypatch.setattr("src.pipeline_optimizer.cross_validate", fail_pipeline)
    X = pd.DataFrame({"feature": range(20)})
    y = pd.Series([0, 1] * 10)

    ranking, best = optimize(X, y, "classification", "Logistic Regression", "accuracy")

    assert best is None
    assert set(ranking["status"]) == {"failed"}
    assert ranking["mean_score"].isna().all()
    assert ranking["reason"].str.contains("intentional pipeline failure").all()


def test_large_dataset_marks_knn_candidate_as_skipped(monkeypatch):
    def complete_pipeline(*args, **kwargs):
        return {"test_score": np.array([0.5, 0.5, 0.5])}

    monkeypatch.setattr("src.pipeline_optimizer.cross_validate", complete_pipeline)
    X = pd.DataFrame({"feature": range(8001)})
    y = pd.Series([0, 1] * 4000 + [0])

    ranking, best = optimize(
        X, y, "classification", "Logistic Regression", "accuracy",
        mode="Balanced", cleaned_versions=None,
    )

    knn = ranking[ranking["pipeline"].eq("KNN + One-hot + Robust")]
    assert knn.iloc[0]["status"] == "skipped"
    assert "limit" in knn.iloc[0]["reason"] or "skipped" in knn.iloc[0]["reason"]
    assert best is not None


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
