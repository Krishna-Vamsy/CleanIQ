import pandas as pd

from src.recommendation_engine import generate_recommendations


QUALITY = {
    "quality_score": 82.0,
    "missing_pct": 5.0,
    "duplicate_count": 3,
    "outlier_count": 4,
    "constant_columns": [],
    "infinite_count": 0,
}


def test_recommendations_use_completed_cv_and_heldout_evidence():
    ranking = pd.DataFrame([
        {"pipeline": "Baseline", "mean_score": 0.80, "std_score": 0.03, "status": "completed"},
        {"pipeline": "Median + One-hot + Robust", "mean_score": 0.82, "std_score": 0.02, "status": "completed"},
        {"pipeline": "IQR-capped Median + One-hot + Standard", "mean_score": 0.78, "std_score": 0.04, "status": "completed"},
    ])
    model_results = pd.DataFrame([
        {"model": "Random Forest", "preprocessing": "Baseline", "primary_metric": "macro_f1",
         "primary_score": 0.76, "status": "completed"},
        {"model": "Random Forest", "preprocessing": "Median + One-hot + Robust", "primary_metric": "macro_f1",
         "primary_score": 0.79, "status": "completed"},
    ])

    recommendations = generate_recommendations(
        pd.DataFrame({"x": range(100)}),
        QUALITY,
        {"pipeline": "Median + One-hot + Robust", "mean_score": 0.82, "std_score": 0.02},
        ranking=ranking,
        model_results=model_results,
        primary_metric="macro_f1",
        before_after={
            "before_quality_score": 82.0,
            "after_quality_score": 84.0,
            "quality_scores_comparable": True,
            "before_missing": 12,
            "after_missing": 0,
        },
        removed_duplicates=3,
    )
    text = " ".join(recommendations)

    assert "held-out split" in text
    assert "best observed result was Random Forest" in text
    assert "IQR capping" in text
    assert "individual effects cannot be isolated" in text
    assert "removed 3 exact duplicate rows before the train/test split" in text
    assert "missing-cell count decreased from 12 to 0 during selected preprocessing" in text
    assert "quality score changed from 82.0 to 84.0 during selected preprocessing" in text
    assert "Held-out model evaluation has not been recorded" not in text
    assert "Run the model comparison" not in text


def test_recommendations_request_heldout_evaluation_only_when_missing():
    recommendations = generate_recommendations(
        pd.DataFrame({"x": range(20)}),
        {"missing_pct": 0, "duplicate_count": 0, "outlier_count": 0,
         "constant_columns": [], "infinite_count": 0},
        {"pipeline": "Baseline", "mean_score": 0.7, "std_score": 0.1},
        ranking=pd.DataFrame([
            {"pipeline": "Baseline", "mean_score": 0.7, "std_score": 0.1, "status": "completed"},
        ]),
        model_results=None,
        primary_metric="accuracy",
    )
    text = " ".join(recommendations)

    assert "Held-out model evaluation has not been recorded" in text
    assert "Run the model comparison on the reserved test set" in text


def test_quality_changes_without_a_selected_pipeline_are_not_attributed_to_it():
    recommendations = generate_recommendations(
        pd.DataFrame({"x": [None, 1]}),
        {"missing_pct": 50, "duplicate_count": 0, "outlier_count": 0,
         "constant_columns": [], "infinite_count": 0},
        None,
        before_after={
            "before_quality_score": 50.0,
            "after_quality_score": 75.0,
            "before_missing": 1,
            "after_missing": 0,
            "quality_scores_comparable": True,
            "operation": "manual cleaning",
        },
    )
    text = " ".join(recommendations)

    assert "during manual cleaning" in text
    assert "during selected preprocessing" not in text
    assert "No selected cross-validation pipeline is recorded" in text


def test_completed_baseline_winner_is_not_reported_as_its_own_improvement():
    recommendations = generate_recommendations(
        pd.DataFrame({"x": range(20)}),
        {"missing_pct": 0, "duplicate_count": 2, "outlier_count": 0,
         "constant_columns": [], "infinite_count": 0},
        {"pipeline": "Baseline", "mean_score": 0.8, "std_score": 0.02},
        ranking=pd.DataFrame([
            {"pipeline": "Baseline", "mean_score": 0.8, "std_score": 0.02, "status": "completed"},
            {"pipeline": "Median + Standard", "mean_score": 0.7, "std_score": 0.03, "status": "completed"},
        ]),
        model_results=None,
        primary_metric="accuracy",
        removed_duplicates=2,
    )
    text = " ".join(recommendations)

    assert "Baseline ranked first; no completed non-baseline candidate scored better" in text
    assert "Baseline' matched" not in text
    assert "removed 2 exact duplicate rows before the train/test split" in text


def test_regression_recommendations_respect_lower_is_better_metrics():
    ranking = pd.DataFrame([
        {"pipeline": "Baseline", "mean_score": 0.50, "std_score": 0.03, "status": "completed"},
        {"pipeline": "Median + One-hot + Standard", "mean_score": 0.40, "std_score": 0.02, "status": "completed"},
    ])
    models = pd.DataFrame([
        {"model": "Linear Regression", "preprocessing": "Baseline", "primary_metric": "rmse",
         "primary_score": 0.60, "status": "completed"},
        {"model": "Linear Regression", "preprocessing": "Median + One-hot + Standard", "primary_metric": "rmse",
         "primary_score": 0.50, "status": "completed"},
    ])

    recommendations = generate_recommendations(
        pd.DataFrame({"x": range(20)}),
        {"missing_pct": 0, "duplicate_count": 0, "outlier_count": 0,
         "constant_columns": [], "infinite_count": 0},
        {"pipeline": "Median + One-hot + Standard", "mean_score": 0.40, "std_score": 0.02},
        ranking=ranking,
        model_results=models,
        primary_metric="rmse",
    )
    text = " ".join(recommendations)

    assert "was lower by 0.1000 (in the preferred direction)" in text
    assert "was lower by 0.1000 (in the preferred direction) than Baseline (rmse)" in text
