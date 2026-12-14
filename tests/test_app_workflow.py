import pandas as pd
from streamlit.testing.v1 import AppTest

from views.session_state import clear_experiment_state, initialize_dataset


def test_app_navigation_preserves_experiment_results():
    app = AppTest.from_file("app.py").run(timeout=20)
    app.session_state["model_results"] = "saved-results"
    app.run(timeout=20)

    assert app.session_state["model_results"] == "saved-results"
    assert not app.exception


def test_upload_requires_target_and_clears_results_when_target_changes():
    app = AppTest.from_file("app.py").run(timeout=20)
    app.session_state["df"] = pd.DataFrame({
        "feature": list(range(20)),
        "label": [0, 1] * 10,
    })
    app.session_state["dataset_name"] = "test.csv"
    app.session_state["dataset_source"] = "Test"
    app.session_state["dataset_fingerprint"] = "test-fingerprint"
    app.radio(key="navigation_page").set_value("Upload Dataset")
    app.run(timeout=20)

    assert app.selectbox(key="target_select").value == "— Select a target —"
    app.selectbox(key="target_select").set_value("label")
    app.run(timeout=20)
    assert app.session_state["target"] == "label"

    app.session_state["ranking"] = "stale-ranking"
    app.selectbox(key="target_select").set_value("feature")
    app.run(timeout=20)

    assert app.session_state["target"] == "feature"
    assert "ranking" not in app.session_state


def test_optimization_comparison_and_recommendations_flow():
    app = AppTest.from_file("app.py").run(timeout=20)
    df = pd.DataFrame({
        "feature": list(range(60)),
        "category": ["A", "B"] * 30,
        "label": [0, 1] * 30,
    })
    app.session_state["df"] = df
    app.session_state["clean_df"] = df.copy()
    app.session_state["dataset_name"] = "test.csv"
    app.session_state["dataset_source"] = "Test"
    app.session_state["dataset_fingerprint"] = "e2e-fingerprint"
    app.radio(key="navigation_page").set_value("Upload Dataset")
    app.run(timeout=20)
    app.selectbox(key="target_select").set_value("label")
    app.run(timeout=20)

    app.radio(key="navigation_page").set_value("Intelligent Pipeline Optimisation")
    app.run(timeout=20)
    app.button[0].click()
    app.run(timeout=120)
    assert app.session_state["best_pipeline"] is not None
    assert app.session_state["X_train"].index.equals(app.session_state["y_train"].index)

    app.radio(key="navigation_page").set_value("Model Performance Comparison")
    app.run(timeout=20)
    app.multiselect(key="models_select").set_value(["Logistic Regression"])
    app.button[0].click()
    app.run(timeout=120)
    results = app.session_state["model_results"]
    assert results["status"].eq("completed").any()
    assert "Baseline" in results["preprocessing"].values
    assert app.session_state["final_pipeline"] is not None

    app.radio(key="navigation_page").set_value("Recommendations")
    app.run(timeout=40)
    assert app.session_state["cleaned_quality"]["quality_score"] >= 0
    app.button[0].click()
    app.run(timeout=40)
    app.radio(key="navigation_page").set_value("Export and Reports")
    app.run(timeout=40)
    app.button[0].click()
    app.run(timeout=40)
    assert not app.exception


def test_dataset_initialization_clears_stale_experiment_state():
    state = {
        "ranking": "old-ranking",
        "best_pipeline": "old-pipeline",
        "model_results": "old-results",
        "final_pipeline": "old-model",
        "target": "old-target",
    }

    removed = initialize_dataset(
        state,
        pd.DataFrame({"feature": [1, 1, 2], "label": [0, 0, 1]}),
        "data.csv",
        "Uploaded by user",
        "fingerprint",
    )

    assert removed == 1
    assert state["target"] is None
    assert state["clean_df"].equals(state["df"].drop_duplicates())
    assert not any(key in state for key in ("ranking", "best_pipeline", "model_results", "final_pipeline"))


def test_clear_experiment_state_removes_split_and_model_artifacts():
    state = {
        "X_train": "train",
        "y_test": "test",
        "model_results": "results",
        "clean_df": "manual-cleaned-data",
    }

    clear_experiment_state(state)

    assert state == {"clean_df": "manual-cleaned-data"}
