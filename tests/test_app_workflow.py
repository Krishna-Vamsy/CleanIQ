from io import BytesIO

import pandas as pd
from streamlit.testing.v1 import AppTest

from views.session_state import clear_experiment_state, initialize_dataset


def test_app_navigation_preserves_experiment_results():
    app = AppTest.from_file("app.py").run(timeout=20)
    app.session_state["model_results"] = "saved-results"
    app.run(timeout=20)

    assert app.session_state["model_results"] == "saved-results"
    assert not app.exception


def test_home_page_hides_dataset_metrics_and_keeps_sample_button():
    app = AppTest.from_file("app.py").run(timeout=20)

    button_labels = {button.label for button in app.button}
    home_markdown = "\n".join(element.value for element in app.markdown)

    assert "Upload Dataset" not in button_labels
    assert "Try Sample Dataset" in button_labels
    assert "Dataset rows" not in home_markdown
    assert "Dataset columns" not in home_markdown
    assert "Data quality score" not in home_markdown


def test_next_page_navigation_is_available_on_every_page():
    pages = [
        "Home",
        "Upload Dataset",
        "Data Quality Assessment",
        "Data Cleaning",
        "Intelligent Pipeline Optimisation",
        "Model Performance Comparison",
        "Recommendations",
        "Export and Reports",
        "About the Project",
    ]
    app = AppTest.from_file("app.py").run(timeout=20)

    for index, page in enumerate(pages):
        next_page = pages[(index + 1) % len(pages)]
        app.radio(key="navigation_page").set_value(page)
        app.run(timeout=20)
        app.button(key=f"next_page_{page}").click()
        app.run(timeout=20)
        assert app.session_state["active_page"] == next_page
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

    assert all(button.label != "Continue to Data Quality Assessment" for button in app.button)
    assert app.button(key="next_page_Upload Dataset")
    assert app.selectbox(key="target_select").value == "— Select a target —"
    app.selectbox(key="target_select").set_value("label")
    app.run(timeout=20)
    assert app.session_state["target"] == "label"

    app.session_state["ranking"] = "stale-ranking"
    app.selectbox(key="target_select").set_value("feature")
    app.run(timeout=20)

    assert app.session_state["target"] == "feature"
    assert "ranking" not in app.session_state


def test_intelligent_cleaning_mode_redirects_to_pipeline_optimization():
    app = AppTest.from_file("app.py").run(timeout=20)
    app.session_state["df"] = pd.DataFrame({
        "feature": list(range(20)),
        "label": [0, 1] * 10,
    })
    app.session_state["target"] = "label"
    app.session_state["problem_type"] = "classification"
    app.radio(key="navigation_page").set_value("Data Cleaning")
    app.run(timeout=20)

    cleaning_mode = next(radio for radio in app.radio if radio.label == "Cleaning mode")
    cleaning_mode.set_value("Intelligent Automated Cleaning")
    app.run(timeout=20)

    assert app.session_state["active_page"] == "Intelligent Pipeline Optimisation"
    assert not app.exception


def test_optimization_comparison_and_recommendations_flow(monkeypatch):
    report_overview = {}

    def capture_report(_title, overview, *_args, **_kwargs):
        report_overview.update(overview)
        return b"%PDF-test"

    monkeypatch.setattr("views.export.generate_pdf_report", capture_report)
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
    assert "final_pipelines" not in app.session_state
    assert app.session_state["fitted_diagnostic_choice"] is not None

    app.radio(key="navigation_page").set_value("Recommendations")
    app.run(timeout=40)
    assert app.session_state["cleaned_quality"]["quality_score"] >= 0
    assert "best_cleaned_csv" not in app.session_state
    assert "best_cleaned_dataset" not in app.session_state
    assert "analysis_report_pdf" not in app.session_state
    assert all(button.label != "Generate PDF report" for button in app.button)
    assert not app.get("download_button")
    app.radio(key="navigation_page").set_value("Export and Reports")
    app.run(timeout=40)
    assert "best_cleaned_csv" not in app.session_state
    assert "best_cleaned_csv_metadata" not in app.session_state
    app.button(key="generate_analysis_report").click()
    app.run(timeout=40)
    report_metadata = app.session_state["best_cleaned_csv_metadata"].copy()
    assert report_metadata["rows"] > 0
    assert isinstance(app.session_state["analysis_report_pdf"], bytes)
    assert all(
        "Memory check before" not in caption.value
        for caption in app.get("caption")
    )
    assert report_overview["ML-ready delivery rows"] == report_metadata["rows"]
    assert report_overview["ML-ready delivery columns"] == report_metadata["columns"]
    assert report_overview["ML-ready duplicate rows"] == report_metadata["duplicate_rows"]
    downloads = app.get("download_button")
    assert {widget.label for widget in downloads} == {
        "Download analysis report PDF",
        "Download model evaluation CSV",
        "Download pipeline comparison CSV",
    }

    app.button(key="prepare_cleaned_dataset_csv").click()
    app.run(timeout=40)
    assert isinstance(app.session_state["best_cleaned_csv"], bytes)
    exported = pd.read_csv(BytesIO(app.session_state["best_cleaned_csv"]))
    csv_metadata = {
        "rows": len(exported),
        "columns": len(exported.columns),
        "duplicate_rows": int(exported.duplicated().sum()),
    }
    assert app.session_state["best_cleaned_csv_metadata"] == report_metadata
    assert csv_metadata == report_metadata
    assert isinstance(app.session_state["analysis_report_pdf"], bytes)
    assert all(
        "Memory check before" not in caption.value
        for caption in app.get("caption")
    )
    assert "best_cleaned_dataset" not in app.session_state
    downloads = app.get("download_button")
    assert {widget.label for widget in downloads} == {
        "Download analysis report PDF",
        "Download cleaned dataset CSV",
        "Download model evaluation CSV",
        "Download pipeline comparison CSV",
    }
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
    assert "clean_df" not in state
    assert state["clean_history"] == [{"action": "Removed exact duplicates", "affected": 1}]
    assert not any(key in state for key in ("ranking", "best_pipeline", "model_results", "final_pipeline"))


def test_clear_experiment_state_removes_split_and_model_artifacts():
    state = {
        "X_train": "train",
        "y_test": "test",
        "model_results": "results",
        "best_cleaned_csv": b"large export",
        "best_cleaned_csv_metadata": {"rows": 1},
        "best_cleaned_csv_signature": ("fingerprint",),
        "analysis_report_pdf": b"stale report",
        "clean_df": "manual-cleaned-data",
    }

    clear_experiment_state(state)

    assert state == {"clean_df": "manual-cleaned-data"}
