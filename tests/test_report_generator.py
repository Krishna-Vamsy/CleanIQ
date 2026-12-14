import pandas as pd
from reportlab.platypus import Paragraph
from src.report_generator import _model_result_tables, _table, generate_pdf_report


def test_generate_pdf_report():
    ranking = pd.DataFrame({
        "pipeline": ["Baseline", "Median + Standard"],
        "mean_score": [0.70, 0.75],
        "std_score": [0.02, 0.03],
        "status": ["completed", "completed"],
    })
    model = pd.DataFrame({"model": ["Logistic Regression"], "accuracy": [0.72]})
    pdf = generate_pdf_report(
        "CleanIQ Analysis",
        {"Rows": 100, "Columns": 5, "Target": "label"},
        {"quality_score": 85, "missing_pct": 2, "duplicate_count": 1,
         "outlier_count": 3, "constant_columns": [], "infinite_count": 0},
        ["Review the ranking.", "Reserve the test set."],
        ranking=ranking,
        model_results=model,
        before_after={"before_rows": 100, "after_rows": 100,
                      "before_columns": 5, "after_columns": 5,
                      "before_missing": 4, "after_missing": 0,
                      "before_duplicates": 2, "after_duplicates": 0},
    )
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 1000


def test_report_tables_wrap_long_values_and_fit_available_width():
    ranking_table = _table(
        [["Pipeline", "Mean score"], ["IQR-capped Median + One-hot + Standard", "0.8500"]],
        [100, 70],
    )
    assert isinstance(ranking_table._cellvalues[1][0], Paragraph)
    assert ranking_table._cellvalues[1][0].getPlainText() == "IQR-capped Median + One-hot + Standard"
    assert ranking_table.wrap(170, 700)[0] <= 170

    columns = ["model", "preprocessing"] + [f"metric_{index}" for index in range(10)]
    results = pd.DataFrame([["Random Forest", "Median + One-hot + Standard"] + [0.9] * 10], columns=columns)
    tables = _model_result_tables(results, 490)

    assert len(tables) > 1
    rendered_headers = [
        cell.getPlainText()
        for table in tables
        for cell in table._cellvalues[0]
    ]
    for column in columns:
        assert column.replace("_", " ") in rendered_headers
    assert all(table.wrap(490, 700)[0] <= 490 for table in tables)


def _pdf_page_count(pdf: bytes) -> int:
    import re

    return len(re.findall(rb"/Type\s*/Page\b", pdf))


def test_short_report_flows_without_forced_blank_page():
    pdf = generate_pdf_report(
        "Compact report",
        {"Dataset": "sample.csv", "Rows": 20},
        {"quality_score": 100, "missing_pct": 0, "duplicate_count": 0,
         "outlier_count": 0, "constant_columns": [], "infinite_count": 0},
        ["No critical issues were detected."],
    )

    assert _pdf_page_count(pdf) == 1


def test_long_model_table_splits_across_pages():
    model = pd.DataFrame({
        "model": [f"Model {index}" for index in range(45)],
        "accuracy": [0.8] * 45,
    })
    pdf = generate_pdf_report(
        "Long report",
        {"Dataset": "sample.csv", "Rows": 200},
        {"quality_score": 90, "missing_pct": 1, "duplicate_count": 0,
         "outlier_count": 2, "constant_columns": [], "infinite_count": 0},
        ["Review results on the reserved split."],
        model_results=model,
    )

    assert _pdf_page_count(pdf) >= 2
