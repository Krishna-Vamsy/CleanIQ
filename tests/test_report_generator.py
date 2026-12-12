import pandas as pd
from src.report_generator import generate_pdf_report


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
