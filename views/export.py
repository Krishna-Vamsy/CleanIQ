from io import BytesIO
import streamlit as st
import pandas as pd
import joblib
from src.report_generator import generate_pdf_report


def excel_download(df: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data")
    return buffer.getvalue()


def render():
    st.title("Export and Reports")
    df = st.session_state.get("df")
    if df is None:
        st.warning("Upload a dataset first."); return
    clean_df = st.session_state.get("clean_df", df)
    c1, c2 = st.columns(2)
    c1.download_button("Cleaned dataset (CSV)", clean_df.to_csv(index=False).encode("utf-8"),
                       "cleaniq_cleaned.csv", "text/csv", use_container_width=True)
    c2.download_button("Cleaned dataset (Excel)", excel_download(clean_df),
                       "cleaniq_cleaned.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)

    quality = st.session_state.get("quality", {})
    ranking = st.session_state.get("ranking")
    model_results = st.session_state.get("model_results")
    history = pd.DataFrame(st.session_state.get("clean_history", []))

    c3, c4 = st.columns(2)
    if ranking is not None:
        c3.download_button("Pipeline comparison (CSV)", ranking.to_csv(index=False).encode(),
                           "pipeline_comparison.csv", "text/csv", use_container_width=True)
    if model_results is not None:
        c4.download_button("Model evaluation (CSV)", model_results.to_csv(index=False).encode(),
                           "model_evaluation.csv", "text/csv", use_container_width=True)
    c5, c6 = st.columns(2)
    c5.download_button("Cleaning history (CSV)", history.to_csv(index=False).encode(),
                       "cleaning_history.csv", "text/csv", use_container_width=True)
    if st.session_state.get("best_pipeline"):
        import json
        config = json.dumps({"pipeline":st.session_state.best_pipeline, "random_state":42,
                             "test_split":0.2}, indent=2)
        c6.download_button("Recommendation config (JSON)", config, "cleaniq_config.json", "application/json", use_container_width=True)

    if st.session_state.get("final_pipeline"):
        if st.button("Download trained Joblib pipeline"):
            buffer = BytesIO(); joblib.dump(st.session_state.final_pipeline, buffer)
            st.download_button("Save .joblib", buffer.getvalue(), "cleaniq_pipeline.joblib")

    if st.button("Generate PDF analysis report", type="primary"):
        recommendations = []
        if st.session_state.get("best_pipeline"):
            recommendations.append("Recommended: " + st.session_state.best_pipeline["pipeline"])
        pdf = generate_pdf_report("CleanIQ – Intelligent Data Cleaning Analysis",
                                  {"Rows":len(df), "Columns":len(df.columns), "Target":st.session_state.get("target")},
                                  quality, recommendations)
        st.download_button("Download PDF report", pdf, "cleaniq_analysis_report.pdf", "application/pdf")
