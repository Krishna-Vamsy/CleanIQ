import streamlit as st
from src.quality_assessment import assess_quality
from src.recommendation_engine import generate_recommendations
from src.report_generator import generate_pdf_report
from src.pipeline_optimizer import create_cleaned_dataset


def render():
    st.title("Recommendations")
    df = st.session_state.get("df")

    if df is None:
        st.info("No dataset is loaded yet.")
        st.markdown("1. Open **Upload Dataset** and load a CSV, Excel file or the synthetic sample.\n2. Select the target and problem type.\n3. Visit **Data Quality Assessment** and then run pipeline optimisation.")
        return

    quality = st.session_state.get("quality")
    if quality is None:
        quality = assess_quality(df)
        st.session_state.quality = quality

    best = st.session_state.get("best_pipeline")
    ranking = st.session_state.get("ranking")
    model_results = st.session_state.get("model_results")

    c1, c2, c3 = st.columns(3)
    c1.metric("Data quality", f"{quality['quality_score']:.1f}/100")
    c2.metric("Missing values", f"{quality['missing_pct']:.2f}%")
    c3.metric("Duplicate rows", f"{quality['duplicate_count']:,}")

    st.divider()
    recs = generate_recommendations(df, quality, best)
    st.markdown("### Evidence-based recommendation")
    if best:
        st.success(f"**Top cross-validation candidate:** {best['pipeline']} - mean score {best['mean_score']:.4f} +/- {best['std_score']:.4f}")
    else:
        st.info("The preprocessing ranking is not available yet. Run **Intelligent Pipeline Optimisation** to generate a measured recommendation.")

    for index, rec in enumerate(recs, start=1):
        st.markdown(f"**{index}.** {rec}")

    if ranking is not None:
        st.markdown("### Alternative strategies")
        completed = ranking.dropna(subset=["mean_score"]).copy()
        if not completed.empty:
            alternatives = completed.iloc[1:4]
            if not alternatives.empty:
                st.dataframe(alternatives[["pipeline", "mean_score", "std_score", "status"]], use_container_width=True, hide_index=True)

    if model_results is not None:
        st.markdown("### Final model evidence")
        st.dataframe(model_results, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Next actions")
    if best is None:
        st.markdown("- Run the Quick optimisation mode first.\n- Use 3-fold cross-validation as a reproducible initial benchmark.\n- Review the pipeline ranking before choosing a final model.")
    elif model_results is None:
        st.markdown("- Open **Model Performance Comparison**.\n- Evaluate the selected models on the reserved held-out test set.\n- Use test metrics only for final reporting, not pipeline selection.")
    else:
        st.markdown("- Review the held-out model metrics and confusion matrix or residual chart.\n- Document all exportable findings in the project report.\n- State that an improvement is experimental and not proof of causation.")

    st.divider()
    st.markdown("### Download Analysis Report")
    if st.button("Generate PDF report", type="primary", use_container_width=True):
        clean_df = st.session_state.get("clean_df", df)
        if best and st.session_state.get("target"):
            try:
                clean_df = create_cleaned_dataset(
                    df,
                    st.session_state["target"],
                    st.session_state.get("excluded_columns", []),
                    best["pipeline"],
                )
                st.session_state.best_cleaned_dataset = clean_df
            except Exception as exc:
                st.warning(f"The best cleaned delivery dataset could not be generated: {exc}")
        before_after = {
            "before_rows": len(df), "after_rows": len(clean_df),
            "before_columns": len(df.columns), "after_columns": len(clean_df.columns),
            "before_missing": int(df.isna().sum().sum()),
            "after_missing": int(clean_df.isna().sum().sum()) if hasattr(clean_df, "isna") else 0,
            "before_duplicates": int(df.duplicated().sum()),
            "after_duplicates": int(clean_df.duplicated().sum()) if hasattr(clean_df, "duplicated") else 0,
        }
        overview = {
            "Dataset": st.session_state.get("dataset_name", "Uploaded dataset"),
            "Source": st.session_state.get("dataset_source", "Local"),
            "Target": st.session_state.get("target", "Not configured"),
            "Problem type": st.session_state.get("problem_type", "Not configured"),
            "Rows": len(df), "Columns": len(df.columns),
        }
        pdf_bytes = generate_pdf_report(
            "CleanIQ - Intelligent Data Cleaning Analysis", overview, quality, recs,
            ranking=ranking, model_results=model_results, before_after=before_after,
        )
        st.download_button("Download PDF Analysis Report", pdf_bytes,
                           "cleaniq_analysis_report.pdf", "application/pdf",
                           use_container_width=True)

        if best and st.session_state.get("best_cleaned_dataset") is not None:
            best_cleaned = st.session_state.best_cleaned_dataset
            st.info("The CSV below is a full-data preprocessing refit for delivery. It is not used to claim leakage-free experimental performance.")
            st.download_button("Download Best Cleaned Dataset (CSV)",
                               best_cleaned.to_csv(index=False).encode("utf-8"),
                               "cleaniq_best_cleaned_dataset.csv", "text/csv",
                               use_container_width=True)

    cleaned_versions = st.session_state.get("cleaned_versions", {})
    if cleaned_versions:
        st.divider()
        st.markdown("### Cleaned Dataset Versions")
        st.caption("Each version is a fitted candidate preprocessing preview. These previews are kept separate from the held-out test experiment.")
        for pipeline_name, cleaned in cleaned_versions.items():
            safe_name = pipeline_name.lower().replace(" ", "_").replace("+", "plus")
            with st.expander(pipeline_name):
                st.caption(f"Shape: {cleaned.shape[0]} rows x {cleaned.shape[1]} transformed columns")
                st.download_button("Download this cleaned version",
                                   cleaned.to_csv(index=False).encode("utf-8"),
                                   f"cleaniq_cleaned_{safe_name}.csv", "text/csv",
                                   key=f"download_cleaned_{safe_name}")

    st.caption("Recommendations are rule-based and derived from measured data characteristics and cross-validation results. They do not establish causality.")
