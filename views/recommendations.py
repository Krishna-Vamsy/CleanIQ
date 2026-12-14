import streamlit as st
from src.quality_assessment import assess_quality
from src.recommendation_engine import generate_recommendations
from src.report_generator import generate_pdf_report
from src.pipeline_optimizer import create_cleaned_dataset, create_quality_dataset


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

    clean_input = st.session_state.get("clean_df", df)
    cleaned_dataset = st.session_state.get("best_cleaned_dataset")
    target = st.session_state.get("target")
    excluded = st.session_state.get("excluded_columns", [])
    cached_delivery_matches = (
        cleaned_dataset is not None
        and cleaned_dataset.attrs.get("pipeline") == best["pipeline"]
        and cleaned_dataset.attrs.get("target") == target
        and cleaned_dataset.attrs.get("excluded_columns") == tuple(excluded)
        and cleaned_dataset.attrs.get("dataset_fingerprint")
        == st.session_state.get("dataset_fingerprint")
    ) if best else False
    if best and not cached_delivery_matches:
        cleaned_dataset = None
        try:
            cleaned_dataset = create_cleaned_dataset(
                df,
                target,
                excluded,
                best["pipeline"],
            )
            cleaned_dataset.attrs["dataset_fingerprint"] = st.session_state.get("dataset_fingerprint")
            st.session_state.best_cleaned_dataset = cleaned_dataset
        except Exception as exc:
            st.error(f"The cleaned delivery dataset could not be generated: {exc}")
    quality_dataset = st.session_state.get("cleaned_quality_dataset")
    quality_cache_matches = (
        quality_dataset is not None
        and quality_dataset.attrs.get("pipeline") == best["pipeline"]
        and quality_dataset.attrs.get("target") == target
        and quality_dataset.attrs.get("excluded_columns") == tuple(excluded)
        and quality_dataset.attrs.get("dataset_fingerprint")
        == st.session_state.get("dataset_fingerprint")
    ) if best else False
    if best and not quality_cache_matches:
        quality_dataset = None
        try:
            quality_dataset = create_quality_dataset(df, target, excluded, best["pipeline"])
            quality_dataset.attrs["dataset_fingerprint"] = st.session_state.get("dataset_fingerprint")
            st.session_state.cleaned_quality_dataset = quality_dataset
        except Exception as exc:
            st.error(f"The after-cleaning quality dataset could not be generated: {exc}")
    elif not best:
        quality_dataset = clean_input

    st.markdown("### Quality after cleaning")
    if quality_dataset is None:
        cleaned_quality = None
        st.session_state.cleaned_quality = None
        st.info("The after-cleaning quality score is unavailable until a cleaned quality dataset can be generated.")
    else:
        cleaned_quality = assess_quality(quality_dataset)
        st.session_state.cleaned_quality = cleaned_quality
        q1, q2, q3 = st.columns(3)
        q1.metric("Data quality score", f"{cleaned_quality['quality_score']:.1f}/100")
        q2.metric("Duplicate rows remaining", f"{cleaned_quality['duplicate_count']:,}")
        q3.metric("Rows in cleaned dataset", f"{len(quality_dataset):,}")
        if tuple(df.columns) != tuple(quality_dataset.columns):
            st.caption("Before/after quality scores use different column schemas and are descriptive, not directly comparable.")
        else:
            st.caption("Scores use the same source columns before encoding/scaling; the expanded ML-ready export is a separate artifact.")

    st.divider()
    recommendation_before_after = None
    if quality_dataset is not None and cleaned_quality is not None:
        recommendation_before_after = {
            "before_quality_score": quality["quality_score"],
            "after_quality_score": cleaned_quality["quality_score"],
            "quality_scores_comparable": tuple(df.columns) == tuple(quality_dataset.columns),
            "before_missing": int(df.isna().sum().sum()),
            "after_missing": int(quality_dataset.isna().sum().sum()),
            "operation": (
                "selected preprocessing" if best else "manual cleaning and duplicate removal"
            ),
        }
    recs = generate_recommendations(
        df,
        quality,
        best,
        ranking=ranking,
        model_results=model_results,
        primary_metric=st.session_state.get("optimization_metric"),
        before_after=recommendation_before_after,
        removed_duplicates=st.session_state.get(
            "optimization_removed_duplicates",
            quality.get("duplicate_count", 0) if ranking is not None else 0,
        ),
    )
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
    completed_models = (
        int(model_results["status"].eq("completed").sum())
        if model_results is not None and "status" in model_results else 0
    )
    model_evaluation_complete = (
        model_results is not None and completed_models == len(model_results) and completed_models > 0
    )

    st.divider()
    st.markdown("### Next actions")
    if best is None:
        st.markdown("- Run the Quick optimisation mode first.\n- Use 3-fold cross-validation as a reproducible initial benchmark.\n- Review the pipeline ranking before choosing a final model.")
    elif not model_evaluation_complete:
        st.markdown("- Open **Model Performance Comparison**.\n- Evaluate the selected models on the reserved held-out test set.\n- Use test metrics only for final reporting, not pipeline selection.")
    else:
        st.markdown("- Review the held-out model metrics and confusion matrix or residual chart.\n- Document all exportable findings in the project report.\n- State that an improvement is experimental and not proof of causation.")

    st.divider()
    st.markdown("### Download Analysis Report")
    if st.button("Generate PDF report", type="primary", use_container_width=True):
        if best and cleaned_dataset is None:
            st.error("Cannot generate the report because the cleaned delivery dataset could not be created.")
            return
        if quality_dataset is None or cleaned_quality is None:
            st.error("Cannot include a post-cleaning quality score in the report because it is unavailable.")
            return
        after_quality = cleaned_quality
        schema_comparable = tuple(df.columns) == tuple(quality_dataset.columns)
        before_after = {
            "before_rows": len(df), "after_rows": len(quality_dataset),
            "before_columns": len(df.columns), "after_columns": len(quality_dataset.columns),
            "before_missing": int(df.isna().sum().sum()),
            "after_missing": int(quality_dataset.isna().sum().sum()),
            "before_duplicates": int(df.duplicated().sum()),
            "after_duplicates": int(quality_dataset.duplicated().sum()),
            "before_quality_score": quality["quality_score"],
            "after_quality_score": after_quality["quality_score"],
            "quality_scores_comparable": schema_comparable,
        }
        settings = st.session_state.get("optimization_settings", {})
        if model_evaluation_complete:
            evaluation_status = "Held-out model evaluation completed"
        elif completed_models:
            evaluation_status = f"Partial held-out evaluation: {completed_models}/{len(model_results)} candidates completed"
        else:
            evaluation_status = "Incomplete: no held-out model evaluation completed"
        overview = {
            "Dataset": st.session_state.get("dataset_name", "Uploaded dataset"),
            "Source": st.session_state.get("dataset_source", "Local"),
            "Target": st.session_state.get("target", "Not configured"),
            "Rows excluded for missing target": (
                int(df[target].isna().sum()) if target is not None and target in df.columns else "Not applicable"
            ),
            "Excluded features": ", ".join(map(str, st.session_state.get("excluded_columns", []))) or "None",
            "Problem type": st.session_state.get("problem_type", "Not configured"),
            "Optimization status": "Completed" if best else "Incomplete: no selected preprocessing pipeline",
            "Experiment status": evaluation_status,
            "Optimisation mode": settings.get("mode", "Not run"),
            "CV folds": settings.get("cv_folds", "Not run"),
            "Reference model": settings.get("reference_model", "Not selected"),
            "Random seed": 42,
            "Primary metric": st.session_state.get("optimization_metric", "Not selected"),
            "Selected preprocessing": best["pipeline"] if best else "Not selected",
            "Diagnostic model": st.session_state.get("comparison_selection", "Not selected"),
            "ML-ready delivery rows": len(cleaned_dataset) if cleaned_dataset is not None else "Not generated",
            "ML-ready delivery columns": (
                len(cleaned_dataset.columns) if cleaned_dataset is not None else "Not generated"
            ),
            "ML-ready duplicate rows": (
                int(cleaned_dataset.duplicated().sum()) if cleaned_dataset is not None else "Not generated"
            ),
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

    st.caption("Recommendations reflect measured data quality and completed experiment results. They do not establish causality.")
