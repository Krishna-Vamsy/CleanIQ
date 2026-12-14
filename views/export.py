from io import BytesIO
import streamlit as st
import pandas as pd
import joblib
from src.report_generator import generate_pdf_report
from src.quality_assessment import assess_quality
from src.recommendation_engine import generate_recommendations
from src.pipeline_optimizer import create_cleaned_dataset, create_quality_dataset


def render():
    st.title("Export and Reports")
    df = st.session_state.get("df")
    if df is None:
        st.warning("Upload a dataset first."); return
    clean_df = st.session_state.get("clean_df", df)
    best = st.session_state.get("best_pipeline")
    target = st.session_state.get("target")
    excluded = st.session_state.get("excluded_columns", [])
    fingerprint = st.session_state.get("dataset_fingerprint")
    automatic = st.session_state.get("best_cleaned_dataset")
    quality_df = st.session_state.get("cleaned_quality_dataset")
    if best:
        delivery_matches = (
            automatic is not None
            and automatic.attrs.get("pipeline") == best["pipeline"]
            and automatic.attrs.get("target") == target
            and automatic.attrs.get("excluded_columns") == tuple(excluded)
            and automatic.attrs.get("dataset_fingerprint") == fingerprint
        )
        quality_matches = (
            quality_df is not None
            and quality_df.attrs.get("pipeline") == best["pipeline"]
            and quality_df.attrs.get("target") == target
            and quality_df.attrs.get("excluded_columns") == tuple(excluded)
            and quality_df.attrs.get("dataset_fingerprint") == fingerprint
        )
        try:
            if not delivery_matches:
                automatic = create_cleaned_dataset(df, target, excluded, best["pipeline"])
                automatic.attrs["dataset_fingerprint"] = fingerprint
                st.session_state.best_cleaned_dataset = automatic
            if not quality_matches:
                quality_df = create_quality_dataset(df, target, excluded, best["pipeline"])
                quality_df.attrs["dataset_fingerprint"] = fingerprint
                st.session_state.cleaned_quality_dataset = quality_df
        except Exception as exc:
            st.error(f"Cleaned exports could not be generated: {exc}")
            automatic = None
            quality_df = None
    else:
        quality_df = clean_df
    st.markdown("### Best cleaned dataset")
    if automatic is not None:
        st.caption(
            f"Best pipeline: {automatic.attrs.get('pipeline', 'selected pipeline')}. "
            "Preprocessing is fitted on the full source data for delivery, not to estimate held-out performance."
        )
        st.download_button(
            "Download best cleaned dataset (CSV)",
            automatic.to_csv(index=False).encode("utf-8"),
            "cleaniq_best_cleaned_dataset.csv", "text/csv", use_container_width=True,
        )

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
        buffer = BytesIO()
        joblib.dump(st.session_state.final_pipeline, buffer)
        st.download_button("Download selected trained Joblib pipeline", buffer.getvalue(),
                           "cleaniq_pipeline.joblib")

    if st.button("Generate PDF analysis report", type="primary"):
        if quality_df is None:
            st.error("Cannot create the report because the post-cleaning quality dataset is unavailable.")
            return
        quality = assess_quality(df)
        after_quality = assess_quality(quality_df)
        target = target or "Not configured"
        model_results = st.session_state.get("model_results")
        completed_models = (
            int(model_results["status"].eq("completed").sum())
            if model_results is not None and "status" in model_results else 0
        )
        if model_results is not None and completed_models == len(model_results) and completed_models > 0:
            evaluation_status = "Held-out model evaluation completed"
        elif completed_models:
            evaluation_status = f"Partial held-out evaluation: {completed_models}/{len(model_results)} candidates completed"
        else:
            evaluation_status = "Incomplete: no held-out model evaluation completed"
        settings = st.session_state.get("optimization_settings", {})
        before_after = {
            "before_rows": len(df), "after_rows": len(quality_df),
            "before_columns": len(df.columns), "after_columns": len(quality_df.columns),
            "before_missing": int(df.isna().sum().sum()),
            "after_missing": int(quality_df.isna().sum().sum()),
            "before_duplicates": int(df.duplicated().sum()),
            "after_duplicates": int(quality_df.duplicated().sum()),
            "before_quality_score": quality["quality_score"],
            "after_quality_score": after_quality["quality_score"],
            "quality_scores_comparable": tuple(df.columns) == tuple(quality_df.columns),
            "operation": (
                "selected preprocessing" if best else "manual cleaning and duplicate removal"
            ),
        }
        recommendations = generate_recommendations(
            df,
            quality,
            best,
            ranking=ranking,
            model_results=model_results,
            primary_metric=settings.get("metric"),
            before_after=before_after,
            removed_duplicates=st.session_state.get(
                "optimization_removed_duplicates",
                quality.get("duplicate_count", 0) if ranking is not None else 0,
            ),
        )
        pdf = generate_pdf_report("CleanIQ – Intelligent Data Cleaning Analysis",
                                  {
                                      "Dataset": st.session_state.get("dataset_name", "Uploaded dataset"),
                                      "Rows": len(df), "Columns": len(df.columns), "Target": target,
                                      "Rows excluded for missing target": (
                                          int(df[target].isna().sum())
                                          if target != "Not configured" and target in df.columns
                                          else "Not applicable"
                                      ),
                                      "Excluded features": ", ".join(map(str, st.session_state.get("excluded_columns", []))) or "None",
                                      "Problem type": st.session_state.get("problem_type", "Not configured"),
                                      "Optimization status": "Completed" if best else "Incomplete: no selected preprocessing pipeline",
                                      "Optimisation mode": settings.get("mode", "Not run"),
                                      "CV folds": settings.get("cv_folds", "Not run"),
                                      "Reference model": settings.get("reference_model", "Not selected"),
                                      "Primary metric": settings.get("metric", "Not selected"),
                                      "Random seed": 42,
                                      "Experiment status": evaluation_status,
                                      "Diagnostic model": st.session_state.get("comparison_selection", "Not selected"),
                                      "Selected preprocessing": best["pipeline"] if best else "Not selected",
                                      "ML-ready delivery rows": len(automatic) if automatic is not None else "Not generated",
                                      "ML-ready delivery columns": (
                                          len(automatic.columns) if automatic is not None else "Not generated"
                                      ),
                                      "ML-ready duplicate rows": (
                                          int(automatic.duplicated().sum()) if automatic is not None else "Not generated"
                                      ),
                                  },
                                  quality, recommendations, ranking=ranking,
                                  model_results=model_results, before_after=before_after)
        st.download_button("Download PDF report", pdf, "cleaniq_analysis_report.pdf", "application/pdf")
