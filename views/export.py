import streamlit as st

from src.data_cleaner import remove_duplicates
from src.pipeline_optimizer import (
    CLEANED_DATASET_FORMAT_VERSION,
    create_cleaned_dataset_csv,
    create_cleaned_dataset_metadata,
    create_quality_dataset,
)
from src.quality_assessment import assess_quality
from src.recommendation_engine import generate_recommendations
from src.report_generator import generate_pdf_report
from src.resource_monitor import memory_preflight


def _create_analysis_report(df):
    quality = st.session_state.get("quality")
    if quality is None:
        quality = assess_quality(df)
        st.session_state.quality = quality

    best = st.session_state.get("best_pipeline")
    ranking = st.session_state.get("ranking")
    model_results = st.session_state.get("model_results")
    target = st.session_state.get("target")
    excluded = st.session_state.get("excluded_columns", [])
    fingerprint = st.session_state.get("dataset_fingerprint")
    delivery_signature = (
        CLEANED_DATASET_FORMAT_VERSION,
        fingerprint,
        target,
        best["pipeline"] if best else None,
        tuple(excluded),
    )
    delivery_metadata = st.session_state.get("best_cleaned_csv_metadata")
    if best and (
        st.session_state.get("best_cleaned_csv_signature") != delivery_signature
        or delivery_metadata is None
    ):
        delivery_metadata = create_cleaned_dataset_metadata(
            df, target, excluded, best["pipeline"],
        )
        st.session_state.best_cleaned_csv_metadata = delivery_metadata
        st.session_state.best_cleaned_csv_signature = delivery_signature
    quality_dataset = st.session_state.get("cleaned_quality_dataset")

    if best:
        quality_matches = (
            quality_dataset is not None
            and quality_dataset.attrs.get("pipeline") == best["pipeline"]
            and quality_dataset.attrs.get("target") == target
            and quality_dataset.attrs.get("excluded_columns") == tuple(excluded)
            and quality_dataset.attrs.get("dataset_fingerprint") == fingerprint
        )
        if not quality_matches:
            quality_dataset = create_quality_dataset(
                df, target, excluded, best["pipeline"],
            )
            quality_dataset.attrs["dataset_fingerprint"] = fingerprint
            st.session_state.cleaned_quality_dataset = quality_dataset
    else:
        quality_dataset = st.session_state.get("clean_df")
        if quality_dataset is None:
            quality_dataset, _ = remove_duplicates(df)

    cleaned_quality = assess_quality(quality_dataset)
    st.session_state.cleaned_quality = cleaned_quality
    schema_comparable = tuple(df.columns) == tuple(quality_dataset.columns)
    before_after = {
        "before_rows": len(df),
        "after_rows": len(quality_dataset),
        "before_columns": len(df.columns),
        "after_columns": len(quality_dataset.columns),
        "before_missing": int(df.isna().sum().sum()),
        "after_missing": int(quality_dataset.isna().sum().sum()),
        "before_duplicates": int(df.duplicated().sum()),
        "after_duplicates": int(quality_dataset.duplicated().sum()),
        "before_quality_score": quality["quality_score"],
        "after_quality_score": cleaned_quality["quality_score"],
        "quality_scores_comparable": schema_comparable,
        "operation": (
            "selected preprocessing" if best
            else "manual cleaning and duplicate removal"
        ),
    }
    recommendation_before_after = {
        "before_quality_score": quality["quality_score"],
        "after_quality_score": cleaned_quality["quality_score"],
        "quality_scores_comparable": schema_comparable,
        "before_missing": before_after["before_missing"],
        "after_missing": before_after["after_missing"],
        "operation": before_after["operation"],
    }
    recommendations = generate_recommendations(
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

    completed_models = (
        int(model_results["status"].eq("completed").sum())
        if model_results is not None and "status" in model_results else 0
    )
    if model_results is not None and completed_models == len(model_results) and completed_models:
        evaluation_status = "Held-out model evaluation completed"
    elif completed_models:
        evaluation_status = (
            f"Partial held-out evaluation: {completed_models}/"
            f"{len(model_results)} candidates completed"
        )
    else:
        evaluation_status = "Incomplete: no held-out model evaluation completed"

    settings = st.session_state.get("optimization_settings", {})
    overview = {
        "Dataset": st.session_state.get("dataset_name", "Uploaded dataset"),
        "Source": st.session_state.get("dataset_source", "Local"),
        "Target": target or "Not configured",
        "Rows excluded for missing target": (
            int(df[target].isna().sum())
            if target is not None and target in df.columns else "Not applicable"
        ),
        "Excluded features": ", ".join(map(str, excluded)) or "None",
        "Problem type": st.session_state.get("problem_type", "Not configured"),
        "Optimization status": (
            "Completed" if best
            else "Incomplete: no selected preprocessing pipeline"
        ),
        "Experiment status": evaluation_status,
        "Optimisation mode": settings.get("mode", "Not run"),
        "CV folds": settings.get("cv_folds", "Not run"),
        "Reference model": settings.get("reference_model", "Not selected"),
        "Random seed": 42,
        "Primary metric": st.session_state.get("optimization_metric", "Not selected"),
        "Selected preprocessing": best["pipeline"] if best else "Not selected",
        "Diagnostic model": st.session_state.get("comparison_selection", "Not selected"),
        "ML-ready delivery rows": delivery_metadata.get("rows", "Not prepared"),
        "ML-ready delivery columns": delivery_metadata.get("columns", "Not prepared"),
        "ML-ready duplicate rows": delivery_metadata.get("duplicate_rows", "Not prepared"),
        "Rows": len(df),
        "Columns": len(df.columns),
    }
    return generate_pdf_report(
        "CleanIQ - Intelligent Data Cleaning Analysis",
        overview,
        quality,
        recommendations,
        ranking=ranking,
        model_results=model_results,
        before_after=before_after,
    )


def render():
    st.title("Export and Reports")
    df = st.session_state.get("df")
    if df is None:
        st.warning("Upload a dataset first.")
        return

    best = st.session_state.get("best_pipeline")
    target = st.session_state.get("target")
    excluded = st.session_state.get("excluded_columns", [])
    delivery_signature = (
        CLEANED_DATASET_FORMAT_VERSION,
        st.session_state.get("dataset_fingerprint"),
        target,
        best["pipeline"] if best else None,
        tuple(excluded),
    )
    st.session_state.pop("best_cleaned_dataset", None)
    if st.session_state.get("best_cleaned_csv_signature") != delivery_signature:
        for key in (
            "best_cleaned_csv",
            "best_cleaned_csv_metadata",
            "best_cleaned_csv_signature",
            "analysis_report_pdf",
        ):
            st.session_state.pop(key, None)

    st.markdown("### Analysis report")
    if st.button("Generate analysis report PDF", key="generate_analysis_report"):
        try:
            if best:
                memory_message, memory_risk = memory_preflight(
                    df, "preparing report delivery statistics",
                )
                if memory_risk:
                    st.warning(memory_message)
            st.session_state.analysis_report_pdf = _create_analysis_report(df)
        except Exception as exc:
            st.session_state.pop("analysis_report_pdf", None)
            st.error(f"The analysis report could not be generated: {exc}")

    report_pdf = st.session_state.get("analysis_report_pdf")
    if report_pdf is not None:
        st.download_button(
            "Download analysis report PDF",
            report_pdf,
            "cleaniq_analysis_report.pdf",
            "application/pdf",
            use_container_width=True,
        )

    st.markdown("### Best cleaned dataset")
    if best is None:
        st.info("Run pipeline optimisation before preparing the cleaned dataset.")
    else:
        if st.button("Prepare cleaned dataset CSV", key="prepare_cleaned_dataset_csv"):
            memory_message, memory_risk = memory_preflight(
                df, "preparing the cleaned dataset CSV",
            )
            if memory_risk:
                st.warning(memory_message)
            try:
                previous_metadata = st.session_state.get("best_cleaned_csv_metadata")
                csv_bytes, metadata = create_cleaned_dataset_csv(
                    df, target, excluded, best["pipeline"],
                )
                st.session_state.best_cleaned_csv = csv_bytes
                st.session_state.best_cleaned_csv_metadata = metadata
                st.session_state.best_cleaned_csv_signature = delivery_signature
                if previous_metadata != metadata:
                    st.session_state.pop("analysis_report_pdf", None)
            except Exception as exc:
                st.error(f"The cleaned dataset CSV could not be prepared: {exc}")

        csv_bytes = st.session_state.get("best_cleaned_csv")
        if csv_bytes is not None:
            st.caption(
                "The selected pipeline is refitted on full source data for delivery, "
                "not to estimate held-out performance."
            )
            st.download_button(
                "Download cleaned dataset CSV",
                csv_bytes,
                "cleaniq_best_cleaned_dataset.csv",
                "text/csv",
                use_container_width=True,
            )

    model_results = st.session_state.get("model_results")
    if model_results is not None:
        st.markdown("### Model evaluation")
        st.download_button(
            "Download model evaluation CSV",
            model_results.to_csv(index=False).encode("utf-8"),
            "model_evaluation.csv",
            "text/csv",
            use_container_width=True,
        )

    ranking = st.session_state.get("ranking")
    if ranking is not None:
        st.markdown("### Pipeline comparison")
        st.download_button(
            "Download pipeline comparison CSV",
            ranking.to_csv(index=False).encode("utf-8"),
            "pipeline_comparison.csv",
            "text/csv",
            use_container_width=True,
        )
