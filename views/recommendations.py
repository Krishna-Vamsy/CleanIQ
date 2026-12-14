import streamlit as st
from src.quality_assessment import assess_quality
from src.recommendation_engine import generate_recommendations
from src.pipeline_optimizer import CLEANED_DATASET_FORMAT_VERSION, create_quality_dataset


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
    target = st.session_state.get("target")
    excluded = st.session_state.get("excluded_columns", [])
    st.session_state.pop("best_cleaned_dataset", None)
    delivery_signature = (
        CLEANED_DATASET_FORMAT_VERSION,
        st.session_state.get("dataset_fingerprint"),
        target,
        best["pipeline"] if best else None,
        tuple(excluded),
    )
    if st.session_state.get("best_cleaned_csv_signature") != delivery_signature:
        for key in (
            "best_cleaned_csv",
            "best_cleaned_csv_metadata",
            "best_cleaned_csv_signature",
        ):
            st.session_state.pop(key, None)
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
        model_results is not None
        and completed_models == len(model_results)
        and completed_models > 0
    )

    st.divider()
    st.markdown("### Next actions")
    if best is None:
        st.markdown("- Run the Quick optimisation mode first.\n- Use 3-fold cross-validation as a reproducible initial benchmark.\n- Review the pipeline ranking before choosing a final model.")
    elif not model_evaluation_complete:
        st.markdown("- Open **Model Performance Comparison**.\n- Evaluate the selected models on the reserved held-out test set.\n- Use test metrics only for final reporting, not pipeline selection.")
    else:
        st.markdown("- Review the held-out model metrics and confusion matrix or residual chart.\n- Document all exportable findings in the project report.\n- State that an improvement is experimental and not proof of causation.")

    st.caption("Recommendations reflect measured data quality and completed experiment results. They do not establish causality.")
