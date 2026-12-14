from math import isfinite

import pandas as pd


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if isfinite(number) else None


def _completed_rows(results: pd.DataFrame | None) -> pd.DataFrame:
    if results is None or results.empty or "status" not in results:
        return pd.DataFrame()
    return results.loc[results["status"].astype(str).str.lower().eq("completed")]


def _format_score(value: float) -> str:
    return f"{value:.4f}"


def _score_change(difference: float, lower_is_better: bool) -> str:
    if abs(difference) < 1e-12:
        return "matched"
    direction = "higher" if difference > 0 else "lower"
    preferred = (difference < 0) == lower_is_better
    qualification = "in the preferred direction" if preferred else "in the less favorable direction"
    return f"was {direction} by {_format_score(abs(difference))} ({qualification})"


def generate_recommendations(
    df: pd.DataFrame,
    quality: dict,
    best_result: dict | None,
    baseline_score: float | None = None,
    *,
    ranking: pd.DataFrame | None = None,
    model_results: pd.DataFrame | None = None,
    primary_metric: str | None = None,
    before_after: dict | None = None,
    removed_duplicates: int = 0,
) -> list[str]:
    recommendations = []
    profile_findings = []

    missing_pct = _number(quality.get("missing_pct")) or 0.0
    duplicate_count = int(quality.get("duplicate_count", 0) or 0)
    outlier_count = int(quality.get("outlier_count", 0) or 0)
    constant_columns = quality.get("constant_columns", [])
    infinite_count = int(quality.get("infinite_count", 0) or 0)

    if missing_pct > 0:
        profile_findings.append(f"{missing_pct:.2f}% missing values")
    if duplicate_count:
        profile_findings.append(f"{duplicate_count:,} exact duplicate rows")
    if outlier_count:
        profile_findings.append(f"{outlier_count:,} IQR-flagged rows")
    if constant_columns:
        profile_findings.append(f"{len(constant_columns)} constant columns")
    if infinite_count:
        profile_findings.append(f"{infinite_count:,} infinite values")

    if profile_findings:
        recommendations.append(
            f"Source profile ({len(df):,} rows): " + "; ".join(profile_findings) + "."
        )
    else:
        recommendations.append(
            f"Source profile ({len(df):,} rows): no missing values, exact duplicates, "
            "IQR-flagged rows, constant columns or infinite values were detected."
        )

    if removed_duplicates:
        recommendations.append(
            f"Optimization removed {removed_duplicates:,} exact duplicate rows before the train/test split. "
            "Confirm identical records are redundant in this dataset rather than valid repeated observations."
        )
    elif duplicate_count:
        recommendations.append(
            f"The source contains {duplicate_count:,} exact duplicate rows. Confirm whether identical observations "
            "are redundant; the cleaned working copy excludes exact duplicates."
        )

    if before_after:
        operation = before_after.get(
            "operation",
            "selected preprocessing" if best_result else "manual cleaning and duplicate removal",
        )
        before_missing = _number(before_after.get("before_missing"))
        after_missing = _number(before_after.get("after_missing"))
        if before_missing is not None and after_missing is not None and before_missing > 0:
            if after_missing < before_missing:
                recommendations.append(
                    f"The missing-cell count decreased from {int(before_missing):,} "
                    f"to {int(after_missing):,} during {operation}; this addresses data completeness but does not by itself "
                    "demonstrate improved predictive performance."
                )
            elif after_missing >= before_missing:
                recommendations.append(
                    f"Missing cells changed from {int(before_missing):,} to {int(after_missing):,} "
                    f"during {operation}; inspect remaining missingness before delivery."
                )

    metric = primary_metric
    if not metric and model_results is not None and "primary_metric" in model_results:
        metrics = model_results["primary_metric"].dropna()
        if not metrics.empty:
            metric = str(metrics.iloc[0])
    metric = metric or "selected metric"
    lower_is_better = metric.lower() in {"mae", "mse", "rmse"}
    completed_ranking = _completed_rows(ranking)

    if best_result:
        best_name = str(best_result.get("pipeline", "Selected pipeline"))
        best_score = _number(best_result.get("mean_score"))
        best_std = _number(best_result.get("std_score"))
        if best_score is not None:
            score_text = f"{_format_score(best_score)}"
            if best_std is not None:
                score_text += f" +/- {_format_score(best_std)}"
            recommendations.append(
                f"Training-fold cross-validation ranked '{best_name}' first "
                f"({metric}: {score_text}; {len(completed_ranking)} completed candidates)."
            )
        else:
            recommendations.append(
                f"Training-fold cross-validation selected '{best_name}', but its mean score is unavailable."
            )

        baseline = _number(baseline_score)
        if ranking is not None and not ranking.empty and {"pipeline", "mean_score"}.issubset(ranking.columns):
            baseline_rows = ranking.loc[ranking["pipeline"].astype(str).eq("Baseline")]
            if "status" in baseline_rows:
                baseline_rows = baseline_rows.loc[
                    baseline_rows["status"].astype(str).str.lower().eq("completed")
                ]
            if not baseline_rows.empty:
                baseline = _number(baseline_rows.iloc[0]["mean_score"])
        if best_score is not None and baseline is not None and best_name == "Baseline":
            recommendations.append(
                f"Baseline ranked first; no completed non-baseline candidate scored better on {metric}."
            )
        elif best_score is not None and baseline is not None:
            difference = best_score - baseline
            comparison = _score_change(difference, lower_is_better)
            recommendations.append(
                f"Against the baseline on the same cross-validation metric, '{best_name}' "
                f"{comparison} ({metric}). This is a raw score difference, not a significance test."
            )

        if not completed_ranking.empty and "pipeline" in completed_ranking:
            names = completed_ranking["pipeline"].astype(str).str.lower()
            tested_treatments = []
            if names.str.contains("robust", regex=False).any():
                tested_treatments.append("robust scaling")
            if names.str.contains("iqr", regex=False).any():
                tested_treatments.append("IQR capping")
            if names.str.contains("knn", regex=False).any():
                tested_treatments.append("KNN imputation")
            if tested_treatments:
                recommendations.append(
                    "The completed candidate set already included "
                    + ", ".join(tested_treatments)
                    + ". These are bundled pipelines, so their individual effects cannot be isolated from this ranking."
                )

        if ranking is not None and not ranking.empty and "status" in ranking:
            incomplete_count = len(ranking) - len(completed_ranking)
            if incomplete_count:
                recommendations.append(
                    f"{incomplete_count} of {len(ranking)} pipeline candidates were skipped or failed; "
                    "review their recorded status and reason before drawing conclusions from the ranking."
                )
    else:
        recommendations.append(
            "No selected cross-validation pipeline is recorded. Run pipeline optimisation before comparing preprocessing strategies."
        )

    completed_models = _completed_rows(model_results)
    if model_results is None or model_results.empty:
        recommendations.append(
            "Held-out model evaluation has not been recorded. Run the model comparison on the reserved test set "
            "before reporting final predictive performance."
        )
    elif completed_models.empty:
        recommendations.append(
            "No held-out model comparison completed. Review the evaluation status and failure reasons before retrying."
        )
    elif {"model", "preprocessing", "primary_score"}.issubset(completed_models.columns):
        score_rows = completed_models.copy()
        score_rows["_score"] = score_rows["primary_score"].map(_number)
        score_rows = score_rows.dropna(subset=["_score"])
        if not score_rows.empty:
            best_index = score_rows["_score"].idxmin() if lower_is_better else score_rows["_score"].idxmax()
            heldout_best = score_rows.loc[best_index]
            heldout_score = float(heldout_best["_score"])
            heldout_model = str(heldout_best["model"])
            heldout_preprocessing = str(heldout_best["preprocessing"])
            recommendations.append(
                f"On the reserved held-out split, the best observed result was "
                f"{heldout_model} with '{heldout_preprocessing}' "
                f"({metric}: {_format_score(heldout_score)}; {len(score_rows)} completed comparisons)."
            )

            if best_result and heldout_model and heldout_preprocessing != "Baseline":
                paired = completed_models.loc[
                    completed_models["model"].astype(str).eq(heldout_model)
                    & completed_models["preprocessing"].astype(str).eq("Baseline")
                ]
                selected = completed_models.loc[
                    completed_models["model"].astype(str).eq(heldout_model)
                    & completed_models["preprocessing"].astype(str).eq(
                        str(best_result.get("pipeline", ""))
                    )
                ]
                if not paired.empty and not selected.empty:
                    baseline_heldout = _number(paired.iloc[0]["primary_score"])
                    selected_heldout = _number(selected.iloc[0]["primary_score"])
                    if baseline_heldout is not None and selected_heldout is not None:
                        difference = selected_heldout - baseline_heldout
                        comparison = _score_change(difference, lower_is_better)
                        recommendations.append(
                            f"For {heldout_model} on this same test split, the selected preprocessing "
                            f"{comparison} than Baseline ({metric}). Treat this as a single-split comparison."
                        )
        else:
            recommendations.append(
                "Held-out comparisons are marked completed, but none has a finite primary score to summarize."
            )

        if "status" in model_results:
            incomplete_models = len(model_results) - len(completed_models)
            if incomplete_models:
                recommendations.append(
                    f"{len(completed_models)} of {len(model_results)} held-out model comparisons completed; "
                    "inspect failures and retry only candidates whose issues can be resolved."
                )
    else:
        recommendations.append(
            "Held-out results are present, but do not include model, preprocessing and primary-score fields; "
            "a result-specific comparison could not be generated."
        )

    if before_after:
        before_score = _number(before_after.get("before_quality_score"))
        after_score = _number(before_after.get("after_quality_score"))
        if before_score is not None and after_score is not None:
            if before_after.get("quality_scores_comparable") is True:
                recommendations.append(
                    f"The descriptive quality score changed from {before_score:.1f} to {after_score:.1f} "
                    f"during {operation} on the same schema; this is not a measure of model performance."
                )
            elif before_after.get("quality_scores_comparable") is False:
                recommendations.append(
                    "The source and post-cleaning schemas differ, so their descriptive quality scores should not be interpreted as a before/after improvement."
                )

    recommendations.append(
        "Cross-validation uses training data; held-out metrics, when available, describe one reserved split. "
        "Neither establishes causality or performance on new populations."
    )
    return recommendations
