import pandas as pd


def generate_recommendations(df: pd.DataFrame, quality: dict, best_result: dict,
                            baseline_score: float | None = None) -> list[str]:
    recs = []
    if quality["missing_pct"] > 0:
        recs.append(f"The dataset contains {quality['missing_pct']:.2f}% missing values; tested imputers address these within training folds.")
    if quality["duplicate_count"]:
        recs.append(f"{quality['duplicate_count']} duplicate rows were detected and should be reviewed before experimentation.")
    if quality["outlier_count"]:
        recs.append(f"Approximately {quality['outlier_count']} rows contain IQR-detected extreme values; robust scaling or capping is worth evaluating.")
    if best_result:
        recs.append(f"'{best_result['pipeline']}' ranked first in training-set cross-validation with a mean score of {best_result['mean_score']:.4f} +/- {best_result['std_score']:.4f}.")
        if baseline_score is not None:
            change = best_result['mean_score'] - baseline_score
            recs.append(f"The selected pipeline differs from the baseline by {change:+.4f} in the selected score direction.")
    if not recs:
        recs.append("No critical quality issues were detected. The baseline preprocessing remains a defensible starting point.")
    recs.append("Cross-validation ranking does not establish causality and the final result must be checked on the held-out test set.")
    return recs
