from collections.abc import MutableMapping
import gc

import pandas as pd


EXPERIMENT_STATE_KEYS = (
    "X_train", "X_test", "y_train", "y_test", "ranking", "best_pipeline",
    "cleaned_versions", "model_results", "final_pipeline", "final_pipelines",
    "cleaned_versions_note",
    "optimization_metric", "optimization_settings", "experiment_config",
    "best_cleaned_dataset", "best_cleaned_csv", "best_cleaned_csv_metadata",
    "best_cleaned_csv_signature", "cleaned_quality", "cleaned_quality_dataset",
    "comparison_selection", "analysis_report_pdf",
    "optimisation_metric", "models_select", "diagnostic_pipeline",
    "evaluated_models", "optimization_removed_duplicates", "fitted_diagnostic_choice",
    "diagnostic_prediction", "diagnostic_prediction_key",
)


def clear_experiment_state(state: MutableMapping) -> None:
    for key in EXPERIMENT_STATE_KEYS:
        state.pop(key, None)
    gc.collect()


def initialize_dataset(state: MutableMapping, df: pd.DataFrame, name: str, source: str,
                       fingerprint: str | None = None) -> int:
    removed = int(df.duplicated().sum())
    state["df"] = df
    state.pop("clean_df", None)
    state["dataset_name"] = name
    state["dataset_source"] = source
    state["dataset_fingerprint"] = fingerprint
    state["target"] = None
    state["problem_type"] = None
    state["excluded_columns"] = []
    state["selection_config"] = None
    state.pop("identifier_columns", None)
    state["clean_history"] = (
        [{"action": "Removed exact duplicates", "affected": removed}] if removed else []
    )
    for key in ("target_select", "problem_type_select", "excluded_columns_select"):
        state.pop(key, None)
    state.pop("manual_preview", None)
    clear_experiment_state(state)
    return removed
