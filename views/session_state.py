from collections.abc import MutableMapping

import pandas as pd

from src.data_cleaner import remove_duplicates


EXPERIMENT_STATE_KEYS = (
    "X_train", "X_test", "y_train", "y_test", "ranking", "best_pipeline",
    "cleaned_versions", "model_results", "final_pipeline", "final_pipelines",
    "cleaned_versions_note",
    "optimization_metric", "optimization_settings", "experiment_config",
    "best_cleaned_dataset", "cleaned_quality", "cleaned_quality_dataset", "comparison_selection",
    "optimisation_metric", "models_select", "diagnostic_pipeline",
    "evaluated_models", "optimization_removed_duplicates",
)


def clear_experiment_state(state: MutableMapping) -> None:
    for key in EXPERIMENT_STATE_KEYS:
        state.pop(key, None)


def initialize_dataset(state: MutableMapping, df: pd.DataFrame, name: str, source: str,
                       fingerprint: str | None = None) -> int:
    clean_df, removed = remove_duplicates(df)
    state["df"] = df
    state["clean_df"] = clean_df
    state["dataset_name"] = name
    state["dataset_source"] = source
    state["dataset_fingerprint"] = fingerprint
    state["target"] = None
    state["problem_type"] = None
    state["excluded_columns"] = []
    state["selection_config"] = None
    state["clean_history"] = (
        [{"action": "Removed exact duplicates", "affected": removed}] if removed else []
    )
    for key in ("target_select", "problem_type_select", "excluded_columns_select"):
        state.pop(key, None)
    state.pop("manual_preview", None)
    clear_experiment_state(state)
    return removed
