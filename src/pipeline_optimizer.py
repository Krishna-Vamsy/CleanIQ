from io import BytesIO
import time
from contextlib import nullcontext
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer, SimpleImputer
from threadpoolctl import threadpool_limits
from .pipeline_generator import build_preprocessor
from .model_training import get_model
from .resource_monitor import (
    cross_validation_n_jobs,
    lightweight_mode,
    sklearn_working_memory_context,
)
from .transformers import OutlierCapper


CLEANED_DATASET_FORMAT_VERSION = 2


PIPELINE_CONFIGURATIONS = {
    "Baseline": ("median", "onehot", "none", "none"),
    "Median + One-hot + Standard": ("median", "onehot", "standard", "none"),
    "Mean + One-hot + MinMax": ("mean", "onehot", "minmax", "none"),
    "Median + One-hot + Robust": ("median", "onehot", "robust", "none"),
    "Most-frequent + One-hot + Standard": ("mode", "onehot", "standard", "none"),
    "IQR-capped Median + One-hot + Standard": ("median", "onehot", "standard", "iqr"),
    "KNN + One-hot + Robust": ("knn", "onehot", "robust", "none"),
    "Median + One-hot + MinMax": ("median", "onehot", "minmax", "none"),
    "Mean + One-hot + Standard": ("mean", "onehot", "standard", "none"),
    "KNN + One-hot + Standard": ("knn", "onehot", "standard", "none"),
    "Mean + One-hot + Robust": ("mean", "onehot", "robust", "none"),
    "KNN + One-hot + MinMax": ("knn", "onehot", "minmax", "none"),
}


def candidate_definitions(mode: str = "Quick"):
    names = list(PIPELINE_CONFIGURATIONS)
    if mode == "Quick":
        names = names[:6]
    elif mode == "Balanced":
        names = names[:10]
    return [(name, *PIPELINE_CONFIGURATIONS[name]) for name in names]


def optimize(X: pd.DataFrame, y, problem_type: str, reference_model: str,
             metric: str, mode: str = "Quick", cv_folds: int = 3,
             random_state: int = 42, progress_callback=None,
             cleaned_versions: dict[str, pd.DataFrame] | None = None):
    numeric_columns = X.select_dtypes(include="number").columns
    has_infinite_values = any(
        np.isinf(X[column].to_numpy(dtype=float, na_value=np.nan, copy=False)).any()
        for column in numeric_columns
    )
    if has_infinite_values:
        X = X.replace([np.inf, -np.inf], np.nan)
    usable_cols = [col for col in X.columns if X[col].notna().sum() > 0]
    if not usable_cols:
        raise ValueError("No usable feature columns remain after removing all-missing and infinite-only columns.")
    if len(usable_cols) != len(X.columns):
        X = X[usable_cols]

    y = pd.Series(y)
    if not X.index.equals(y.index):
        raise ValueError("Feature and target rows must have identical indexes.")
    if pd.api.types.is_numeric_dtype(y) and not np.isfinite(y.dropna().to_numpy(dtype=float)).all():
        raise ValueError("The target contains infinite values. Replace or remove them before optimisation.")
    valid_target = y.notna().to_numpy()
    if not valid_target.all():
        valid_rows = np.flatnonzero(valid_target)
        X = X.iloc[valid_rows].copy()
        y = y.iloc[valid_rows]
    if len(y) < 20:
        raise ValueError("At least 20 rows with a usable target are required for optimisation.")

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    cat_low = [col for col in cat_cols if X[col].nunique(dropna=True) <= 50]
    cat_high = [col for col in cat_cols if X[col].nunique(dropna=True) > 50]
    candidates = candidate_definitions(mode)
    if problem_type == "classification":
        minority_count = int(y.value_counts().min())
        n_splits = min(cv_folds, minority_count, 5)
        if n_splits < 2:
            raise ValueError("Classification optimisation requires at least two samples in the smallest target class.")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring = {
            "accuracy": "accuracy",
            "macro_f1": "f1_macro",
            "f1": "f1_macro",
            "macro_precision": "precision_macro",
            "precision": "precision_macro",
            "macro_recall": "recall_macro",
            "recall": "recall_macro",
        }.get(metric, "f1_macro")
    else:
        n_splits = min(cv_folds, len(y))
        if n_splits < 2:
            raise ValueError("Regression optimisation requires at least two usable rows.")
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring = {"mae":"neg_mean_absolute_error", "mse":"neg_mean_squared_error", "rmse":"neg_root_mean_squared_error", "r2":"r2"}.get(metric, "neg_root_mean_squared_error")
    results = []
    for index, (name, imputer, encoding, scaler, outlier) in enumerate(candidates, start=1):
        candidate_started = time.perf_counter()
        if imputer == "knn" and (len(X) > 8000 or len(num_cols) > 100):
            results.append({
                "pipeline": name, "mean_score": np.nan, "std_score": np.nan,
                "elapsed_seconds": time.perf_counter() - candidate_started,
                "status": "skipped",
                "reason": (
                    "KNN imputation is skipped above 8,000 training rows or 100 numeric features "
                    "to bound neighbor-search cost; no rows were removed."
                ),
            })
            if progress_callback:
                progress_callback(index, len(candidates), results[-1])
            continue
        try:
            preprocessor = build_preprocessor(num_cols, cat_low, imputer, scaler, encoding, cat_high, outlier)
            model = get_model(reference_model, problem_type, random_state)
            pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
            fold_jobs = cross_validation_n_jobs(n_splits)
            thread_limit = threadpool_limits(limits=1) if lightweight_mode() else nullcontext()
            with thread_limit, sklearn_working_memory_context():
                scores = cross_validate(
                    pipe,
                    X,
                    y,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=fold_jobs,
                    pre_dispatch=fold_jobs,
                )
            raw = scores["test_score"]
            if not np.isfinite(raw).all():
                raise ValueError("At least one cross-validation fold returned a non-finite score.")
            mean = float(-raw.mean()) if problem_type == "regression" and metric in {"mae", "mse", "rmse"} else float(raw.mean())
            std = float(raw.std())
            results.append({"pipeline": name, "mean_score": mean, "std_score": std,
                            "elapsed_seconds": time.perf_counter() - candidate_started, "status": "completed"})
            if cleaned_versions is not None:
                try:
                    cleaned_versions[name] = _transform_preview(preprocessor, X, y)
                except Exception as exc:
                    results[-1]["preview_reason"] = str(exc)[:300]
        except Exception as exc:
            results.append({"pipeline": name, "mean_score": np.nan, "std_score": np.nan,
                            "elapsed_seconds": time.perf_counter() - candidate_started,
                            "status": "failed", "reason": str(exc)[:300]})

        if progress_callback:
            progress_callback(index, len(candidates), results[-1])
    descending = metric not in {"mae", "mse", "rmse"}
    ranking = pd.DataFrame(results).sort_values("mean_score", ascending=not descending, na_position="last") if results else pd.DataFrame(results)
    completed = ranking[ranking["status"].eq("completed")].dropna(subset=["mean_score"])
    best = completed.iloc[0].to_dict() if not completed.empty else None
    return ranking, best


def _transform_preview(preprocessor, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    with sklearn_working_memory_context():
        fitted = preprocessor.fit(X)
        transformed = fitted.transform(X)
    feature_names = fitted.get_feature_names_out()
    columns = [str(name) for name in feature_names]
    if hasattr(transformed, "tocsr"):
        cleaned = pd.DataFrame.sparse.from_spmatrix(transformed.tocsr(), index=X.index, columns=columns)
    else:
        cleaned = pd.DataFrame(np.asarray(transformed), index=X.index, columns=columns)
    cleaned = cleaned.loc[:, ~cleaned.columns.duplicated()].copy()
    target_name = y.name if y.name is not None else "target"
    cleaned[target_name] = y.to_numpy()
    return cleaned


def create_cleaned_dataset(df: pd.DataFrame, target: str, excluded: list[str],
                           pipeline_name: str) -> pd.DataFrame:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' does not exist in the dataset.")
    if pipeline_name not in PIPELINE_CONFIGURATIONS:
        raise ValueError(f"Unknown preprocessing pipeline: {pipeline_name}")
    imputer, encoding, scaler, outlier = PIPELINE_CONFIGURATIONS[pipeline_name]
    excluded = [col for col in excluded if col in df.columns]
    usable = df.drop(columns=[target] + excluded).copy()
    usable.replace([np.inf, -np.inf], np.nan, inplace=True)
    usable = usable[[col for col in usable.columns if usable[col].notna().sum() > 0]]
    if imputer == "knn" and (len(usable) > 10000 or len(usable.select_dtypes(include="number").columns) > 100):
        raise ValueError("KNN imputation is limited to 10,000 rows and 100 numeric columns.")
    valid_target = df[target].notna().to_numpy()
    row_positions = np.flatnonzero(valid_target)
    y = df[target].iloc[row_positions].reset_index(drop=True)
    usable = usable.iloc[row_positions].reset_index(drop=True)
    if usable.empty:
        raise ValueError("No rows with a usable target remain after filtering missing target values.")

    num_cols = usable.select_dtypes(include="number").columns.tolist()
    cat_cols = [col for col in usable.columns if col not in num_cols]
    cat_low = [col for col in cat_cols if usable[col].nunique(dropna=True) <= 50]
    cat_high = [col for col in cat_cols if usable[col].nunique(dropna=True) > 50]

    preprocessor = build_preprocessor(num_cols, cat_low, imputer, scaler, encoding, cat_high, outlier)
    cleaned = _transform_preview(preprocessor, usable, y)
    cleaned = cleaned.drop_duplicates().copy()
    cleaned.attrs["cleaning_mode"] = "Full-data preprocessor refit for delivery"
    cleaned.attrs["pipeline"] = pipeline_name
    cleaned.attrs["target"] = target
    cleaned.attrs["excluded_columns"] = tuple(excluded)
    cleaned.attrs["source_columns"] = tuple(df.columns)
    cleaned.attrs["not_for_leakage_free_experiment"] = True
    return cleaned


def _cleaned_dataset_metadata(cleaned: pd.DataFrame) -> dict[str, int]:
    return {
        "rows": len(cleaned),
        "columns": len(cleaned.columns),
        "duplicate_rows": int(cleaned.duplicated().sum()),
    }


def create_cleaned_dataset_metadata(
    df: pd.DataFrame,
    target: str,
    excluded: list[str],
    pipeline_name: str,
) -> dict[str, int]:
    return _cleaned_dataset_metadata(
        create_cleaned_dataset(df, target, excluded, pipeline_name)
    )


def create_cleaned_dataset_csv(
    df: pd.DataFrame,
    target: str,
    excluded: list[str],
    pipeline_name: str,
) -> tuple[bytes, dict[str, int]]:
    cleaned = create_cleaned_dataset(df, target, excluded, pipeline_name)
    metadata = _cleaned_dataset_metadata(cleaned)
    output = BytesIO()
    cleaned.to_csv(output, index=False, chunksize=1000)
    return output.getvalue(), metadata


def create_quality_dataset(df: pd.DataFrame, target: str, excluded: list[str],
                           pipeline_name: str) -> pd.DataFrame:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' does not exist in the dataset.")
    if pipeline_name not in PIPELINE_CONFIGURATIONS:
        raise ValueError(f"Unknown preprocessing pipeline: {pipeline_name}")
    imputer, _, _, outlier = PIPELINE_CONFIGURATIONS[pipeline_name]
    valid_target = df[target].notna().to_numpy()
    cleaned = df.iloc[np.flatnonzero(valid_target)].copy().reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("No rows with a usable target remain after filtering missing target values.")
    if pd.api.types.is_numeric_dtype(cleaned[target]) and not np.isfinite(
        cleaned[target].to_numpy(dtype=float)
    ).all():
        raise ValueError("The target contains infinite values; the cleaned quality score is unavailable.")

    excluded = [column for column in excluded if column in cleaned.columns and column != target]
    feature_columns = [column for column in cleaned.columns
                       if column != target and column not in excluded]
    cleaned[feature_columns] = cleaned[feature_columns].replace([np.inf, -np.inf], np.nan)
    numeric = cleaned[feature_columns].select_dtypes(include="number").columns.tolist()
    nonempty_numeric = [column for column in numeric if cleaned[column].notna().any()]
    if nonempty_numeric:
        if imputer == "knn":
            if len(cleaned) > 10000 or len(nonempty_numeric) > 100:
                raise ValueError("KNN imputation is limited to 10,000 rows and 100 numeric columns.")
            numeric_imputer = KNNImputer(
                n_neighbors=min(5, len(cleaned)), keep_empty_features=True,
            )
        else:
            strategy = "most_frequent" if imputer == "mode" else imputer
            numeric_imputer = SimpleImputer(strategy=strategy, keep_empty_features=True)
        with sklearn_working_memory_context():
            cleaned[nonempty_numeric] = numeric_imputer.fit_transform(
                cleaned[nonempty_numeric]
            )

    categorical = [column for column in feature_columns if column not in numeric]
    if categorical:
        categorical_imputer = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
        cleaned[categorical] = categorical_imputer.fit_transform(cleaned[categorical])
    if outlier == "iqr" and nonempty_numeric:
        cleaned[nonempty_numeric] = OutlierCapper().fit_transform(cleaned[nonempty_numeric])

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned.attrs["pipeline"] = pipeline_name
    cleaned.attrs["target"] = target
    cleaned.attrs["excluded_columns"] = tuple(excluded)
    cleaned.attrs["not_for_model_evaluation"] = True
    return cleaned
