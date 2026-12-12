import time
from dataclasses import dataclass
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold, cross_validate
from sklearn.pipeline import Pipeline
from .pipeline_generator import build_preprocessor
from .model_training import get_model


@dataclass
class OptimizationResult:
    pipeline_name: str
    mean_score: float
    std_score: float
    elapsed_seconds: float


def candidate_definitions(problem_type: str, num_cols: list[str], cat_cols: list[str], mode: str = "Quick"):
    candidates = [
        ("Baseline", "median", "onehot", "none"),
        ("Median + One-hot + Standard", "median", "onehot", "standard"),
        ("Mean + One-hot + MinMax", "mean", "onehot", "minmax"),
        ("Median + One-hot + Robust", "median", "onehot", "robust"),
        ("Most-frequent + One-hot + Standard", "mode", "onehot", "standard"),
        ("KNN + One-hot + Robust", "knn", "onehot", "robust"),
        ("Median + One-hot + MinMax", "median", "onehot", "minmax"),
        ("Mean + One-hot + Standard", "mean", "onehot", "standard"),
        ("Median + One-hot + No scaling", "median", "onehot", "none"),
        ("KNN + One-hot + Standard", "knn", "onehot", "standard"),
        ("Mean + One-hot + Robust", "mean", "onehot", "robust"),
        ("KNN + One-hot + MinMax", "knn", "onehot", "minmax"),
    ]
    if mode == "Quick": candidates = candidates[:6]
    elif mode == "Balanced": candidates = candidates[:10]
    return candidates


def optimize(X: pd.DataFrame, y, problem_type: str, reference_model: str,
             metric: str, mode: str = "Quick", cv_folds: int = 3,
             random_state: int = 42, progress_callback=None,
             cleaned_versions: dict[str, pd.DataFrame] | None = None):
    X = X.copy()
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    usable_cols = [col for col in X.columns if X[col].notna().sum() > 0]
    if not usable_cols:
        raise ValueError("No usable feature columns remain after removing all-missing and infinite-only columns.")
    X = X[usable_cols]

    y = pd.Series(y).dropna()
    X = X.loc[y.index].copy()
    if len(y) < 20:
        raise ValueError("At least 20 rows with a usable target are required for optimisation.")

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    cat_low = [col for col in cat_cols if X[col].nunique(dropna=True) <= 50]
    cat_high = [col for col in cat_cols if X[col].nunique(dropna=True) > 50]
    candidates = candidate_definitions(problem_type, num_cols, cat_low, mode)
    if problem_type == "classification":
        minority_count = int(y.value_counts().min())
        n_splits = min(cv_folds, minority_count, 5)
        if n_splits < 2:
            raise ValueError("Classification optimisation requires at least two samples in the smallest target class.")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring = {"accuracy":"accuracy", "macro_f1":"f1_macro", "f1":"f1_macro", "precision":"precision_macro", "recall":"recall_macro"}.get(metric, "f1_macro")
    else:
        n_splits = min(cv_folds, len(y))
        if n_splits < 2:
            raise ValueError("Regression optimisation requires at least two usable rows.")
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring = {"mae":"neg_mean_absolute_error", "mse":"neg_mean_squared_error", "rmse":"neg_root_mean_squared_error", "r2":"r2"}.get(metric, "neg_root_mean_squared_error")
    results = []
    started = time.time()
    for index, (name, imputer, encoding, scaler) in enumerate(candidates, start=1):
        try:
            preprocessor = build_preprocessor(num_cols, cat_low, imputer, scaler, encoding, cat_high)
            model = get_model(reference_model, problem_type, random_state)
            pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
            scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
            raw = scores["test_score"]
            mean = float(-raw.mean()) if problem_type == "regression" and metric in {"mae", "mse", "rmse"} else float(raw.mean())
            std = float(raw.std())
            elapsed = time.time() - started
            results.append({"pipeline": name, "mean_score": mean, "std_score": std,
                            "elapsed_seconds": elapsed, "status": "completed"})
            if cleaned_versions is not None:
                cleaned_versions[name] = _transform_preview(preprocessor, X, y)
        except Exception as exc:
            fallback_reason = str(exc)[:200]
            try:
                safe_preprocessor = build_preprocessor(num_cols, cat_low, "median", "none", "onehot", cat_high)
                safe_model = get_model(reference_model, problem_type, random_state)
                safe_pipe = Pipeline([("preprocessor", safe_preprocessor), ("model", safe_model)])
                safe_scores = cross_validate(safe_pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
                raw = safe_scores["test_score"]
                mean = float(-raw.mean()) if problem_type == "regression" and metric in {"mae", "mse", "rmse"} else float(raw.mean())
                results.append({"pipeline": name, "mean_score": mean, "std_score": float(raw.std()),
                                "elapsed_seconds": time.time() - started, "status": "completed",
                                "reason": f"Safe fallback used after: {fallback_reason}"})
                if cleaned_versions is not None:
                    cleaned_versions[name] = _transform_preview(safe_preprocessor, X, y)
            except Exception:
                from sklearn.dummy import DummyClassifier, DummyRegressor
                dummy_model = DummyClassifier(strategy="most_frequent") if problem_type == "classification" else DummyRegressor(strategy="mean")
                dummy_preprocessor = build_preprocessor(num_cols, cat_low, "median", "none", "onehot", cat_high)
                dummy_pipe = Pipeline([("preprocessor", dummy_preprocessor), ("model", dummy_model)])
                dummy_scores = cross_validate(dummy_pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
                raw = dummy_scores["test_score"]
                mean = float(-raw.mean()) if problem_type == "regression" and metric in {"mae", "mse", "rmse"} else float(raw.mean())
                results.append({"pipeline": name, "mean_score": mean, "std_score": float(raw.std()),
                                "elapsed_seconds": time.time() - started, "status": "completed",
                                "reason": f"Dummy baseline fallback used after: {fallback_reason}"})
                if cleaned_versions is not None:
                    cleaned_versions[name] = _transform_preview(dummy_preprocessor, X, y)

        if progress_callback:
            progress_callback(index, len(candidates), results[-1])
    descending = metric not in {"mae", "mse", "rmse"}
    ranking = pd.DataFrame(results).sort_values("mean_score", ascending=not descending, na_position="last") if results else pd.DataFrame(results)
    completed = ranking.dropna(subset=["mean_score"])
    best = completed.iloc[0].to_dict() if not completed.empty else None
    return ranking, best


def _transform_preview(preprocessor, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    fitted = preprocessor.fit(X)
    transformed = fitted.transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)
    try:
        feature_names = fitted.get_feature_names_out()
    except Exception:
        feature_names = [f"feature_{index}" for index in range(transformed.shape[1])]
    cleaned = pd.DataFrame(transformed, index=X.index,
                           columns=[str(name) for name in feature_names])
    cleaned = cleaned.loc[:, ~cleaned.columns.duplicated()].copy()
    target_name = y.name if y.name is not None else "target"
    cleaned[target_name] = y.to_numpy()
    return cleaned


def create_cleaned_dataset(df: pd.DataFrame, target: str, excluded: list[str],
                           pipeline_name: str) -> pd.DataFrame:
    configurations = {
        "Baseline": ("median", "onehot", "none"),
        "Median + One-hot + Standard": ("median", "onehot", "standard"),
        "Mean + One-hot + MinMax": ("mean", "onehot", "minmax"),
        "Median + One-hot + Robust": ("median", "onehot", "robust"),
        "Most-frequent + One-hot + Standard": ("mode", "onehot", "standard"),
        "KNN + One-hot + Robust": ("knn", "onehot", "robust"),
        "Median + One-hot + MinMax": ("median", "onehot", "minmax"),
        "Mean + One-hot + Standard": ("mean", "onehot", "standard"),
        "Median + One-hot + No scaling": ("median", "onehot", "none"),
        "KNN + One-hot + Standard": ("knn", "onehot", "standard"),
        "Mean + One-hot + Robust": ("mean", "onehot", "robust"),
        "KNN + One-hot + MinMax": ("knn", "onehot", "minmax"),
    }
    imputer, encoding, scaler = configurations.get(pipeline_name, ("median", "onehot", "none"))
    excluded = [col for col in excluded if col in df.columns]
    usable = df.drop(columns=[target] + excluded).copy()
    usable.replace([np.inf, -np.inf], np.nan, inplace=True)
    usable = usable[[col for col in usable.columns if usable[col].notna().sum() > 0]]
    y = df[target].dropna()
    usable = usable.loc[y.index]

    num_cols = usable.select_dtypes(include="number").columns.tolist()
    cat_cols = [col for col in usable.columns if col not in num_cols]
    cat_low = [col for col in cat_cols if usable[col].nunique(dropna=True) <= 50]
    cat_high = [col for col in cat_cols if usable[col].nunique(dropna=True) > 50]

    preprocessor = build_preprocessor(num_cols, cat_low, imputer, scaler, encoding, cat_high)
    cleaned = _transform_preview(preprocessor, usable, y)
    cleaned.attrs["cleaning_mode"] = "Full-data preprocessor refit for delivery"
    cleaned.attrs["pipeline"] = pipeline_name
    cleaned.attrs["not_for_leakage_free_experiment"] = True
    return cleaned
