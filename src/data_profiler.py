import pandas as pd


def profile_dataset(df: pd.DataFrame) -> dict:
    numerical = df.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in df.columns if c not in numerical]
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "numerical_features": numerical,
        "categorical_features": categorical,
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 3),
    }


def identify_identifiers(df: pd.DataFrame) -> list[str]:
    out = []
    for col in df.columns:
        s = df[col]
        name_hint = any(token in str(col).lower() for token in ("id", "identifier", "uuid", "index"))
        unique_ratio = s.nunique(dropna=True) / max(len(s), 1)
        if name_hint or (unique_ratio > 0.98 and len(s) > 10):
            out.append(col)
    return out


def detect_direct_target_leakage(df: pd.DataFrame, target: str,
                                excluded_columns: list[str] | None = None) -> list[str]:
    if target not in df.columns:
        return []
    excluded = set(excluded_columns or [])
    target_values = df[target].reset_index(drop=True)
    suspicious = []
    for column in df.columns:
        if column == target or column in excluded:
            continue
        values = df[column].reset_index(drop=True)
        if values.equals(target_values):
            suspicious.append(column)
    return suspicious
