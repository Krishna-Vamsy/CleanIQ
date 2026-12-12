import pandas as pd


def trim_whitespace(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
    return out


def remove_duplicates(df: pd.DataFrame, columns=None) -> tuple[pd.DataFrame, int]:
    subset = columns if columns else None
    affected = int(df.duplicated(subset=subset).sum())
    return df.drop_duplicates(subset=subset).copy(), affected


def remove_constant_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    return df.drop(columns=cols).copy(), cols


def standardize_categorical_text(df: pd.DataFrame, case: str = "lower") -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        if case == "lower":
            out[col] = out[col].apply(lambda x: x.strip().lower() if isinstance(x, str) else x)
        elif case == "title":
            out[col] = out[col].apply(lambda x: x.strip().title() if isinstance(x, str) else x)
    return out
