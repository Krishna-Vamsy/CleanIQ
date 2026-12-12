from io import BytesIO
from pathlib import Path
import pandas as pd

MAX_FILE_MB = 100


def load_uploaded_file(file) -> pd.DataFrame:
    if file is None:
        raise ValueError("No file was provided.")
    name = file.name.lower()
    if file.size > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File exceeds the {MAX_FILE_MB} MB limit.")
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(file)
    raise ValueError("Unsupported format. Please upload a CSV or Excel file.")


def validate_dataset(df: pd.DataFrame) -> None:
    if df is None:
        raise ValueError("Dataset is missing.")
    if df.empty:
        raise ValueError("Dataset is empty.")
    if df.shape[1] == 0:
        raise ValueError("Dataset has no columns.")


def suggest_problem_type(df: pd.DataFrame, target: str) -> str:
    s = df[target].dropna()
    if s.nunique(dropna=True) <= 20 or pd.api.types.is_object_dtype(s) or pd.api.types.is_bool_dtype(s):
        return "classification"
    return "regression"
