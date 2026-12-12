import numpy as np
import pandas as pd
from scipy import stats


def detect_outliers_iqr(df: pd.DataFrame) -> dict:
    counts = {}
    total = set()
    for col in df.select_dtypes(include="number").columns:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        mask = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
        counts[col] = int(mask.sum())
        total.update(df.index[mask].tolist())
    return {"counts": counts, "row_count": len(total)}


def assess_quality(df: pd.DataFrame) -> dict:
    missing_pct = float(df.isna().mean().mean() * 100)
    duplicate_count = int(df.duplicated().sum())
    outliers = detect_outliers_iqr(df)
    constant = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    infinite_count = int((df.select_dtypes(include="number").isin([np.inf, -np.inf])).sum().sum())
    duplicate_penalty = min(25, duplicate_count / max(len(df), 1) * 100)
    outlier_penalty = min(20, outliers["row_count"] / max(len(df), 1) * 100)
    constant_penalty = min(15, len(constant) / max(len(df.columns), 1) * 100)
    infinite_penalty = min(10, infinite_count / max(df.size, 1) * 100)
    score = max(0.0, 100 - missing_pct - duplicate_penalty - outlier_penalty - constant_penalty - infinite_penalty)
    return {
        "quality_score": round(score, 1),
        "missing_pct": round(missing_pct, 2),
        "duplicate_count": duplicate_count,
        "outlier_count": outliers["row_count"],
        "outlier_counts": outliers["counts"],
        "constant_columns": constant,
        "infinite_count": infinite_count,
        "formula": "100 - missing% - duplicate% penalty - outlier row% penalty - constant-column% penalty - infinite-value% penalty",
    }
