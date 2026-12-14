from io import BytesIO

import pandas as pd
import numpy as np
from src.pipeline_generator import build_preprocessor
from src.pipeline_optimizer import (
    optimize, create_cleaned_dataset, create_cleaned_dataset_csv,
    create_quality_dataset, _transform_preview,
)


def test_completed_candidate_creates_cleaned_version():
    X = pd.DataFrame({
        "number": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        "category": ["A", "B"] * 10,
    })
    y = pd.Series([0, 1] * 10)
    cleaned = {}
    ranking, best = optimize(X, y, "classification", "Logistic Regression", "accuracy",
                             "Quick", 3, 42, cleaned_versions=cleaned)
    assert not ranking.empty
    assert best is not None
    assert cleaned


def test_full_data_cleaned_dataset_is_created():
    df = pd.DataFrame({
        "number": [1, 2, 3, 4, 5, 6],
        "category": ["A", "B", "A", "C", "B", "C"],
        "label": [0, 1, 0, 1, 1, 0],
    })
    cleaned = create_cleaned_dataset(df, "label", [], "Baseline")
    assert "label" in cleaned.columns
    assert len(cleaned) == len(df)


def test_cleaned_dataset_preserves_source_and_encoded_feature_names():
    df = pd.DataFrame({
        "year": range(60),
        "km_driven": range(1000, 1060),
        "seats": [4, 5, 7] * 20,
        "fuel": ["Diesel", "Petrol", "CNG"] * 20,
        "registration_id": [f"registration-{index}" for index in range(60)],
        "selling_price": range(60000, 60060),
    })

    for pipeline_name in (
        "Baseline",
        "IQR-capped Median + One-hot + Standard",
    ):
        csv_bytes, _ = create_cleaned_dataset_csv(
            df, "selling_price", [], pipeline_name,
        )
        cleaned = pd.read_csv(BytesIO(csv_bytes))

        assert "numeric__year" in cleaned.columns
        assert "numeric__km_driven" in cleaned.columns
        assert "numeric__seats" in cleaned.columns
        assert "categorical__fuel_Diesel" in cleaned.columns
        assert "frequency__registration_id" in cleaned.columns
        assert "selling_price" in cleaned.columns
        assert not any(column.startswith("feature_") for column in cleaned.columns)


def test_full_data_cleaned_dataset_drops_duplicates_created_by_imputation():
    df = pd.DataFrame({
        "number": [1.0, np.nan, 1.0],
        "label": [0, 0, 1],
    })
    cleaned = create_cleaned_dataset(df, "label", [], "Baseline")

    assert len(cleaned) == 2
    assert cleaned.duplicated().sum() == 0


def test_optimizer_accepts_duplicate_dataframe_indexes_without_row_multiplication():
    X = pd.DataFrame({"number": range(20)}, index=[0] * 20)
    y = pd.Series([0, 1] * 10, index=[0] * 20)

    ranking, best = optimize(X, y, "classification", "Logistic Regression", "accuracy")

    assert best is not None
    assert len(ranking) == 6


def test_sparse_one_hot_preview_stays_sparse():
    X = pd.DataFrame({"category": [f"value-{index}" for index in range(60)]})
    y = pd.Series([0, 1] * 30, name="label")
    preprocessor = build_preprocessor([], ["category"], scaler="none")

    preview = _transform_preview(preprocessor, X, y)

    assert any(isinstance(dtype, pd.SparseDtype) for dtype in preview.dtypes)


def test_optimizer_preprocessor_applies_iqr_capping():
    X = pd.DataFrame({"number": [0.0, 1.0, 2.0, 100.0]})
    preprocessor = build_preprocessor(["number"], [], scaler="none", outlier="iqr")

    transformed = preprocessor.fit_transform(X)

    assert transformed[-1, 0] < 100


def test_quality_dataset_uses_source_schema_after_imputation():
    df = pd.DataFrame({
        "number": [1.0, np.nan, 1.0],
        "label": [0, 0, 1],
    })

    cleaned = create_quality_dataset(df, "label", [], "Baseline")

    assert tuple(cleaned.columns) == tuple(df.columns)
    assert cleaned.isna().sum().sum() == 0
    assert cleaned.duplicated().sum() == 0
