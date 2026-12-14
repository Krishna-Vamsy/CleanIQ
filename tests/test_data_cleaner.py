import pandas as pd
from src.data_cleaner import trim_whitespace, remove_duplicates, remove_constant_columns
from src.transformers import FrequencyEncoder


def test_trim_whitespace():
    df = pd.DataFrame({"category": [" A ", "B"]})
    out = trim_whitespace(df)
    assert out.iloc[0, 0] == "A"


def test_remove_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    out, affected = remove_duplicates(df)
    assert len(out) == 2
    assert affected == 1


def test_remove_constant_columns():
    df = pd.DataFrame({"constant": [1, 1, 1], "varying": [1, 2, 3]})
    out, cols = remove_constant_columns(df)
    assert cols == ["constant"]
    assert "constant" not in out


def test_frequency_encoder_does_not_merge_missing_values_with_literal_sentinel():
    df = pd.DataFrame({"category": ["__MISSING__", None, "A", "A"]})

    encoded = FrequencyEncoder().fit_transform(df)

    assert encoded[0, 0] == 0.25
    assert encoded[1, 0] == 0.25
