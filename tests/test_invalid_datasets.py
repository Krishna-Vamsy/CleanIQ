import pandas as pd
import pytest
from src.data_loader import validate_dataset


def test_empty_dataset():
    with pytest.raises(ValueError):
        validate_dataset(pd.DataFrame())


def test_all_missing_column():
    df = pd.DataFrame({"x": [None, None]})
    validate_dataset(df)
    assert df["x"].isna().all()
