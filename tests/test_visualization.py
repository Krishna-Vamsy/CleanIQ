import pandas as pd
from src.visualization import missing_bar


def test_missing_bar_with_missing_values():
    df = pd.DataFrame({"a": [1, None], "b": [None, None]})
    fig = missing_bar(df)
    assert fig is not None


def test_missing_bar_without_missing_values():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    fig = missing_bar(df)
    assert fig is not None
