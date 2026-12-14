import pandas as pd

from src.quality_assessment import assess_quality


def test_outlier_rows_count_positions_even_with_duplicate_index_labels():
    df = pd.DataFrame({"number": [0] * 8 + [1000, 1000]}, index=[1] * 10)

    quality = assess_quality(df)

    assert quality["outlier_count"] == 2
    assert quality["outlier_counts"]["number"] == 2
