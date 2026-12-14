import pandas as pd

from src.data_profiler import detect_direct_target_leakage


def test_direct_target_copy_is_flagged_but_excluded_features_are_not():
    df = pd.DataFrame({
        "target_copy": [0, 1, 0, 1],
        "feature": [1, 3, 5, 7],
        "label": [0, 1, 0, 1],
    })

    assert detect_direct_target_leakage(df, "label") == ["target_copy"]
    assert detect_direct_target_leakage(df, "label", ["target_copy"]) == []
