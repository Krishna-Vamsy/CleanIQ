import pandas as pd

from views.cleaning import apply_manual_transformations


def test_manual_cleaning_never_changes_target_values():
    df = pd.DataFrame({
        "feature": [1.0, None, 100.0],
        "label": [0, None, 1],
    })

    cleaned = apply_manual_transformations(
        df, "label", "Median", "IQR cap", "No action", "StandardScaler",
    )

    assert cleaned["label"].equals(df["label"])
    assert cleaned["feature"].notna().all()


def test_manual_z_score_removal_uses_features_not_target():
    df = pd.DataFrame({
        "feature": [1.0] * 18 + [1_000_000.0, 1.0],
        "label": [0] * 19 + [1000],
    })

    cleaned = apply_manual_transformations(
        df, "label", "No action", "Z-score remove", "No action", "No scaling",
    )

    assert 1000 in cleaned["label"].values
    assert len(cleaned) == 19
