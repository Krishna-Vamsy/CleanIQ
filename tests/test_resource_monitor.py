import numpy as np
import pandas as pd

from src.model_training import get_model
from src.resource_monitor import (
    PeakMemoryMonitor,
    estimate_transformed_matrix_mb,
    memory_preflight,
    process_rss_mb,
)


def test_lightweight_mode_uses_one_random_forest_worker(monkeypatch):
    monkeypatch.setenv("CLEANIQ_LIGHTWEIGHT_MODE", "1")

    model = get_model("Random Forest", "regression")

    assert model.n_jobs == 1


def test_lightweight_mode_can_be_disabled_without_unbounded_workers(monkeypatch):
    monkeypatch.setenv("CLEANIQ_LIGHTWEIGHT_MODE", "0")

    model = get_model("Random Forest", "classification")

    assert model.n_jobs in {1, 2}


def test_transformed_matrix_estimate_accounts_for_frequency_encoded_columns():
    features = pd.DataFrame({
        "number_a": np.arange(100),
        "number_b": np.arange(100),
        "low_cardinality": [f"level-{index % 40}" for index in range(100)],
        "high_cardinality": [f"category-{index}" for index in range(100)],
    })

    estimated_mb = estimate_transformed_matrix_mb(features)

    assert 0 < estimated_mb < 0.01


def test_memory_preflight_warns_without_discarding_data(monkeypatch):
    monkeypatch.setenv("CLEANIQ_MEMORY_LIMIT_MB", "512")
    monkeypatch.setattr("src.resource_monitor.process_rss_mb", lambda: 450.0)
    features = pd.DataFrame(np.ones((8000, 100)))

    message, at_risk = memory_preflight(features, "model evaluation")

    assert at_risk
    assert "may approach the container limit" in message
    assert "No rows or algorithms will be silently removed" in message


def test_random_forest_preflight_includes_model_memory_allowance(monkeypatch):
    monkeypatch.setenv("CLEANIQ_MEMORY_LIMIT_MB", "512")
    monkeypatch.setattr("src.resource_monitor.process_rss_mb", lambda: 150.0)
    features = pd.DataFrame(np.ones((16000, 4)))

    message, at_risk = memory_preflight(
        features, "held-out model comparison", ["Random Forest"],
    )

    assert at_risk
    assert "Estimated selected-model allowance: 240.0 MB" in message


def test_invalid_memory_limit_configuration_is_reported(monkeypatch):
    monkeypatch.setenv("CLEANIQ_MEMORY_LIMIT_MB", "not-a-number")
    monkeypatch.setattr("src.resource_monitor.process_rss_mb", lambda: 100.0)
    features = pd.DataFrame({"value": [1.0, 2.0]})

    message, at_risk = memory_preflight(features, "model evaluation")

    assert not at_risk
    assert "CLEANIQ_MEMORY_LIMIT_MB is invalid" in message


def test_peak_memory_monitor_reports_process_rss():
    with PeakMemoryMonitor() as monitor:
        current = process_rss_mb()

    assert monitor.start_mb is not None
    assert monitor.peak_mb is not None
    assert current is not None
    assert monitor.peak_mb >= monitor.start_mb
