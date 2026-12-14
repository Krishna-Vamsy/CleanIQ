import ctypes
from contextlib import nullcontext
import os
from pathlib import Path
import threading

import pandas as pd
from sklearn import config_context


_MB = 1024 * 1024
_RANDOM_FOREST_MB_PER_ROW = 0.015
_FALSE_VALUES = {"0", "false", "no", "off"}


def lightweight_mode() -> bool:
    return os.getenv("CLEANIQ_LIGHTWEIGHT_MODE", "1").strip().lower() not in _FALSE_VALUES


def estimator_n_jobs() -> int:
    return 1 if lightweight_mode() else min(2, os.cpu_count() or 1)


def cross_validation_n_jobs(split_count: int) -> int:
    return 1 if lightweight_mode() else min(split_count, 2)


def sklearn_working_memory_context():
    return config_context(working_memory=32) if lightweight_mode() else nullcontext()


def process_rss_mb() -> float | None:
    statm = Path("/proc/self/statm")
    if statm.exists():
        try:
            resident_pages = int(statm.read_text().split()[1])
            return resident_pages * os.sysconf("SC_PAGE_SIZE") / _MB
        except (OSError, ValueError, IndexError):
            return None

    if os.name == "nt":
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("page_fault_count", wintypes.DWORD),
                ("peak_working_set_size", ctypes.c_size_t),
                ("working_set_size", ctypes.c_size_t),
                ("quota_peak_paged_pool_usage", ctypes.c_size_t),
                ("quota_paged_pool_usage", ctypes.c_size_t),
                ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
                ("quota_non_paged_pool_usage", ctypes.c_size_t),
                ("pagefile_usage", ctypes.c_size_t),
                ("peak_pagefile_usage", ctypes.c_size_t),
                ("private_usage", ctypes.c_size_t),
            ]

        try:
            psapi = ctypes.WinDLL("psapi.dll")
            kernel32 = ctypes.WinDLL("kernel32.dll")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            ):
                return counters.working_set_size / _MB
        except (AttributeError, OSError):
            return None
    return None


def memory_limit_mb() -> float | None:
    configured_limit = os.getenv("CLEANIQ_MEMORY_LIMIT_MB")
    if configured_limit:
        try:
            limit = float(configured_limit)
            if limit > 0:
                return limit
        except ValueError:
            pass

    for path in (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        try:
            value = path.read_text().strip()
            if value == "max":
                continue
            limit_bytes = int(value)
            if 0 < limit_bytes < 1 << 60:
                return limit_bytes / _MB
        except (OSError, ValueError):
            continue
    return None


def estimate_transformed_matrix_mb(
    features: pd.DataFrame,
    max_onehot_cardinality: int = 50,
) -> float:
    if features.empty:
        return 0.0
    numeric = features.select_dtypes(include="number").columns
    categorical = [column for column in features.columns if column not in numeric]
    encoded_features = len(numeric)
    for column in categorical:
        categories = int(features[column].nunique(dropna=True))
        encoded_features += categories if categories <= max_onehot_cardinality else 1
    if encoded_features == 0:
        return 0.0

    nonzero_per_row = len(numeric) + len(categorical)
    density = nonzero_per_row / encoded_features
    rows = len(features)
    if density >= 0.3:
        estimated_bytes = rows * encoded_features * 8
    else:
        estimated_bytes = rows * nonzero_per_row * 12 + (rows + 1) * 4
    return estimated_bytes / _MB


def memory_preflight(
    features: pd.DataFrame,
    operation: str,
    models: list[str] | None = None,
) -> tuple[str, bool]:
    dataset_mb = features.memory_usage(index=True, deep=True).sum() / _MB
    matrix_mb = estimate_transformed_matrix_mb(features)
    rss_mb = process_rss_mb()
    limit_mb = memory_limit_mb()
    selected_models = set(models or [])
    model_mb = (
        _RANDOM_FOREST_MB_PER_ROW * len(features)
        if "Random Forest" in selected_models
        else 0.0
    )
    if "K-Nearest Neighbours" in selected_models:
        model_mb = max(model_mb, matrix_mb)
    estimated_peak_mb = (
        None if rss_mb is None else rss_mb + 2.5 * matrix_mb + model_mb
    )

    message = (
        f"Memory check before {operation}: input features use about {dataset_mb:.1f} MB; "
        f"the encoded matrix is estimated at {matrix_mb:.1f} MB. "
        "Tree/KNN memory allowances and working-set estimates are approximate."
    )
    if model_mb:
        message += f" Estimated selected-model allowance: {model_mb:.1f} MB."
    if rss_mb is not None:
        message += f" Current process RSS: {rss_mb:.1f} MB."
    else:
        message += " Process RSS is unavailable; the estimate omits current usage."
    if limit_mb is None:
        if os.getenv("CLEANIQ_MEMORY_LIMIT_MB"):
            message += (
                " CLEANIQ_MEMORY_LIMIT_MB is invalid; set it to a positive number or expose "
                "the container cgroup memory limit."
            )
        else:
            message += (
                " No memory limit was detected; set CLEANIQ_MEMORY_LIMIT_MB to enable "
                "limit-based warnings."
            )
        return message, False

    message += f" Detected memory limit: {limit_mb:.0f} MB."
    if estimated_peak_mb is not None:
        message += f" Approximate working-set estimate: {estimated_peak_mb:.1f} MB."
    at_risk = (
        estimated_peak_mb is not None and estimated_peak_mb >= limit_mb * 0.65
    ) or matrix_mb >= limit_mb * 0.4
    if at_risk:
        message += (
            " This operation may approach the container limit. No rows or algorithms will be "
            "silently removed; consider fewer selected models or a larger instance."
        )
    return message, at_risk


class PeakMemoryMonitor:
    def __init__(self, interval_seconds: float = 0.1):
        self.interval_seconds = interval_seconds
        self.start_mb: float | None = None
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self):
        self.start_mb = process_rss_mb()
        self.peak_mb = self.start_mb
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        current = process_rss_mb()
        if current is not None:
            self.peak_mb = max(self.peak_mb or current, current)

    def _sample(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            current = process_rss_mb()
            if current is not None:
                self.peak_mb = max(self.peak_mb or current, current)
