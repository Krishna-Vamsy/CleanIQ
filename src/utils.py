from pathlib import Path


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def safe_float(value: float) -> float:
    return float(value) if value is not None else 0.0
