"""Discover and load trusted model artifacts stored with the application."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from backend.task_catalog import TASK_BY_KEY


BACKEND_DIR = Path(__file__).resolve().parent
MODEL_ROOT = BACKEND_DIR / "models"
MODEL_EXTENSIONS = {".joblib", ".pkl", ".pickle"}


def model_directory(task_key: str) -> Path:
    if task_key not in TASK_BY_KEY:
        raise ValueError(f"Unknown task module: {task_key}")
    return MODEL_ROOT / task_key


def find_model(task_key: str) -> Path | None:
    """Find exactly one model for a task; reject ambiguous artifact folders."""
    task_dir = model_directory(task_key)
    if not task_dir.exists():
        return None

    artifacts = sorted(
        path
        for path in task_dir.iterdir()
        if path.is_file() and path.suffix.casefold() in MODEL_EXTENSIONS
    )
    if len(artifacts) > 1:
        names = ", ".join(path.name for path in artifacts)
        raise ValueError(
            f"Multiple models found for {TASK_BY_KEY[task_key].title}: {names}. "
            f"Keep only the model to use in {task_dir}."
        )
    return artifacts[0] if artifacts else None


def load_model(path: Path) -> Any:
    """Load a trusted local artifact and validate its prediction interface."""
    model = joblib.load(path)
    if not callable(getattr(model, "predict", None)):
        raise TypeError(
            f"Model artifact {path.name} must be a fitted object with a predict() method."
        )
    return model


def model_feature_names(model: Any, task_key: str) -> list[str]:
    """Use fitted feature names when available; otherwise use the task contract."""
    fitted_names = getattr(model, "feature_names_in_", None)
    if fitted_names is not None:
        names = [str(name) for name in fitted_names]
    else:
        names = [feature.name for feature in TASK_BY_KEY[task_key].model_features]

    if len(names) != len(set(names)):
        raise ValueError(f"The {task_key} model reports duplicate input feature names.")

    expected_count = getattr(model, "n_features_in_", None)
    if expected_count is not None and int(expected_count) != len(names):
        raise ValueError(
            f"The {task_key} model expects {expected_count} features, but its "
            f"configured input schema has {len(names)}. Provide a model trained "
            "with named dataframe columns or update the task input schema."
        )
    return names


def model_feature_schema(task_key: str) -> dict[str, Any]:
    """Return a JSON-serializable feature schema for teammates' model handoffs."""
    task = TASK_BY_KEY.get(task_key)
    if task is None:
        raise ValueError(f"Unknown task module: {task_key}")
    return {
        "task": task.key,
        "features": [
            {"name": feature.name, "kind": feature.kind}
            for feature in task.model_features
        ],
    }
