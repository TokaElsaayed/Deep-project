"""Task registry used by src/cli.py. Register new tasks (e.g. captioning) here."""
from __future__ import annotations

from src.tasks.base import Task


def get_task(name: str) -> Task:
    if name == "classification":
        from src.tasks.classification import ClassificationTask  # imported lazily: needs torch
        return ClassificationTask()
    raise ValueError(f"Unknown task {name!r}; available: {sorted(TASK_NAMES)}")


TASK_NAMES = ("classification",)
