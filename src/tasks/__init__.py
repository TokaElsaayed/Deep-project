"""Task registry used by src/cli.py. Register new tasks here."""
from __future__ import annotations

from src.tasks.base import Task


def get_task(name: str) -> Task:
    if name == "classification":
        from src.tasks.classification import ClassificationTask  # imported lazily: needs torch
        return ClassificationTask()
    if name == "colorization":
        from src.tasks.colorization import ColorizationTask
        return ColorizationTask()
    if name == "caption":
        from src.tasks.caption import CaptionTask
        return CaptionTask()
    raise ValueError(f"Unknown task {name!r}; available: {sorted(TASK_NAMES)}")


TASK_NAMES = ("classification", "colorization", "caption")
