"""Experiment-tracking interface. Training/evaluation code talks only to `Tracker`, so the backend
(MLflow, Weights & Biases, or nothing) is chosen by configuration without changing that code."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping


def flatten(params: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """{'train': {'lr': 1}} -> {'train.lr': 1}; lists/None become strings (trackers store flat params)."""
    flat: dict[str, Any] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten(value, f"{name}."))
        elif isinstance(value, (str, int, float, bool)):
            flat[name] = value
        else:
            flat[name] = str(value)
    return flat


def numeric_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Keep finite numbers only (paths, notes and NaN are not metrics)."""
    clean = {}
    for key, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(float(value)):
            clean[key] = float(value)
    return clean


class Tracker(ABC):
    """One run at a time: start_run -> log_* -> end_run (or use `with tracker.run(...)`)."""

    @abstractmethod
    def start_run(self, run_name: str, tags: Mapping[str, str] | None = None) -> None: ...

    @abstractmethod
    def log_params(self, params: Mapping[str, Any]) -> None: ...

    @abstractmethod
    def log_metrics(self, metrics: Mapping[str, Any], step: int | None = None) -> None: ...

    @abstractmethod
    def log_artifact(self, path: Path) -> None: ...

    @abstractmethod
    def end_run(self, status: str = "FINISHED") -> None: ...

    @contextmanager
    def run(self, run_name: str, tags: Mapping[str, str] | None = None) -> Iterator["Tracker"]:
        self.start_run(run_name, tags)
        try:
            yield self
        except BaseException:
            self.end_run("FAILED")
            raise
        self.end_run("FINISHED")
