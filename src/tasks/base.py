"""A task = one kind of problem (classification now; captioning in a later milestone).
The CLI only knows this interface, so adding a task never changes src/cli.py's commands."""
from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from typing import Any


class Task(ABC):
    name: str

    @abstractmethod
    def train(self, config: dict[str, Any], options: argparse.Namespace) -> None: ...

    @abstractmethod
    def evaluate(self, config: dict[str, Any], options: argparse.Namespace) -> None: ...

    @abstractmethod
    def predict(self, config: dict[str, Any], options: argparse.Namespace) -> None: ...
