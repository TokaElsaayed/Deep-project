"""Tracker backends. MLflow and W&B are imported only when selected, so they are optional dependencies."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from src.tracking.base import Tracker, flatten, numeric_metrics


class NoOpTracker(Tracker):
    """Default: tracking switched off. Every call is accepted and ignored."""

    def start_run(self, run_name, tags=None): pass
    def log_params(self, params): pass
    def log_metrics(self, metrics, step=None): pass
    def log_artifact(self, path): pass
    def end_run(self, status="FINISHED"): pass


class MemoryTracker(Tracker):
    """Keeps everything in memory. Used for --dry-run backfills and in tests."""

    def __init__(self):
        self.runs: list[dict[str, Any]] = []
        self._current: dict[str, Any] | None = None

    def start_run(self, run_name, tags=None):
        if self._current is not None:
            raise RuntimeError("A run is already active.")
        self._current = {"name": run_name, "tags": dict(tags or {}), "params": {}, "metrics": [],
                         "artifacts": [], "status": None}

    def _run(self) -> dict[str, Any]:
        if self._current is None:
            raise RuntimeError("No active run; call start_run first.")
        return self._current

    def log_params(self, params):
        self._run()["params"].update(flatten(params))

    def log_metrics(self, metrics, step=None):
        self._run()["metrics"].append((step, numeric_metrics(metrics)))

    def log_artifact(self, path):
        self._run()["artifacts"].append(str(path))

    def end_run(self, status="FINISHED"):
        run = self._run()
        run["status"] = status
        self.runs.append(run)
        self._current = None


class MLflowTracker(Tracker):
    """Default store: SQLite database <root>/mlflow.db with artifacts in <root>/mlartifacts.
    (MLflow 3 rejects the old ./mlruns folder store.) View with:
        mlflow ui --backend-store-uri sqlite:///mlflow.db       (from the repository root)
    """

    def __init__(self, experiment: str, tracking_uri: str, artifact_root: Path | None = None):
        import mlflow  # optional dependency
        self.mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        if mlflow.get_experiment_by_name(experiment) is None:
            mlflow.create_experiment(experiment, artifact_location=Path(artifact_root).resolve().as_uri()
                                     if artifact_root else None)
        mlflow.set_experiment(experiment)

    def start_run(self, run_name, tags=None):
        self.mlflow.start_run(run_name=run_name, tags=dict(tags or {}))

    def log_params(self, params):
        flat = {k: (str(v)[:5000]) for k, v in flatten(params).items()}
        if flat:
            self.mlflow.log_params(flat)

    def log_metrics(self, metrics, step=None):
        clean = numeric_metrics(metrics)
        if clean:
            self.mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path):
        if Path(path).exists():
            self.mlflow.log_artifact(str(path))

    def end_run(self, status="FINISHED"):
        self.mlflow.end_run(status=status)


class WandbTracker(Tracker):
    """Weights & Biases; needs `pip install wandb` and `wandb login` (or WANDB_MODE=offline)."""

    def __init__(self, experiment: str, directory: Path):
        import wandb  # optional dependency
        self.wandb = wandb
        self.project = experiment
        self.directory = directory
        self._run = None

    def start_run(self, run_name, tags=None):
        tags = dict(tags or {})
        self._run = self.wandb.init(project=self.project, name=run_name, dir=str(self.directory),
                                    tags=[f"{k}={v}" for k, v in tags.items()][:20], config={"tags": tags},
                                    reinit=True)

    def log_params(self, params):
        self._run.config.update(flatten(params), allow_val_change=True)

    def log_metrics(self, metrics, step=None):
        clean = numeric_metrics(metrics)
        if clean:
            self._run.log(clean, step=step)

    def log_artifact(self, path):
        if Path(path).exists():
            self._run.save(str(path), base_path=str(Path(path).parent), policy="now")

    def end_run(self, status="FINISHED"):
        self._run.finish(exit_code=0 if status == "FINISHED" else 1)
        self._run = None


BACKENDS = ("none", "mlflow", "wandb")


def get_tracker(backend: str = "none", experiment: str = "cub200-classification", root: Path | None = None,
                tracking_uri: str | None = None) -> Tracker:
    root = Path(root or Path(__file__).resolve().parents[2])
    if backend in (None, "", "none"):
        return NoOpTracker()
    if backend == "mlflow":
        if tracking_uri is None:
            tracking_uri = "sqlite:///" + (root / "mlflow.db").resolve().as_posix()
        return MLflowTracker(experiment, tracking_uri, artifact_root=root / "mlartifacts")
    if backend == "wandb":
        return WandbTracker(experiment, root)
    raise ValueError(f"Unknown tracking backend {backend!r}; choose from {BACKENDS}.")
