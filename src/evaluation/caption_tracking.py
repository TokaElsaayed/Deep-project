"""What every captioning run logs, and where (team plan section 6). Logging itself goes through the shared
tracker in src/tracking (tracker.log_params / log_metrics / log_artifact); nothing here calls MLflow.

  * store: <root>/tracking (config `tracking.root`, relative to --root): on Colab the shared Drive folder
    dl_project/tracking/ (team plan section 2). Passed to src.tracking.get_tracker(root=...).
  * experiment: `tracking.experiment` (cub200-captioning, DECISIONS.md).
  * run name: caption/<member>/<description>/<split> (DECISIONS.md, 2026-12-10).
  * tags: {"type": baseline | experiment | final | failed | smoke-test} (team plan section 6); every other
    field is a param. A run that raises is closed with status FAILED by the tracker.
  * params on every run (`run_context`): config file, git commit, encoder SHA-256, splits.csv SHA-256,
    vocabulary fingerprint, input size, seed, features folder.
"""
from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.data.caption_features import file_sha256
from src.tracking import get_tracker

RUN_TYPES = ("baseline", "experiment", "final", "failed", "smoke-test")
DEFAULT_EXPERIMENT = "cub200-captioning"
REPO = Path(__file__).resolve().parents[2]


def tracking_experiment(cfg: dict) -> str:
    return cfg.get("tracking", {}).get("experiment") or DEFAULT_EXPERIMENT


def caption_tracker(cfg: dict, backend: str | None = None):
    """The shared tracker for captioning: --tracker (backend) overrides tracking.backend; store in tracking.root."""
    settings = cfg.get("tracking", {})
    backend = backend or settings.get("backend") or "none"
    root = settings.get("root")
    return get_tracker(backend, experiment=tracking_experiment(cfg), root=Path(root) if root else None)


def run_tags(cfg: dict, run_type: str) -> dict[str, str]:
    """{"type": ...} from the team plan's set; any smoke run is "smoke-test"."""
    if run_type not in RUN_TYPES:
        raise ValueError(f"run type must be one of {RUN_TYPES}, got {run_type!r}")
    return {"type": "smoke-test" if cfg.get("smoke") else run_type}


def member_of(run: str) -> str | None:
    """'caption/m4/lstm-beam3' -> 'm4'."""
    parts = run.split("/")
    return parts[1] if len(parts) > 1 and parts[0] == "caption" and parts[1][:1] == "m" else None


def git_commit() -> str:
    """HEAD of the repository, with '-dirty' if tracked code or configs have uncommitted changes; 'unknown'
    without git. outputs/ is ignored: the scoring itself rewrites the tracked runs.csv and score files."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=30)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".",
                                ":(exclude)outputs"], cwd=REPO,
                               capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if head.returncode != 0:
        return "unknown"
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


@lru_cache(maxsize=8)
def _sha256(path: str, size: int, mtime: float) -> str:
    return file_sha256(path)


def sha256_of(path) -> str | None:
    path = Path(path) if path else None
    if path is None or not path.is_file():
        return None
    stat = path.stat()
    return _sha256(str(path), stat.st_size, stat.st_mtime)


def vocab_fingerprint(cfg: dict) -> str | None:
    from src.data.caption_vocab import Vocabulary
    path = cfg.get("vocab_file")
    return Vocabulary.load(path).fingerprint() if path and Path(path).is_file() else None


def run_context(cfg: dict, **overrides: Any) -> dict[str, Any]:
    """The params team plan section 6 asks every run to log. Pass overrides for what a run does differently
    (features_folder, input_size, encoder_sha256 for BLIP...). Values that cannot be read are None."""
    encoder = cfg.get("encoder", {})
    context = {
        "config_file": str(cfg["config_file"]) if cfg.get("config_file") else None,
        "git_commit": git_commit(),
        "encoder_sha256": sha256_of(encoder.get("checkpoint")),
        "splits_sha256": sha256_of(cfg.get("splits")),
        "vocab_fingerprint": vocab_fingerprint(cfg),
        "input_size": encoder.get("input_size"),
        "seed": cfg.get("seed"),
        "features_folder": None,
        "smoke": bool(cfg.get("smoke")),
    }
    context.update(overrides)
    return context


def log_config(tracker, cfg: dict) -> None:
    """The config file itself, as an artifact of the run."""
    if cfg.get("config_file") and Path(cfg["config_file"]).is_file():
        tracker.log_artifact(Path(cfg["config_file"]))
