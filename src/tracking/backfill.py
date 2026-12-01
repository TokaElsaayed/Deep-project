"""Log already-finished experiments into the tracker, from the result files committed in the repo.

These runs happened before tracking existed (Kaggle/Colab notebooks). Nothing is re-run or
re-computed: every number is read from the file named in the run's `source` tag, and every run is
tagged `origin=backfilled` so it can't be mistaken for a live-logged run.

    python -m src.tracking.backfill --backend mlflow            # writes ./mlflow.db (+ ./mlartifacts)
    mlflow ui --backend-store-uri sqlite:///mlflow.db           # then open http://127.0.0.1:5000
    python -m src.tracking.backfill --dry-run                   # print what would be logged
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.tracking.backends import BACKENDS, MemoryTracker, get_tracker
from src.tracking.base import Tracker

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class BackfillRun:
    name: str
    tags: dict[str, str]
    params: dict[str, Any]
    history: list[tuple[int, dict[str, float]]] = field(default_factory=list)   # (epoch, metrics)
    final: dict[str, float] = field(default_factory=dict)
    artifacts: list[Path] = field(default_factory=list)


def _percent(text: str, label: str) -> float:
    match = re.search(rf"{re.escape(label)}:?\s*\**([\d.]+)%", text)
    if not match:
        raise ValueError(f"'{label}' not found")
    return float(match.group(1)) / 100


def _history(path: Path, rename: dict[str, str] | None = None) -> list[tuple[int, dict[str, float]]]:
    frame = pd.read_csv(path).rename(columns=rename or {})
    return [(int(row["epoch"]), {k: float(v) for k, v in row.items() if k != "epoch"})
            for row in frame.to_dict("records")]


def _tags(family: str, source: str, **extra: str) -> dict[str, str]:
    return {"origin": "backfilled", "family": family, "source": source, **extra}


def basic_cnn(root: Path) -> BackfillRun:
    readme = root / "outputs/baseline/README_basic_cnn.md"
    text = readme.read_text(encoding="utf-8")
    test_loss = float(re.search(r"Test loss:\s*([\d.]+)", text).group(1))
    return BackfillRun(
        name="basic_cnn",
        tags=_tags("scratch", str(readme.relative_to(root)), status="superseded",
                   note="printed results only; no per-epoch history, predictions or checkpoint survive"),
        params={"architecture": "3 conv layers + global average pool + linear", "trainable_parameters": 119048,
                "input_size": 224, "optimizer": "Adam", "learning_rate": 0.001, "batch_size": 32, "epochs": 30,
                "seed": 42},
        final={"best_val_accuracy": _percent(text, "Best validation accuracy"),
               "test_accuracy": _percent(text, "Test accuracy"), "test_loss": test_loss},
        artifacts=[root / "outputs/baseline/training_curves.png"],
    )


def scratch_resnet(root: Path) -> BackfillRun:
    readme = root / "outputs/baseline/README.md"
    text = readme.read_text(encoding="utf-8")
    final = {"best_val_accuracy": _percent(text, "Best validation accuracy"),
             "test_accuracy": _percent(text, "Standard test accuracy"),
             "test_accuracy_flip_tta": _percent(text, "Test accuracy with horizontal-flip test-time augmentation (TTA)")}
    summary_path = root / "outputs/scratch_resnet_visualizations/evaluation_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        final["test_macro_f1_float32_reeval"] = summary["macro_f1"]
    return BackfillRun(
        name="scratch_resnet_experiment9",
        tags=_tags("scratch", f"{readme.relative_to(root)}; outputs/baseline/history.csv", selected="true"),
        params={"architecture": "ScratchResNet (4 residual stages, 64-512)", "stem_stride": 2, "input_size": 128,
                "epochs": 100, "batch_size": 64, "optimizer": "AdamW", "max_lr": 0.002, "weight_decay": 0.03,
                "scheduler": "OneCycleLR", "label_smoothing": 0.1, "dropout": 0.3, "cutmix_probability": 0.5,
                "seed": 42},
        history=_history(root / "outputs/baseline/history.csv"),
        final=final,
        artifacts=[root / "outputs/baseline/accuracy_curves.png", root / "outputs/baseline/loss_curves.png"],
    )


def transfer_runs(root: Path) -> list[BackfillRun]:
    config = yaml.safe_load((root / "configs/transfer_learning.yaml").read_text(encoding="utf-8"))
    runs = []
    for model in ("efficientnet_b3", "resnet50"):
        metrics_path = root / f"outputs/transfer_learning/{model}/evaluation_metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        selected_stage = Path(metrics["checkpoint"].replace("\\", "/")).parent.name
        for stage in ("feature_extraction", "fine_tuning"):
            folder = root / f"outputs/transfer_learning/{model}/{stage}"
            history = _history(folder / "history.csv")
            selected = stage == selected_stage
            final = {"best_val_accuracy": max(m["validation_accuracy"] for _, m in history)}
            if selected:
                final.update({k: metrics[k] for k in (
                    "test_accuracy", "test_loss", "macro_precision", "macro_recall", "macro_f1",
                    "weighted_precision", "weighted_recall", "weighted_f1", "total_training_seconds",
                    "test_inference_seconds_per_image")})
            runs.append(BackfillRun(
                name=f"{model}_{stage}",
                tags=_tags("transfer", f"{(folder / 'history.csv').relative_to(root)}"
                           + (f"; {metrics_path.relative_to(root)}" if selected else ""),
                           selected=str(selected).lower(),
                           note="" if selected else "not selected on validation; test metrics only in the superseded "
                                                    "notebook CSV (docs/report/transfer_results_verification.md)"),
                params={"model": model, "stage": stage, "pretrained": "ImageNet", "input_size": metrics["input_crop_size"],
                        "batch_size": config["training"]["batch_size"], "mixed_precision": config["training"]["mixed_precision"],
                        "fine_tune_backbone_blocks": config["training"]["fine_tune_backbone_blocks"] if stage == "fine_tuning" else 0,
                        **{f"{k}": v for k, v in config["training"][stage].items()}},
                history=history,
                final=final,
                artifacts=[folder / "training_curves.png"],
            ))
    return runs


def tuning_runs(root: Path) -> list[BackfillRun]:
    final_dir = root / "outputs/hyperparameter_tuning/final"
    summary = pd.read_csv(final_dir / "final_comparison.csv")
    runs = []
    for row in summary.to_dict("records"):
        name = row["candidate"]
        results = json.loads((final_dir / name / "evaluation_results.json").read_text(encoding="utf-8"))
        runs.append(BackfillRun(
            name=f"tuning_final_{name}",
            tags=_tags("tuning", f"{final_dir.relative_to(root)}/{name} (recovered from notebook0ce43d1600.ipynb log)",
                       selected=str(bool(row["selected"])).lower(), stem_stride="1"),
            params={"settings_from": name, "max_lr": row["max_lr"], "weight_decay": row["weight_decay"],
                    "short_run_val_acc": row["short_run_val_acc"], "epochs": int(row["epochs"]), "stem_stride": 1,
                    "batch_size": 64, "seed": 42},
            history=_history(final_dir / name / "history.csv"),
            final={"best_val_accuracy": results["best_validation_accuracy"],
                   "test_accuracy": results["standard_test_accuracy"],
                   "test_loss": results["standard_test_loss"],
                   "test_accuracy_flip_tta": results["horizontal_flip_tta_test_accuracy"],
                   "training_minutes": float(row["training_minutes"])},
            artifacts=[final_dir / "final_validation_curves.png"] if name == "optuna" else [],
        ))
    return runs


def collect_runs(root: Path = ROOT) -> list[BackfillRun]:
    return [basic_cnn(root), scratch_resnet(root), *transfer_runs(root), *tuning_runs(root)]


def log_runs(tracker: Tracker, runs: list[BackfillRun]) -> None:
    for run in runs:
        with tracker.run(run.name, run.tags):
            tracker.log_params(run.params)
            for step, metrics in run.history:
                tracker.log_metrics(metrics, step=step)
            tracker.log_metrics(run.final)
            for artifact in run.artifacts:
                tracker.log_artifact(artifact)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=BACKENDS, default="mlflow")
    parser.add_argument("--experiment", default="cub200-classification")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root holding the result files.")
    parser.add_argument("--tracking-uri", help="MLflow tracking URI (default: sqlite:///<root>/mlflow.db).")
    parser.add_argument("--dry-run", action="store_true", help="Print the runs instead of logging them.")
    args = parser.parse_args(argv)

    runs = collect_runs(args.root)
    tracker = MemoryTracker() if args.dry_run else get_tracker(args.backend, args.experiment, args.root, args.tracking_uri)
    log_runs(tracker, runs)
    for run in runs:
        best = run.final.get("best_val_accuracy")
        test = run.final.get("test_accuracy")
        print(f"{run.name:34s} epochs={len(run.history):3d}  val={best:.4f}  "
              f"test={'%.4f' % test if test is not None else '   -  '}  artifacts={sum(a.exists() for a in run.artifacts)}")
    print(f"{'Would log' if args.dry_run else 'Logged'} {len(runs)} runs"
          + ("" if args.dry_run else f" to {args.backend} experiment '{args.experiment}'"))


if __name__ == "__main__":
    main()
