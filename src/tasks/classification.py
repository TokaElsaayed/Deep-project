"""Classification task for the CLI. It wraps the existing training/evaluation code; nothing here
re-implements a training loop:

- scratch_resnet:            src/training/train_scratch_resnet.py  (train, evaluate_test)
- efficientnet_b3, resnet50: src/training/transfer_learning.py     (train per stage, evaluate)
- predict (all models):      src/models/registry.py + src/evaluation/predict.py

Outputs go to the config's output_dir (default outputs/cli_runs/<model>), so re-running never
overwrites the committed results. --smoke uses a small random subset of the real splits
(64 train / 32 validation / 32 test images) and 1 epoch, to check the whole pipeline quickly.
"""
from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.smoke import make_smoke_splits
from src.models.registry import SCRATCH, SUPPORTED_MODELS, check_checkpoint, class_names, load_classifier
from src.tasks.base import Task
from src.tracking import Tracker, get_tracker

ROOT = Path(__file__).resolve().parents[2]


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


@dataclass
class Settings:
    model: str
    root: Path
    checkpoint: Path
    output_dir: Path
    splits: Path
    device: str
    smoke: bool
    tracker_backend: str
    experiment: str

    @classmethod
    def from_config(cls, config: dict[str, Any], options: argparse.Namespace) -> "Settings":
        model = config["model"]
        if model not in SUPPORTED_MODELS:
            raise ValueError(f"config model {model!r} is not one of {SUPPORTED_MODELS}")
        root = Path(getattr(options, "root", None) or ROOT)
        smoke = bool(getattr(options, "smoke", False))
        output_dir = resolve(root, getattr(options, "output_dir", None) or config.get("output_dir", f"outputs/cli_runs/{model}"))
        tracking = config.get("tracking", {})
        return cls(
            model=model,
            root=root,
            checkpoint=resolve(root, getattr(options, "checkpoint", None) or config["checkpoint"]),
            output_dir=output_dir / "smoke" if smoke else output_dir,
            splits=resolve(root, config.get("splits", "outputs/eda/splits.csv")),
            device=getattr(options, "device", None) or config.get("device", "auto"),
            smoke=smoke,
            tracker_backend=getattr(options, "tracker", None) or tracking.get("backend", "none"),
            experiment=tracking.get("experiment", "cub200-classification"),
        )

    def torch_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def tracker(self) -> Tracker:
        return get_tracker(self.tracker_backend, self.experiment, self.root)

    def tags(self, command: str, **extra: str) -> dict[str, str]:
        family = "scratch" if self.model == SCRATCH else "transfer"
        return {"origin": "live", "family": family, "model": self.model, "command": command,
                "smoke": str(self.smoke).lower(), **extra}

    def run_name(self, *parts: str) -> str:
        return "-".join([self.model, *parts] + (["smoke"] if self.smoke else []))

    def split_file(self) -> Path:
        if not self.smoke:
            return self.splits
        return make_smoke_splits(self.splits, self.output_dir / "smoke_splits.csv")


def _log_files(tracker: Tracker, *paths: Path) -> None:
    for path in paths:
        tracker.log_artifact(path)


class ClassificationTask(Task):
    name = "classification"

    # ------------------------------------------------------------------ train
    def train(self, config: dict[str, Any], options: argparse.Namespace) -> None:
        s = Settings.from_config(config, options)
        section = config.get("train", {})
        tracker = s.tracker()
        splits = s.split_file()
        epochs = 1 if s.smoke else getattr(options, "epochs", None)
        batch_size = getattr(options, "batch_size", None) or section.get("batch_size")

        if s.model == SCRATCH:
            from src.training.train_scratch_resnet import train as train_scratch
            run_args = argparse.Namespace(
                split_csv=splits, output_dir=s.output_dir,
                epochs=int(epochs or section.get("epochs", 100)),
                batch_size=int(batch_size or 64),
                max_lr=float(section.get("max_lr", 2e-3)),
                weight_decay=float(section.get("weight_decay", 0.03)),
                label_smoothing=float(section.get("label_smoothing", 0.1)),
                cutmix_probability=float(section.get("cutmix_probability", 0.5)),
                seed=int(section.get("seed", 42)),
                stem_stride=int(section.get("stem_stride", 2)),
                tracker=tracker,
            )
            with tracker.run(s.run_name("train"), s.tags("train")):
                tracker.log_params({k: v for k, v in vars(run_args).items() if k != "tracker"})
                train_scratch(run_args, s.torch_device())
                history = pd.read_csv(s.output_dir / "history.csv")
                tracker.log_metrics({"best_val_accuracy": float(history["val_acc"].max())})
                _log_files(tracker, s.output_dir / "config.json", s.output_dir / "history.csv",
                           *sorted(s.output_dir.glob("*.png")))
            print(f"Done. Checkpoint: {s.output_dir / 'best.pth'}")
            return

        from src.training.transfer_learning import train as train_transfer
        base_config = resolve(ROOT, section.get("base_config", "configs/transfer_learning.yaml"))
        overrides = copy.deepcopy(section.get("overrides", {}))
        overrides["outputs_dir"] = str(s.output_dir)
        if s.smoke:
            overrides.setdefault("dataset", {})["splits"] = str(splits)
        best: dict[str, float] = {}
        checkpoints: dict[str, Path] = {}
        for stage in section.get("stages", ["feature_extraction", "fine_tuning"]):
            init = checkpoints.get("feature_extraction") if stage == "fine_tuning" else None
            run_args = argparse.Namespace(
                config=base_config, model=s.model, device=s.device, batch_size=batch_size, stage=stage,
                epochs=epochs, patience=None, init_checkpoint=str(init) if init else None,
                overrides=overrides, tracker=tracker,
            )
            with tracker.run(s.run_name("train", stage), s.tags("train", stage=stage)):
                tracker.log_params({"model": s.model, "stage": stage, "base_config": str(base_config),
                                    "init_checkpoint": str(init), "epochs_override": epochs,
                                    "batch_size_override": batch_size, "overrides": overrides})
                train_transfer(run_args)
                folder = s.output_dir / s.model / stage
                history = pd.read_csv(folder / "history.csv")
                best[stage] = float(history["validation_accuracy"].max())
                checkpoints[stage] = folder / "best_checkpoint.pth"
                tracker.log_metrics({"best_val_accuracy": best[stage]})
                _log_files(tracker, folder / "history.csv", folder / "training_curves.png")

        selected = max(best, key=best.get)   # model selection on validation accuracy only
        selection = {"selected_stage": selected, "checkpoint": str(checkpoints[selected]),
                     "best_validation_accuracy": best, "rule": "highest validation accuracy"}
        (s.output_dir / s.model).mkdir(parents=True, exist_ok=True)
        (s.output_dir / s.model / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        print(f"Selected stage on validation accuracy: {selected} ({best[selected]:.4f}); checkpoint: {checkpoints[selected]}")
        print("Evaluate it on the test split with: python -m src.cli evaluate ... --checkpoint " + str(checkpoints[selected]))

    # ------------------------------------------------------------------ evaluate
    def evaluate(self, config: dict[str, Any], options: argparse.Namespace) -> None:
        s = Settings.from_config(config, options)
        checkpoint = check_checkpoint(s.checkpoint, s.model)
        tracker = s.tracker()
        splits = s.split_file()
        batch_size = getattr(options, "batch_size", None)

        with tracker.run(s.run_name("evaluate"), s.tags("evaluate", checkpoint=str(checkpoint))):
            tracker.log_params({"model": s.model, "checkpoint": str(checkpoint), "splits": str(splits)})
            if s.model == SCRATCH:
                from src.training.train_scratch_resnet import evaluate_test
                run_args = argparse.Namespace(checkpoint=checkpoint, split_csv=splits, batch_size=int(batch_size or 128),
                                              output_dir=s.output_dir, stem_stride=2)
                evaluate_test(run_args, s.torch_device())
                results_path = s.output_dir / "evaluation_results.json"
            else:
                from src.training.transfer_learning import evaluate as evaluate_transfer
                section = config.get("evaluate", {})
                overrides = copy.deepcopy(section.get("overrides", {}))
                overrides["outputs_dir"] = str(s.output_dir)
                if s.smoke:
                    overrides.setdefault("dataset", {})["splits"] = str(splits)
                run_args = argparse.Namespace(
                    config=resolve(ROOT, section.get("base_config", "configs/transfer_learning.yaml")),
                    model=s.model, device=s.device, batch_size=batch_size, checkpoint=str(checkpoint),
                    overrides=overrides)
                evaluate_transfer(run_args)
                results_path = s.output_dir / s.model / "evaluation_metrics.json"
            results = json.loads(results_path.read_text(encoding="utf-8"))
            tracker.log_metrics(results)
            _log_files(tracker, results_path)
        print(f"Results: {results_path}")

    # ------------------------------------------------------------------ predict
    def predict(self, config: dict[str, Any], options: argparse.Namespace) -> None:
        from src.evaluation.predict import Predictor, load_image
        s = Settings.from_config(config, options)
        classifier = load_classifier(s.model, None if s.smoke else s.checkpoint, s.torch_device(),
                                     random_weights=s.smoke)
        image_path = getattr(options, "image", None)
        if image_path:
            image = load_image(Path(image_path))
        elif s.smoke:
            image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8))
        else:
            raise ValueError("predict needs --image (or --smoke).")
        predictions = Predictor(classifier, class_names()).predict(image, int(getattr(options, "top_k", 5)))
        if getattr(options, "json", False):
            print(json.dumps({"model": s.model, "image": str(image_path), "smoke": s.smoke,
                              "predictions": [p.as_dict() for p in predictions]}, indent=2))
            return
        print(f"{s.model}{' (SMOKE: random weights)' if s.smoke else ''} | image: {image_path or 'synthetic'}")
        for p in predictions:
            print(f"  {p.rank}. {p.class_name:35s} {p.probability:6.1%}  (class {p.class_index})")
