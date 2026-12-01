"""Project command line.

    python -m src.cli train    --task classification --config configs/cls_efficientnet_b3.yaml
    python -m src.cli evaluate --task classification --config configs/cls_efficientnet_b3.yaml
    python -m src.cli predict  --task classification --config configs/cls_efficientnet_b3.yaml --image bird.jpg

Configs: configs/cls_scratch_resnet.yaml, cls_efficientnet_b3.yaml, cls_resnet50.yaml.
Common options:
  --smoke              fast pipeline check (small data subset, 1 epoch; random weights for predict)
  --tracker mlflow     log the run (none | mlflow | wandb); default from the config
  --root PATH          base for relative paths in the config, e.g. a Google Drive folder
Related entry points: python -m src.visualization.gradcam_report, python -m src.evaluation.benchmark,
python -m src.tracking.backfill.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from src.tasks import TASK_NAMES, get_task
from src.tracking import BACKENDS

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ("train", "evaluate", "predict")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    help_text = {"train": "train a model (outputs to the config's output_dir)",
                 "evaluate": "evaluate a checkpoint on the test split",
                 "predict": "top-k species for one image"}
    for command in COMMANDS:
        sub = commands.add_parser(command, help=help_text[command])
        sub.add_argument("--task", choices=TASK_NAMES, help="defaults to the config's 'task'")
        sub.add_argument("--config", type=Path, required=True)
        sub.add_argument("--root", type=Path, default=ROOT, help="base for relative paths in the config")
        sub.add_argument("--device", help="auto (default), cpu or cuda")
        sub.add_argument("--checkpoint", type=Path, help="override the config's checkpoint")
        sub.add_argument("--output-dir", type=Path, help="override the config's output_dir")
        sub.add_argument("--tracker", choices=BACKENDS, help="override the config's tracking backend")
        sub.add_argument("--batch-size", type=int)
        sub.add_argument("--smoke", action="store_true", help="fast pipeline check")
        if command == "train":
            sub.add_argument("--epochs", type=int)
        if command == "predict":
            sub.add_argument("--image", type=Path)
            sub.add_argument("--top-k", type=int, default=5)
            sub.add_argument("--json", action="store_true", help="print the predictions as JSON")
    return parser


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or "model" not in config:
        raise ValueError(f"{path} must be a mapping with at least a 'model' key.")
    return config


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    task_name = args.task or config.get("task", "classification")
    if args.task and config.get("task") and args.task != config["task"]:
        parser.error(f"--task {args.task} does not match the config's task '{config['task']}'")
    if args.command == "predict" and args.image is None and not args.smoke:
        parser.error("predict needs --image (or --smoke)")
    getattr(get_task(task_name), args.command)(config, args)


if __name__ == "__main__":
    main()
