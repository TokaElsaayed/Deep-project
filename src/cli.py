"""Project command line.

    python -m src.cli train    --task classification --config configs/cls_efficientnet_b3.yaml
    python -m src.cli evaluate --task classification --config configs/cls_efficientnet_b3.yaml
    python -m src.cli predict  --task classification --config configs/cls_efficientnet_b3.yaml --image bird.jpg

    python -m src.cli predict  --config configs/colorization_l1_finetuned.yaml --checkpoint best.pt --image bird.jpg
    python -m src.cli predict  --config configs/caption_lstm.yaml --checkpoint best.pt --image bird.jpg
    python -m src.cli evaluate --config configs/caption_lstm.yaml --data-root <Drive>/dl_project     # validation

Configs: configs/cls_*.yaml (classification), colorization*.yaml (colorization), caption_lstm.yaml and
caption_attention*.yaml (caption). Final models: cls_efficientnet_b3, colorization_l1_finetuned, caption_lstm.
Common options:
  --smoke              fast pipeline check (small data subset, 1 epoch; random weights for predict)
  --tracker mlflow     log the run (none | mlflow | wandb); default from the config
  --root PATH          classification: base for relative paths in the config, e.g. a Google Drive folder
  --data-root PATH     colorization / caption: the data folder (image cache; or features, tokens, checkpoints)
  --final              colorization / caption evaluate: allow scoring the test split (the final model, once)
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
# Options only colorization / caption read: classification refuses them instead of silently ignoring them.
MILESTONE_2_OPTIONS = ("data_root", "resume", "split", "final", "again", "zhang_repo", "decode", "k")
# --task without --config: the task's final model (so `predict --task caption --image bird.jpg` works as is)
FINAL_CONFIGS = {"classification": Path("configs/cls_efficientnet_b3.yaml"),
                 "colorization": Path("configs/colorization_l1_finetuned.yaml"),
                 "caption": Path("configs/caption_lstm.yaml")}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    help_text = {"train": "train a model (outputs to the config's output_dir)",
                 "evaluate": "evaluate a checkpoint (classification: test; caption: validation, or test with --final)",
                 "predict": "species, colors or caption for one image"}
    for command in COMMANDS:
        sub = commands.add_parser(command, help=help_text[command])
        sub.add_argument("--task", choices=TASK_NAMES, help="defaults to the config's 'task'")
        sub.add_argument("--config", type=Path, help="default with --task: the task's final model config")
        sub.add_argument("--root", type=Path, default=ROOT, help="base for relative paths in the config")
        sub.add_argument("--device", help="auto (default), cpu or cuda")
        sub.add_argument("--checkpoint", type=Path, help="override the config's checkpoint")
        sub.add_argument("--output-dir", type=Path, help="override the config's output_dir")
        sub.add_argument("--tracker", choices=BACKENDS, help="override the config's tracking backend")
        sub.add_argument("--batch-size", type=int)
        sub.add_argument("--smoke", action="store_true", help="fast pipeline check")
        sub.add_argument("--data-root", help="colorization / caption: the data folder")
        if command == "train":
            sub.add_argument("--epochs", type=int)
            sub.add_argument("--resume", action="store_true", help="colorization / caption: continue from last.pt")
        if command == "evaluate":
            sub.add_argument("--split", choices=("validation", "test"), help="caption: default validation")
            sub.add_argument("--final", action="store_true", help="allow the test evaluation of the final model")
            sub.add_argument("--again", action="store_true", help="repeat a test evaluation (say so in the report)")
            sub.add_argument("--zhang-repo", type=Path, help="colorization: a clone of richzhang/colorization")
        if command in ("evaluate", "predict"):
            sub.add_argument("--decode", choices=("greedy", "beam"), help="caption: default from the config")
            sub.add_argument("--beam-size", "--k", dest="k", type=int, help="caption: beam width, default from the config")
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
    if args.config is None:
        if args.task is None:
            parser.error("give --config, or --task to use that task's final model config")
        args.config = ROOT / FINAL_CONFIGS[args.task]
    config = load_config(args.config)
    task_name = args.task or config.get("task", "classification")
    if args.task and config.get("task") and args.task != config["task"]:
        parser.error(f"--task {args.task} does not match the config's task '{config['task']}'")
    if task_name == "classification":
        unused = [name for name in MILESTONE_2_OPTIONS if getattr(args, name, None)]
        if unused:
            parser.error("not used by classification: " + ", ".join("--" + n.replace("_", "-") for n in unused))
    if args.command == "predict" and args.image is None and not args.smoke:
        parser.error("predict needs --image (or --smoke)")
    getattr(get_task(task_name), args.command)(config, args)


if __name__ == "__main__":
    main()
