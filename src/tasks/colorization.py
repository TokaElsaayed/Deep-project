"""Colorization task (Task 2.1, Member 2): the Trainer, the Predictor and the CLI adapter.

Registered in src/tasks/__init__.py: python -m src.cli train|evaluate|predict --config configs/colorization*.yaml.
`evaluate` is the final TEST evaluation, so it needs --final. The direct entry points still work:
    python -m src.training.train_colorization --config configs/colorization.yaml          # train
    python -m src.tasks.colorization --config configs/colorization.yaml --image bird.jpg  # predict
    python -m src.evaluation.colorization_benchmark --config configs/<final>.yaml ...    # test + Zhang

Nothing here re-implements training: ColorizationTrainer lives in src/training/train_colorization.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from PIL import Image
from torchvision import transforms as T

from src.data.color import l_to_gray_rgb, lab_to_rgb, rgb_to_lab
from src.data.colorization_dataset import base_transform
from src.models.colorization_unet import ColorizationUNet, build_colorization_model
from src.tasks.base import Task
from src.training.train_colorization import ColorizationTrainer, repo_path, run
from src.training.train_scratch_resnet import CACHE_SIZE, IMAGE_SIZE

__all__ = ["ColorizationTrainer", "ColorizationPredictor", "ColorizationTask", "default_checkpoint"]

# Same pipeline as the dataset's validation images (Member 1): short side -> 144, center crop 144,
# then center crop 128. So a single photo is prepared exactly like the images the model was scored on.
# Both sizes come from the encoder's own training code (144 and 128), like the data pipeline's.
RESIZE_SIZE = CACHE_SIZE


def default_checkpoint(config: dict) -> Path:
    """<checkpoint_root>/<run_name>/best.pt, the best-on-validation model of the config's run.
    If that run folder has no best.pt, the config's committed `final_checkpoint` (only the final config has one)."""
    run = repo_path(config["output"]["checkpoint_root"]) / config["run_name"] / "best.pt"
    if not run.is_file() and config.get("final_checkpoint"):
        return repo_path(config["final_checkpoint"])
    return run


class ColorizationPredictor:
    """Colorize single photos with a trained model: photo -> gray input -> predicted colors."""

    def __init__(self, model: ColorizationUNet, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.prepare = T.Compose([base_transform(RESIZE_SIZE), T.CenterCrop(IMAGE_SIZE)])

    @classmethod
    def from_checkpoint(cls, checkpoint: Path, device: torch.device | str = "cpu") -> "ColorizationPredictor":
        """Rebuild the model from the config saved inside the run's checkpoint, then load its weights.
        The Task 1 encoder file is not needed: best.pt already holds the encoder's weights."""
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model_cfg = state["config"]["model"]
        model = build_colorization_model(model_cfg["encoder"], None, model_cfg["freeze_encoder"],
                                         model_cfg["decoder_last_channels"], device, pretrained=False)
        model.load_state_dict(state["model_state_dict"])
        return cls(model, device)

    @torch.no_grad()
    def colorize(self, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        """PIL image (color or gray) -> (gray input RGB, colorized RGB), each [3,128,128] in [0,1]."""
        rgb = self.prepare(image.convert("RGB")).float().div(255.0)   # uint8 -> float in [0,1]
        L, _ = rgb_to_lab(rgb.unsqueeze(0).to(self.device))          # keep only the lightness
        ab = self.model(L)                                            # the predicted colors
        return l_to_gray_rgb(L)[0].cpu(), lab_to_rgb(L, ab)[0].cpu()

    def colorize_file(self, image_path: Path, output_dir: Path) -> Path:
        """Save <name>_colorized.png: the gray input and the colorized result side by side."""
        with Image.open(image_path) as image:
            gray, colorized = self.colorize(image)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{Path(image_path).stem}_colorized.png"
        T.functional.to_pil_image(torch.cat([gray, colorized], dim=2)).save(path)
        return path


class ColorizationTask(Task):
    """Adapter between src/cli.py's train / evaluate / predict commands and the colorization code."""

    name = "colorization"

    def train(self, config, options):
        run(options.config, data_root=getattr(options, "data_root", None), smoke=options.smoke,
            resume=getattr(options, "resume", False), device=options.device, tracker_backend=options.tracker,
            epochs=getattr(options, "epochs", None))

    def evaluate(self, config, options):
        # The final TEST evaluation (once, for the model chosen on validation) + the Zhang benchmark.
        if getattr(options, "split", None) == "validation":
            raise ValueError("Colorization `evaluate` only scores the test split; validation is scored during training.")
        if not (options.smoke or getattr(options, "final", False)):
            raise PermissionError("Colorization `evaluate` scores the TEST split, for the final model only: add --final.")
        from src.evaluation.colorization_benchmark import run_test_evaluation
        run_test_evaluation(options.config, checkpoint=getattr(options, "checkpoint", None),
                            data_root=getattr(options, "data_root", None),
                            zhang_repo=getattr(options, "zhang_repo", None), smoke=options.smoke,
                            device=options.device, tracker_backend=options.tracker,
                            out_dir=getattr(options, "output_dir", None), again=getattr(options, "again", False))

    def predict(self, config, options):
        device = options.device or ("cuda" if torch.cuda.is_available() else "cpu")
        default_dir = "outputs/colorization/smoke/predictions" if options.smoke else "outputs/colorization/predictions"
        output_dir = Path(options.output_dir or repo_path(default_dir))   # smoke/ is git-ignored
        if options.smoke and options.image is None:
            # Pipeline check only: random weights on a random image (nothing to do with results).
            predictor = ColorizationPredictor(build_colorization_model(device=device), device)
            image_path = output_dir / "smoke_input.png"
            output_dir.mkdir(parents=True, exist_ok=True)
            T.functional.to_pil_image(torch.rand(3, 160, 200)).save(image_path)
        else:
            predictor = ColorizationPredictor.from_checkpoint(options.checkpoint or default_checkpoint(config), device)
            image_path = options.image
        print(f"Saved {predictor.colorize_file(Path(image_path), output_dir)}")


def main(argv=None) -> None:
    """Direct predict entry point (same as `python -m src.cli predict`)."""
    parser = argparse.ArgumentParser(description="Colorize one image with a trained colorization model.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--image", type=Path, help="the photo to colorize (color or gray)")
    parser.add_argument("--checkpoint", type=Path, help="default: <checkpoint_root>/<run_name>/best.pt")
    parser.add_argument("--output-dir", type=Path, help="default: outputs/colorization/predictions")
    parser.add_argument("--device", default=None)
    parser.add_argument("--smoke", action="store_true", help="random weights, random image: pipeline check")
    options = parser.parse_args(argv)
    if options.image is None and not options.smoke:
        parser.error("--image is required (or --smoke)")
    config = yaml.safe_load(options.config.read_text(encoding="utf-8"))
    ColorizationTask().predict(config, options)


if __name__ == "__main__":
    main()
