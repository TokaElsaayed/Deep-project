"""One place to load any trained CUB classifier together with the exact evaluation preprocessing
that produced its reported test accuracy. Used by prediction, Grad-CAM and the CLI.

- scratch_resnet:  load_checkpoint() (records/forces stem stride 2) +
                   Resize(144) -> CenterCrop(144) -> CenterCrop(128) -> training-set normalization
- efficientnet_b3 / resnet50: create_transfer_model() + the pretrained weights' evaluation transform
  (the same object load_transfer_splits() uses for validation and test)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T

from src.models.transfer_learning import create_transfer_model
from src.training.train_scratch_resnet import (
    CACHE_SIZE,
    DEFAULT_MEAN,
    DEFAULT_STD,
    EXPERIMENT_9_STEM_STRIDE,
    NUM_CLASSES,
    ScratchResNet,
    load_checkpoint,
    make_transforms,
)

ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES_FILE = ROOT / "configs" / "cub_class_names.json"

SCRATCH = "scratch_resnet"
TRANSFER_MODELS = ("efficientnet_b3", "resnet50")
SUPPORTED_MODELS = (SCRATCH, *TRANSFER_MODELS)


@dataclass
class LoadedClassifier:
    name: str
    model: nn.Module                                    # in eval mode, on the requested device
    preprocess: Callable[[Image.Image], torch.Tensor]   # PIL RGB -> normalized C x H x W tensor
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    checkpoint: Path | None


def class_names(path: Path = CLASS_NAMES_FILE) -> list[str]:
    names = json.loads(Path(path).read_text(encoding="utf-8"))["names"]
    if len(names) != NUM_CLASSES:
        raise ValueError(f"{path} has {len(names)} class names, expected {NUM_CLASSES}.")
    return names


def is_lfs_pointer(path: Path) -> bool:
    """A clone without Git LFS leaves a small text file starting with this line instead of the weights."""
    with Path(path).open("rb") as handle:
        return handle.read(40).startswith(b"version https://git-lfs")


def check_checkpoint(path: Path | None, name: str) -> Path:
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint for {name} not found: {path}.")
    if is_lfs_pointer(Path(path)):
        raise FileNotFoundError(
            f"{path} is a Git LFS pointer ({Path(path).stat().st_size} bytes), not the checkpoint. "
            "Run `git lfs install && git lfs pull` in the repository, then check the file size."
        )
    return Path(path)


def scratch_preprocess() -> Callable[[Image.Image], torch.Tensor]:
    # Same steps as build_test_loader(): cache resize to 144, then the evaluation transform.
    _, eval_transform = make_transforms()
    return T.Compose([T.Resize(CACHE_SIZE), T.CenterCrop(CACHE_SIZE), eval_transform])


def load_classifier(name: str, checkpoint: Path | None, device: torch.device,
                    random_weights: bool = False) -> LoadedClassifier:
    """random_weights=True skips the checkpoint (only for --smoke runs and tests)."""
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model {name!r}; choose from {SUPPORTED_MODELS}.")
    if not random_weights:
        checkpoint = check_checkpoint(checkpoint, name)

    if name == SCRATCH:
        if random_weights:
            model = ScratchResNet(num_classes=NUM_CLASSES, stem_stride=EXPERIMENT_9_STEM_STRIDE)
        else:
            model, _ = load_checkpoint(Path(checkpoint), torch.device("cpu"))
        preprocess, mean, std = scratch_preprocess(), tuple(DEFAULT_MEAN), tuple(DEFAULT_STD)
    else:
        model, weights = create_transfer_model(name, NUM_CLASSES, pretrained=False)
        if not random_weights:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if saved.get("model") != name:
                raise ValueError(f"{checkpoint} holds a {saved.get('model')!r} model, not {name!r}.")
            model.load_state_dict(saved["model_state_dict"], strict=True)
        preprocess = weights.transforms()
        mean, std = tuple(preprocess.mean), tuple(preprocess.std)

    return LoadedClassifier(name=name, model=model.to(device).eval(), preprocess=preprocess,
                            mean=mean, std=std, checkpoint=None if random_weights else Path(checkpoint))
