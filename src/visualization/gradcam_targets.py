"""Model adapters for Grad-CAM: load a trained model, pick its target layer, and give the exact
evaluation preprocessing that produced its reported test accuracy.

Each adapter reuses the project's own loading code, so Grad-CAM sees the same network and the
same input as evaluation (the 22.6% bug came from a model/evaluation mismatch):
- scratch_resnet:  load_checkpoint() + Resize(144) -> CenterCrop(144) -> CenterCrop(128) -> training-set normalization
- efficientnet_b3 / resnet50: create_transfer_model() + the pretrained weights' own evaluation transform
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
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

SCRATCH = "scratch_resnet"
TRANSFER_MODELS = ("efficientnet_b3", "resnet50")
SUPPORTED_MODELS = (SCRATCH, *TRANSFER_MODELS)

# Last convolutional stage of each network: the last layer that still has a spatial map,
# and the one with the most class-specific features.
TARGET_LAYERS = {
    SCRATCH: "layers[-1]",          # 512 x 8 x 8 at 128 px
    "efficientnet_b3": "features[-1]",  # 1536 x 10 x 10 at 300 px
    "resnet50": "layer4",           # 2048 x 7 x 7 at 224 px
}


@dataclass
class GradCAMTarget:
    name: str
    model: nn.Module
    target_layer: nn.Module
    layer_name: str
    preprocess: Callable[[Image.Image], torch.Tensor]   # PIL RGB -> normalized C x H x W tensor
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    def display(self, tensor: torch.Tensor) -> np.ndarray:
        """Undo normalization: the exact crop the model saw, as H x W x 3 floats in [0, 1].
        Using the model's own input guarantees the heatmap lines up with the picture."""
        mean = torch.tensor(self.mean).view(3, 1, 1)
        std = torch.tensor(self.std).view(3, 1, 1)
        image = (tensor.detach().cpu().float() * std + mean).clamp(0, 1)
        return image.permute(1, 2, 0).numpy()


def target_layer_for(name: str, model: nn.Module) -> nn.Module:
    if name == SCRATCH:
        return model.layers[-1]
    if name == "efficientnet_b3":
        return model.features[-1]
    if name == "resnet50":
        return model.layer4
    raise ValueError(f"Unsupported model {name!r}; choose from {SUPPORTED_MODELS}.")


def scratch_preprocess() -> Callable[[Image.Image], torch.Tensor]:
    # Same steps as build_test_loader(): cache resize to 144, then the evaluation transform.
    _, eval_transform = make_transforms()
    return T.Compose([T.Resize(CACHE_SIZE), T.CenterCrop(CACHE_SIZE), eval_transform])


def is_lfs_pointer(path: Path) -> bool:
    """A clone without Git LFS leaves a small text file starting with this line instead of the weights."""
    with path.open("rb") as handle:
        return handle.read(40).startswith(b"version https://git-lfs")


def load_target(name: str, checkpoint: Path | None, device: torch.device, random_weights: bool = False) -> GradCAMTarget:
    """Load a model for Grad-CAM. random_weights=True skips the checkpoint (only for --smoke and tests)."""
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model {name!r}; choose from {SUPPORTED_MODELS}.")
    if not random_weights:
        if checkpoint is None or not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Checkpoint for {name} not found: {checkpoint}.")
        if is_lfs_pointer(Path(checkpoint)):
            raise FileNotFoundError(
                f"{checkpoint} is a Git LFS pointer ({Path(checkpoint).stat().st_size} bytes), not the checkpoint. "
                "Run `git lfs install && git lfs pull` in the repository, then check the file size."
            )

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
        preprocess = weights.transforms()   # identical to the evaluation transform in load_transfer_splits()
        mean, std = tuple(preprocess.mean), tuple(preprocess.std)

    model = model.to(device).eval()
    return GradCAMTarget(
        name=name,
        model=model,
        target_layer=target_layer_for(name, model),
        layer_name=TARGET_LAYERS[name],
        preprocess=preprocess,
        mean=mean,
        std=std,
    )
