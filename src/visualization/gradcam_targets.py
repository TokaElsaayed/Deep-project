"""Grad-CAM adapters: a loaded classifier (src/models/registry.py) plus the layer Grad-CAM hooks.

Loading goes through the same registry as prediction and evaluation, so Grad-CAM sees the same
network and the same input as the reported test accuracy (the 22.6% bug came from a mismatch).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.models.registry import (  # noqa: F401  (re-exported for callers and tests)
    SCRATCH,
    SUPPORTED_MODELS,
    TRANSFER_MODELS,
    is_lfs_pointer,
    load_classifier,
)

# Last convolutional stage of each network: the last layer that still has a spatial map,
# and the one with the most class-specific features.
TARGET_LAYERS = {
    SCRATCH: "layers[-1]",              # 512 x 8 x 8 at 128 px
    "efficientnet_b3": "features[-1]",  # 1536 x 10 x 10 at 300 px
    "resnet50": "layer4",               # 2048 x 7 x 7 at 224 px
}


@dataclass
class GradCAMTarget:
    name: str
    model: nn.Module
    target_layer: nn.Module
    layer_name: str
    preprocess: Callable[[Image.Image], torch.Tensor]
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


def load_target(name: str, checkpoint: Path | None, device: torch.device, random_weights: bool = False) -> GradCAMTarget:
    """Load a model for Grad-CAM. random_weights=True skips the checkpoint (only for --smoke and tests)."""
    loaded = load_classifier(name, checkpoint, device, random_weights)
    return GradCAMTarget(
        name=name,
        model=loaded.model,
        target_layer=target_layer_for(name, loaded.model),
        layer_name=TARGET_LAYERS[name],
        preprocess=loaded.preprocess,
        mean=loaded.mean,
        std=loaded.std,
    )
