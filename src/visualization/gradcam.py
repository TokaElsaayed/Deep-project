"""Grad-CAM (Selvaraju et al., 2017), implemented with plain PyTorch hooks.

Grad-CAM explains one prediction of a CNN. For a chosen class c and a convolutional
layer with feature maps A_k (k = channel):

    alpha_k = mean over (i, j) of  d y_c / d A_k[i, j]     (how much channel k matters for c)
    L_c     = ReLU( sum_k alpha_k * A_k )                   (where the important channels fire)

y_c is the class score before softmax. ReLU keeps only regions that raise the score for c.
The map has the layer's resolution (e.g. 8x8) and is upsampled to the input size.

This module only computes heatmaps. Model loading, example selection and plotting live in
gradcam_targets.py, gradcam_report.py and gradcam_figures.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class GradCAMResult:
    heatmap: np.ndarray             # H x W float32 in [0, 1], same size as the input image
    class_index: int                # class the heatmap explains
    class_probability: float        # softmax probability of that class
    predicted_index: int            # model's top-1 class for this image
    predicted_probability: float
    raw_map_size: tuple[int, int]   # resolution of the target layer, before upsampling


class GradCAM:
    """Grad-CAM for one model and one target layer.

    Usage:
        with GradCAM(model, model.layers[-1]) as cam:
            result = cam(image_tensor)              # explains the predicted class
            result = cam(image_tensor, class_index=17)

    Design choices (see docs and tests/test_gradcam.py):
    - The gradient is captured with a hook on the layer's *output tensor*, not with
      register_full_backward_hook. Full backward hooks are unreliable when the module
      ends in an in-place ReLU, which the scratch ResNet and torchvision ResNets use.
    - The input is set to require gradients, so a gradient path exists even when every
      weight is frozen (EfficientNet-B3 was trained as a frozen feature extractor).
    - The forward/backward pass runs in eval mode and float32 without autocast, so the
      explanation belongs to the same deterministic prediction that was evaluated and
      small gradients are not rounded away in half precision.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._save_activations)

    def _save_activations(self, _module, _inputs, output) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"Target layer must output a tensor, got {type(output).__name__}.")
        if output.dim() != 4:
            raise ValueError(f"Target layer must output N x C x H x W feature maps, got shape {tuple(output.shape)}.")
        self._activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradients)

    def _save_gradients(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def __call__(self, image: torch.Tensor, class_index: int | None = None) -> GradCAMResult:
        if self._handle is None:
            raise RuntimeError("This GradCAM was closed; create a new one.")
        if image.dim() == 3:
            image = image.unsqueeze(0)
        if image.dim() != 4 or image.shape[0] != 1:
            raise ValueError(f"Expected one image (C x H x W or 1 x C x H x W), got shape {tuple(image.shape)}.")

        device = next(self.model.parameters()).device
        x = image.detach().to(device=device, dtype=torch.float32).requires_grad_(True)
        was_training = self.model.training
        self.model.eval()
        self._activations = self._gradients = None
        try:
            with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
                logits = self.model(x)
                if logits.dim() != 2 or logits.shape[0] != 1:
                    raise ValueError(f"Model must return 1 x num_classes logits, got {tuple(logits.shape)}.")
                probabilities = logits.detach().float().softmax(dim=1)[0]
                predicted = int(probabilities.argmax())
                target = predicted if class_index is None else int(class_index)
                if not 0 <= target < logits.shape[1]:
                    raise ValueError(f"class_index {target} is outside 0..{logits.shape[1] - 1}.")
                self.model.zero_grad(set_to_none=True)
                logits[0, target].backward()

            if self._activations is None:
                raise RuntimeError("The target layer was not used in the forward pass.")
            if self._gradients is None:
                raise RuntimeError("No gradient reached the target layer.")
            activations = self._activations.detach()[0]       # C x h x w
            gradients = self._gradients.detach()[0]           # C x h x w
            weights = gradients.mean(dim=(1, 2))               # alpha_k
            cam = torch.relu(torch.einsum("c,chw->hw", weights, activations))
            raw_size = (int(cam.shape[0]), int(cam.shape[1]))
            cam = F.interpolate(cam[None, None], size=tuple(x.shape[-2:]), mode="bilinear", align_corners=False)[0, 0]
            peak = float(cam.max())
            cam = cam / peak if peak > 0 else torch.zeros_like(cam)
            return GradCAMResult(
                heatmap=cam.clamp(0, 1).cpu().numpy().astype(np.float32),
                class_index=target,
                class_probability=float(probabilities[target]),
                predicted_index=predicted,
                predicted_probability=float(probabilities[predicted]),
                raw_map_size=raw_size,
            )
        finally:
            self.model.zero_grad(set_to_none=True)
            self.model.train(was_training)
            self._activations = self._gradients = None

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
