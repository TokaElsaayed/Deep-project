"""Losses for Task 2.1 colorization (Member 2). Chosen by name in the config:

    loss:
      name: l1                       # or: l1_perceptual (with perceptual_weight: ...)

Every loss has the same call: loss_fn(pred_ab, true_ab, L) -> scalar tensor.
    pred_ab, true_ab: [B,2,H,W] in [-1,1] (the model's output and the dataset's target)
    L:                [B,1,H,W] in [-1,1] (not used by L1; the perceptual loss needs it to rebuild RGB)
Because the call never changes, the training loop does not change when the loss does
(the modularity rule, Spec 5.2). To add a loss: write a class with this forward() and add it to LOSSES.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import VGG16_Weights, vgg16

from src.data.color import lab_to_rgb


class L1ColorLoss(nn.Module):
    """Mean absolute error between predicted and true ab, over all pixels and both channels.

    Why L1 and not L2 (MSE) for the baseline: when a pixel could be several colors (a bird can be
    red or blue), L2 is minimized by their AVERAGE, which is grayish. L1 is minimized by the median,
    which is less washed out. Both still drift towards dull, brownish colors (handoff, section 6),
    which is what the perceptual experiment tries to fix.
    """

    def forward(self, pred_ab: torch.Tensor, true_ab: torch.Tensor, L: torch.Tensor | None = None) -> torch.Tensor:
        return F.l1_loss(pred_ab.float(), true_ab.float())


# VGG-16 "features" indices of the ReLU outputs we compare: relu1_2, relu2_2, relu3_3
# (Johnson et al., 2016, use relu2_2 for content; early-to-middle layers describe colors and textures).
VGG_LAYERS = (3, 8, 15)


class VGGFeatures(nn.Module):
    """A FROZEN ImageNet VGG-16, cut after relu3_3: RGB in [0,1] -> list of feature maps.

    It is part of the loss, not of the model: it is never trained, never saved in our checkpoints,
    and the colorization model never sees it at prediction time.
    """

    def __init__(self, layers=VGG_LAYERS, pretrained: bool = True):
        super().__init__()
        weights = VGG16_Weights.IMAGENET1K_V1
        vgg = vgg16(weights=weights if pretrained else None).features[: max(layers) + 1]
        self.vgg = vgg.eval()
        for parameter in self.vgg.parameters():
            parameter.requires_grad = False   # gradients flow THROUGH vgg to the prediction, not into it
        self.layers = set(layers)
        mean, std = weights.transforms().mean, weights.transforms().std   # VGG's ImageNet normalization
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True) -> "VGGFeatures":
        super().train(mode)
        self.vgg.eval()   # always eval: frozen
        return self

    def forward(self, rgb: torch.Tensor) -> list[torch.Tensor]:
        x = (rgb - self.mean) / self.std
        features = []
        for index, layer in enumerate(self.vgg):
            x = layer(x)
            if index in self.layers:
                features.append(x)
        return features


class L1PerceptualLoss(nn.Module):
    """L1 on ab  +  perceptual_weight x (L1 between VGG-16 features of the predicted and true RGB).

    Why: L1 per pixel only asks "is each pixel's color close?", so averaging to brown is safe.
    The perceptual term compares what a pretrained network SEES in the two images (edges, textures,
    color patterns at several scales), which penalizes a flat, washed-out picture more.

    Both images are rebuilt with lab_to_rgb(L, ab) (kornia, differentiable), the same function the
    metrics use. The rebuild and VGG run in float32, even under mixed precision.
    """

    def __init__(self, perceptual_weight: float = 0.3, layers=VGG_LAYERS, pretrained: bool = True):
        super().__init__()
        self.perceptual_weight = perceptual_weight
        self.features = VGGFeatures(layers, pretrained)

    def perceptual(self, pred_ab: torch.Tensor, true_ab: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=L.device.type, enabled=False):
            pred_rgb = lab_to_rgb(L.float(), pred_ab.float(), backend="kornia")   # gradients flow here
            with torch.no_grad():                                                 # the target needs none
                true_features = self.features(lab_to_rgb(L.float(), true_ab.float(), backend="kornia"))
            pred_features = self.features(pred_rgb)
            # mean over the layers, so the weight does not depend on how many layers are used
            return sum(F.l1_loss(p, t) for p, t in zip(pred_features, true_features)) / len(pred_features)

    def forward(self, pred_ab: torch.Tensor, true_ab: torch.Tensor, L: torch.Tensor | None = None) -> torch.Tensor:
        if L is None:
            raise ValueError("L1PerceptualLoss needs L to rebuild the RGB images")
        l1 = F.l1_loss(pred_ab.float(), true_ab.float())
        return l1 + self.perceptual_weight * self.perceptual(pred_ab, true_ab, L)


# name in the config -> loss class.
LOSSES = {"l1": L1ColorLoss, "l1_perceptual": L1PerceptualLoss}


def build_loss(loss_cfg: dict) -> nn.Module:
    """{'name': 'l1', ...other options} -> the loss module. Other options go to its constructor."""
    options = dict(loss_cfg)
    name = options.pop("name")
    if name not in LOSSES:
        raise ValueError(f"Unknown loss {name!r}; available: {sorted(LOSSES)}")
    return LOSSES[name](**options)
