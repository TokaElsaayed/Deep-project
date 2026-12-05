"""STUB colorization model, NOT Member 2's model.

It follows the agreed model interface, forward(L) -> ab with the same shape and [-1, 1] scale, and
always predicts ab = 0, i.e. it returns the gray image. It exists so the metrics, the grayscale
baseline and the figures can be built and tested before the real U-Net exists. Replace it with
Member 2's model wherever a `model` is passed; nothing else needs to change.
"""
from __future__ import annotations

import torch
from torch import nn


class GrayscaleStub(nn.Module):
    """forward(L [B,1,H,W] in [-1,1]) -> ab [B,2,H,W] of zeros (no color)."""

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        if L.dim() != 4 or L.shape[1] != 1:
            raise ValueError(f"Expected L of shape [B,1,H,W], got {tuple(L.shape)}")
        return L.new_zeros(L.shape[0], 2, *L.shape[2:])
