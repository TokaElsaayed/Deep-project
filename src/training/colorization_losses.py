"""Losses for Task 2.1 colorization (Member 2). Chosen by name in the config:

    loss:
      name: l1

Every loss has the same call: loss_fn(pred_ab, true_ab, L) -> scalar tensor.
    pred_ab, true_ab: [B,2,H,W] in [-1,1] (the model's output and the dataset's target)
    L:                [B,1,H,W] in [-1,1] (not used by L1; a perceptual loss needs it to rebuild RGB)
Because the call never changes, the training loop does not change when the loss does
(the modularity rule, Spec 5.2). To add a loss: write a class with this forward() and add it to LOSSES.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class L1ColorLoss(nn.Module):
    """Mean absolute error between predicted and true ab, over all pixels and both channels.

    Why L1 and not L2 (MSE) for the baseline: when a pixel could be several colors (a bird can be
    red or blue), L2 is minimized by their AVERAGE, which is grayish. L1 is minimized by the median,
    which is less washed out. Both still drift towards dull, brownish colors (handoff, section 6),
    which is what the later perceptual/GAN experiment tries to fix.
    """

    def forward(self, pred_ab: torch.Tensor, true_ab: torch.Tensor, L: torch.Tensor | None = None) -> torch.Tensor:
        return F.l1_loss(pred_ab.float(), true_ab.float())


# name in the config -> loss class. Later experiments add e.g. "l1_perceptual" here.
LOSSES = {"l1": L1ColorLoss}


def build_loss(loss_cfg: dict) -> nn.Module:
    """{'name': 'l1', ...other options} -> the loss module. Other options go to its constructor."""
    options = dict(loss_cfg)
    name = options.pop("name")
    if name not in LOSSES:
        raise ValueError(f"Unknown loss {name!r}; available: {sorted(LOSSES)}")
    return LOSSES[name](**options)
