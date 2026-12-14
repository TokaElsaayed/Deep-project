"""freeze(): the one way to freeze an encoder, shared by colorization and captioning."""
from __future__ import annotations

from torch import nn


def freeze(module: nn.Module) -> nn.Module:
    """requires_grad=False on every weight and eval() mode (team contract).

    Both are needed: BatchNorm's running statistics are not weights, so only eval() stops them from changing.
    The owner's train() must keep the module in eval() mode afterwards.
    """
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module.eval()
