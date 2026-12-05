"""CIE Lab conversion for colorization (Milestone 2, Task 2.1).

The scaling lives here and nowhere else. The dataset, the model (Member 2), the metrics and the
benchmark all go through rgb_to_lab / lab_to_rgb, so every part of the pipeline agrees on what a
network value of, say, ab = 0.5 means.

Scaled ranges (what the dataset returns and what the model predicts):
    L  in [0, 100]          -> L_scaled  = L / 50 - 1     in [-1, 1]
    a, b in about [-110, 110] -> ab_scaled = ab / 110      in [-1, 1]

Why 110: the colors an sRGB image can contain span roughly a in [-86, 98] and b in [-108, 95]
(D65 white point). 110 is the smallest round number that covers both, so no real pixel is clipped
and the [-1, 1] range is used almost fully. (128, the full Lab definition range, would waste ~15%.)

Backend: kornia (batched, runs on GPU, differentiable). If kornia is not installed, scikit-image is
used on the CPU; both implement the standard sRGB -> XYZ (D65) -> Lab formulas, and a test checks
they agree.
"""
from __future__ import annotations

import torch

L_CENTER = 50.0       # L_scaled = (L - L_CENTER) / L_HALF_RANGE
L_HALF_RANGE = 50.0
AB_SCALE = 110.0      # ab_scaled = ab / AB_SCALE

try:
    import kornia.color as _kornia_color
    BACKEND = "kornia"
except ImportError:  # pragma: no cover - depends on the environment
    _kornia_color = None
    BACKEND = "skimage"

__all__ = ["L_CENTER", "L_HALF_RANGE", "AB_SCALE", "BACKEND",
           "rgb_to_lab", "lab_to_rgb", "l_to_gray_rgb"]


def _as_batch(tensor: torch.Tensor, channels: int, name: str) -> tuple[torch.Tensor, bool]:
    """Accept [C,H,W] or [B,C,H,W]; return a 4-D tensor and whether a batch dim was added."""
    if tensor.dim() == 3:
        tensor, added = tensor.unsqueeze(0), True
    elif tensor.dim() == 4:
        added = False
    else:
        raise ValueError(f"{name} must be [C,H,W] or [B,C,H,W], got shape {tuple(tensor.shape)}")
    if tensor.shape[1] != channels:
        raise ValueError(f"{name} must have {channels} channel(s), got shape {tuple(tensor.shape)}")
    return tensor, added


def _resolve(backend: str | None) -> str:
    backend = backend or BACKEND
    if backend == "kornia" and _kornia_color is None:
        raise ImportError("kornia is not installed; `pip install kornia` or use backend='skimage'.")
    if backend not in ("kornia", "skimage"):
        raise ValueError(f"Unknown backend {backend!r}")
    return backend


def _skimage_convert(images: torch.Tensor, to_lab: bool) -> torch.Tensor:
    from skimage import color as sk_color  # imported lazily: only needed without kornia

    array = images.detach().permute(0, 2, 3, 1).cpu().double().numpy()
    convert = sk_color.rgb2lab if to_lab else sk_color.lab2rgb
    out = torch.from_numpy(convert(array, channel_axis=-1))
    return out.permute(0, 3, 1, 2).to(device=images.device, dtype=torch.float32)


def rgb_to_lab(rgb: torch.Tensor, backend: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """sRGB in [0, 1], shape [3,H,W] or [B,3,H,W] -> (L [.,1,H,W], ab [.,2,H,W]), both in [-1, 1]."""
    images, added = _as_batch(rgb, 3, "rgb")
    # float32 always: Lab conversion in float16 (e.g. under autocast) loses visible precision.
    images = images.float().clamp(0.0, 1.0)
    if _resolve(backend) == "kornia":
        lab = _kornia_color.rgb_to_lab(images)
    else:
        lab = _skimage_convert(images, to_lab=True)
    L = ((lab[:, :1] - L_CENTER) / L_HALF_RANGE).clamp(-1.0, 1.0)
    # The clamp is a no-op for real sRGB input (|ab| < 110); it only guarantees the interface.
    ab = (lab[:, 1:] / AB_SCALE).clamp(-1.0, 1.0)
    if added:
        L, ab = L.squeeze(0), ab.squeeze(0)
    return L, ab


def lab_to_rgb(L: torch.Tensor, ab: torch.Tensor, backend: str | None = None) -> torch.Tensor:
    """Scaled L [.,1,H,W] and ab [.,2,H,W] in [-1, 1] -> sRGB in [0, 1], clipped.

    The ONLY way back to RGB for metrics, figures and the benchmark. Inputs outside [-1, 1]
    (a model can overshoot) are clamped first. Lab colors outside the sRGB gamut are clipped
    per channel, which is what any display would show.
    """
    L_batch, added = _as_batch(L, 1, "L")
    ab_batch, _ = _as_batch(ab, 2, "ab")
    if L_batch.shape[0] != ab_batch.shape[0] or L_batch.shape[2:] != ab_batch.shape[2:]:
        raise ValueError(f"L {tuple(L.shape)} and ab {tuple(ab.shape)} do not match")
    L_raw = L_batch.float().clamp(-1.0, 1.0) * L_HALF_RANGE + L_CENTER
    ab_raw = ab_batch.float().clamp(-1.0, 1.0) * AB_SCALE
    lab = torch.cat([L_raw, ab_raw], dim=1)
    if _resolve(backend) == "kornia":
        rgb = _kornia_color.lab_to_rgb(lab, clip=True)
    else:
        rgb = _skimage_convert(lab, to_lab=False)
    rgb = rgb.clamp(0.0, 1.0)
    return rgb.squeeze(0) if added else rgb


def l_to_gray_rgb(L: torch.Tensor, backend: str | None = None) -> torch.Tensor:
    """The gray image a colorization model sees, as 3-channel RGB in [0, 1] (ab = 0, so R = G = B).

    Use it for figures, for the grayscale baseline, and to feed the RGB-trained encoder
    (then apply the encoder's own mean/std).
    """
    return lab_to_rgb(L, torch.zeros_like(L).expand(*L.shape[:-3], 2, *L.shape[-2:]), backend)
