"""Milestone 2, Step 0: read-only check of the scratch ResNet checkpoint used as the shared encoder.

Reports what the .pth file holds, confirms it loads with strict=True into
src/models/scratch_resnet.py (after stripping "module." / "_orig_mod." prefixes), and prints the
feature-map shape after every stage for a 1 x 3 x 128 x 128 input so the decoder can be sized.
The checkpoint is never modified. The report is also written as JSON for HANDOFF.md.

    python scripts/inspect_encoder_checkpoint.py                    # outputs/baseline/*.pth
    python scripts/inspect_encoder_checkpoint.py --smoke            # random weights, shapes only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.scratch_resnet import EXPERIMENT_9_STEM_STRIDE, ScratchResNet  # noqa: E402
from src.training.train_scratch_resnet import (  # noqa: E402
    CACHE_SIZE, DEFAULT_MEAN, DEFAULT_STD, IMAGE_SIZE, NUM_CLASSES,
)

PREFIXES = ("module.", "_orig_mod.")


def strip_prefixes(state_dict: dict) -> tuple[dict, list[str]]:
    """Remove DataParallel ("module.") and torch.compile ("_orig_mod.") key prefixes."""
    found, cleaned = set(), {}
    for key, value in state_dict.items():
        changed = True
        while changed:
            changed = False
            for prefix in PREFIXES:
                if key.startswith(prefix):
                    key, changed = key[len(prefix):], True
                    found.add(prefix)
        cleaned[key] = value
    return cleaned, sorted(found)


def describe(checkpoint) -> dict:
    """What kind of object the file holds, without assuming a format."""
    if isinstance(checkpoint, torch.nn.Module):
        return {"format": "full nn.Module", "class": type(checkpoint).__name__}
    if not isinstance(checkpoint, dict):
        return {"format": f"unexpected type {type(checkpoint).__name__}"}
    if "model_state_dict" in checkpoint or "state_dict" in checkpoint:
        fmt = "dict with a state_dict inside"
    elif all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        fmt = "bare state_dict"
    else:
        fmt = "dict"
    info = {"format": fmt, "top_level_keys": list(checkpoint)}
    for key, value in checkpoint.items():
        if not isinstance(value, (dict, torch.Tensor)):
            info[key] = value
    if isinstance(checkpoint.get("config"), dict):
        info["config"] = checkpoint["config"]
    return info


def state_dict_of(checkpoint) -> dict:
    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint.state_dict()
    for key in ("model_state_dict", "state_dict"):
        if key in checkpoint:
            return checkpoint[key]
    return checkpoint


def stage_shapes(model: ScratchResNet, size: int) -> dict[str, list[int]]:
    """Feature-map shape (C, H, W) after the stem and each of the four stages."""
    shapes = {}
    with torch.no_grad():
        x = model.stem(torch.zeros(1, 3, size, size))
        shapes["stem"] = list(x.shape[1:])
        for index, layer in enumerate(model.layers):
            x = layer(x)
            shapes[f"layers[{index}]"] = list(x.shape[1:])
    return shapes


def inspect(path: Path | None, size: int) -> dict:
    report: dict = {"checkpoint": None if path is None else str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)}
    model = ScratchResNet(num_classes=NUM_CLASSES, stem_stride=EXPERIMENT_9_STEM_STRIDE)
    if path is not None:
        report["file_bytes"] = path.stat().st_size
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        report.update(describe(checkpoint))
        state_dict, prefixes = strip_prefixes(state_dict_of(checkpoint))
        report["state_dict_entries"] = len(state_dict)
        report["prefixes_stripped"] = prefixes
        report["fc_weight_shape"] = list(state_dict["fc.weight"].shape) if "fc.weight" in state_dict else None
        try:
            model.load_state_dict(state_dict, strict=True)
            report["strict_load"] = "OK"
        except RuntimeError as error:
            report["strict_load"] = f"FAILED: {error}"
            return report
    model.eval()
    report["num_parameters"] = sum(p.numel() for p in model.parameters())
    report["encoder_parameters_without_fc"] = sum(
        p.numel() for name, p in model.named_parameters() if not name.startswith("fc."))
    # No config is stored in the Experiment 9 checkpoint, so input size and normalization come
    # from the training script that produced it (src/training/train_scratch_resnet.py).
    report["training_input"] = {
        "size": IMAGE_SIZE, "resize_then_center_crop_from": CACHE_SIZE,
        "channels": "RGB, 3", "mean": DEFAULT_MEAN, "std": DEFAULT_STD,
        "normalization_source": "train-split RGB statistics (configs/eda.yaml)",
        "stem_stride": EXPERIMENT_9_STEM_STRIDE,
    }
    report["stage_shapes_CxHxW"] = {f"input {size}x{size}": stage_shapes(model, size)}
    if size != IMAGE_SIZE:
        report["stage_shapes_CxHxW"][f"input {IMAGE_SIZE}x{IMAGE_SIZE}"] = stage_shapes(model, IMAGE_SIZE)
    with torch.no_grad():
        logits = model(torch.zeros(2, 3, size, size))
    report["output_shape"] = list(logits.shape)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "outputs" / "baseline")
    parser.add_argument("--size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "colorization" / "encoder_check.json")
    parser.add_argument("--smoke", action="store_true", help="random weights; only check shapes")
    args = parser.parse_args()

    if args.smoke:
        reports = [inspect(None, args.size)]
    else:
        paths = sorted(args.checkpoint_dir.glob("*.pth"))
        if not paths:
            raise SystemExit(f"No .pth file in {args.checkpoint_dir}")
        for path in paths:
            with path.open("rb") as handle:
                if handle.read(40).startswith(b"version https://git-lfs"):
                    raise SystemExit(f"{path} is a Git LFS pointer, not the weights. Run `git lfs pull`.")
        reports = [inspect(path, args.size) for path in paths]

    text = json.dumps(reports, indent=2, default=str)
    print(text)
    failed = [r["checkpoint"] for r in reports if str(r.get("strict_load", "OK")).startswith("FAILED")]
    if failed:
        print(f"\nSTOP: {failed} do not match ScratchResNet; this may be the old basic CNN.")
        raise SystemExit(1)
    if not args.smoke:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"\nAll checkpoints load with strict=True. Report saved to {args.output}")


if __name__ == "__main__":
    main()
