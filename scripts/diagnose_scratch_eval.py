"""Find out why the Experiment 9 checkpoint scores 22.6% in one script and 56.04% in another.

The committed checkpoint (outputs/baseline/best.pth, epoch 91) stores the validation
accuracy it reached during training (53.39%). This script evaluates the checkpoint under
several evaluation variants and reports which variant reproduces that number.

Variants:
    stem stride      1 (current src/models/scratch_resnet.py) or 2 (original notebook)
    preprocessing    exp9_center_crop: Resize(144) -> CenterCrop(144) -> CenterCrop(128)
                     resize_to_128:    Resize(144) -> CenterCrop(144) -> Resize(128x128)
    normalization    train_stats (configs/eda.yaml) or imagenet
    mixed precision  on / off (only on CUDA)

The stride is changed after loading the weights. A stride has no parameters, so the same
weights run either way; that is also why strict=True loading cannot detect a mismatch.

Validation is the default split, so the cause is found without looking at test data.
`--split test` runs only the stride check with the Experiment 9 pipeline, to confirm the
two reported test numbers (22.6% and 56.04%) once the cause is known.

Run from the repository root:
    python scripts/diagnose_scratch_eval.py --smoke            # 64 images, CPU is fine
    python scripts/diagnose_scratch_eval.py                    # validation, full grid
    python scripts/diagnose_scratch_eval.py --split test       # test, stride 1 vs 2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from models.scratch_resnet import ScratchResNet  # noqa: E402
from training.train_scratch_resnet import (  # noqa: E402
    CACHE_SIZE, DEFAULT_MEAN, DEFAULT_STD, IMAGE_SIZE, NUM_CLASSES,
    load_hf_split, load_splits, to_pil,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
REPORTED_TEST_ACCURACY = 0.5604          # outputs/baseline/README.md
VISUALIZATION_TEST_ACCURACY = 0.2262685536762168  # outputs/scratch_resnet_visualizations/evaluation_summary.json

PREPROCESSING = {
    "exp9_center_crop": T.CenterCrop(IMAGE_SIZE),
    "resize_to_128": T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
}
NORMALIZATION = {
    "train_stats": (DEFAULT_MEAN, DEFAULT_STD),
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
}
SOURCES = {  # partition in splits.csv -> (Hugging Face dataset, split)
    "validation": ("Multimodal-Fatima/CUB_train", "train"),
    "test": ("Multimodal-Fatima/CUB_test", "test"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/baseline/best.pth")
    parser.add_argument("--split-csv", type=Path, default=ROOT / "outputs/eda/splits.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/diagnostics")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--tolerance", type=float, default=0.002,
                        help="Accuracy difference still counted as a match (0.002 = 0.2 points).")
    parser.add_argument("--smoke", action="store_true", help="Use only 64 images to check that the script runs.")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def cache_images(split: str, split_csv: Path, limit: int | None) -> tuple[list, torch.Tensor, int]:
    """Load the split once at 144x144 (as Experiment 9 did) and check CSV labels against the source."""
    train_rows, val_rows, test_rows = load_splits(split_csv)
    rows = val_rows if split == "validation" else test_rows
    if limit is not None:
        rows = rows.head(limit)
    dataset_id, hf_split = SOURCES[split]
    source = load_hf_split(dataset_id, hf_split)
    resize = T.Compose([T.Resize(CACHE_SIZE), T.CenterCrop(CACHE_SIZE)])
    images, labels, label_mismatches = [], [], 0
    for _, row in tqdm(rows.iterrows(), total=len(rows), desc=f"Caching {split} images"):
        record = source[int(row["index"])]
        if int(record["label"]) != int(row["label"]):
            label_mismatches += 1
        images.append(resize(to_pil(record["image"])))
        labels.append(int(row["label"]))
    return images, torch.tensor(labels), label_mismatches


def to_tensor_batch(images: list, preprocessing: str, normalization: str) -> torch.Tensor:
    mean, std = NORMALIZATION[normalization]
    transform = T.Compose([PREPROCESSING[preprocessing], T.ToTensor(), T.Normalize(mean, std)])
    return torch.stack([transform(image) for image in images])


def load_checkpoint(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"Unexpected checkpoint format: {path}")
    return checkpoint


def build_model(state_dict: dict, stem_stride: int, device: torch.device) -> nn.Module:
    model = ScratchResNet(num_classes=NUM_CLASSES)
    model.load_state_dict(state_dict, strict=True)
    stem_conv = model.stem[0]
    if not isinstance(stem_conv, nn.Conv2d):
        raise TypeError("Expected model.stem[0] to be the stem convolution.")
    stem_conv.stride = (stem_stride, stem_stride)
    return model.to(device).eval()


@torch.no_grad()
def score(model: nn.Module, inputs: torch.Tensor, labels: torch.Tensor, device: torch.device,
          amp: bool, batch_size: int) -> dict[str, float]:
    correct, loss_sum, confidence_sum = 0, 0.0, 0.0
    for start in range(0, len(labels), batch_size):
        x = inputs[start:start + batch_size].to(device, non_blocking=True)
        y = labels[start:start + batch_size].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
        logits = logits.float()
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        confidence_sum += logits.softmax(1).max(1).values.sum().item()
    count = len(labels)
    return {"accuracy": correct / count, "correct": correct, "images": count,
            "loss": loss_sum / count, "mean_confidence": confidence_sum / count}


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint)
    stored_val = checkpoint.get("best_val_accuracy")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint} | epoch {checkpoint.get('epoch')} | stored val acc {stored_val}")

    if args.split == "validation":
        target = float(stored_val) if stored_val is not None else None
        target_name = "checkpoint best_val_accuracy"
        preprocessing_options = list(PREPROCESSING)
        normalization_options = list(NORMALIZATION)
    else:
        # Test is not used to search for the cause: only the stride is varied here.
        target = REPORTED_TEST_ACCURACY
        target_name = "reported test accuracy (README)"
        preprocessing_options = ["exp9_center_crop"]
        normalization_options = ["train_stats"]
    amp_options = [True, False] if device.type == "cuda" else [False]

    images, labels, label_mismatches = cache_images(args.split, args.split_csv, 64 if args.smoke else None)
    print(f"{args.split}: {len(labels)} images | CSV labels that differ from the dataset: {label_mismatches}")

    rows = []
    for preprocessing in preprocessing_options:
        for normalization in normalization_options:
            inputs = to_tensor_batch(images, preprocessing, normalization)
            for stem_stride in (1, 2):
                model = build_model(checkpoint["model_state_dict"], stem_stride, device)
                for amp in amp_options:
                    start = time.perf_counter()
                    result = score(model, inputs, labels, device, amp, args.batch_size)
                    rows.append({
                        "split": args.split,
                        "stem_stride": stem_stride,
                        "preprocessing": preprocessing,
                        "normalization": normalization,
                        "amp": amp,
                        **result,
                        "target": target,
                        "difference": None if target is None else result["accuracy"] - target,
                        "matches_target": None if target is None or args.smoke
                        else abs(result["accuracy"] - target) <= args.tolerance,
                        "same_as_train_script_eval": stem_stride == 1 and preprocessing == "exp9_center_crop"
                        and normalization == "train_stats" and amp == (device.type == "cuda"),
                        "same_as_visualize_script": stem_stride == 1 and preprocessing == "exp9_center_crop"
                        and normalization == "train_stats" and not amp,
                        "seconds": round(time.perf_counter() - start, 1),
                    })
                    print(f"  stride={stem_stride} {preprocessing:17s} {normalization:11s} amp={amp!s:5s} "
                          f"acc={result['accuracy'] * 100:6.2f}% conf={result['mean_confidence']:.3f}")
                del model
            del inputs

    table = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    out_path = args.output_dir / f"scratch_eval_{args.split}{suffix}.csv"
    table.to_csv(out_path, index=False)

    print("\nResults (sorted by accuracy):")
    shown = ["stem_stride", "preprocessing", "normalization", "amp", "correct", "images",
             "accuracy", "mean_confidence", "matches_target"]
    print(table.sort_values("accuracy", ascending=False)[shown].to_string(index=False))
    print(f"\nTarget: {target_name} = {target}")
    if args.split == "test":
        print(f"Visualization script reported {VISUALIZATION_TEST_ACCURACY:.4f} for the same checkpoint.")
    if args.smoke:
        print("Smoke run: accuracies on 64 images are not meaningful; no verdict.")
    elif target is not None:
        matches = table[table["matches_target"]]
        if matches.empty:
            print(f"VERDICT: no variant reproduces the target within ±{args.tolerance * 100:.1f} points. "
                  "The cause is something this script does not vary; report this.")
        else:
            strides = sorted(int(s) for s in matches["stem_stride"].unique())
            print(f"VERDICT: {len(matches)} variant(s) match the target; their stem stride(s): {strides}.")
            if strides == [2]:
                print("Only stride 2 reproduces the stored result: the checkpoint was trained with a stride-2 "
                      "stem, and src/models/scratch_resnet.py (stride 1) does not match it.")
            elif strides == [1]:
                print("Only stride 1 reproduces the stored result: the stem stride is NOT the cause.")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
