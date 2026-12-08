"""Frozen encoder features for captioning (Task 2.2, Member 3): extract ONCE, cache to disk.

    python -m src.data.caption_features                                   # scratch ResNet, 128, all splits
    python -m src.data.caption_features --input-size 224                  # the 128 vs 224 comparison
    python -m src.data.caption_features --encoder resnet50 --input-size 224   # PRETRAINED COMPARISON only

Output: <root>/features/<encoder_hash>_<input_size>/{train,validation,test}.pt, each a dict
    features      [N, C, h, w]  (float16)  the last feature map BEFORE global pooling
    image_ids     list of N str, the order of the rows (same IDs as the caption table / colorization)
    labels        [N] species labels (only used by the sanity check below)
    encoder, encoder_sha256, input_size, split, weights_fingerprint
Shapes: scratch ResNet 512 x 8 x 8 at 128 (stem stride 2 -> /16), 512 x 14 x 14 at 224;
        ResNet-50 (layer4) 2048 x 4 x 4 at 128, 2048 x 7 x 7 at 224.

Why cache: the encoder is frozen (Spec 6.2.2), so its output for an image never changes. Extracting
it once saves running the CNN on every epoch; only the decoder is trained. Augmentation is therefore
not used for captioning: a cached feature corresponds to one fixed (center-cropped) view.

Preprocessing = exactly the encoder's Task 1 evaluation pipeline (get_encoder_transform): short side
-> 144, center crop 144, center crop 128, train-split mean/std. For another input size the same
ratio is kept (224 -> resize 252).

Sanity check (team plan section 2): the scratch encoder's own head (avg-pool + fc) applied to the
cached features must give Task 1's 56.04% test accuracy. If it does not, the preprocessing or the
stem stride is wrong (the 22.6% bug), and the features must not be used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.data.caption_source import (DEFAULT_CONFIG, PARTITIONS, load_config, load_sources, partition_name,
                                     read_splits)
from src.data.eda import _image_object
from src.models.scratch_resnet import EXPERIMENT_9_STEM_STRIDE
from src.training.train_scratch_resnet import CACHE_SIZE, DEFAULT_MEAN, DEFAULT_STD, IMAGE_SIZE, load_checkpoint

ENCODERS = ("scratch_resnet", "resnet50")
ACCURACY_TOLERANCE = 0.001   # default if the config has no encoder.accuracy_tolerance (0.1 points)


# ----------------------------------------------------------------------------- hashes
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weights_fingerprint(module: nn.Module) -> str:
    """SHA-256 of every parameter and buffer: equal before and after training <=> the encoder is frozen."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


# ----------------------------------------------------------------------------- encoders
def _to_rgb(image):
    return image.convert("RGB")      # a module-level function (not a lambda) so DataLoader workers can pickle it


def get_encoder_transform(input_size: int = IMAGE_SIZE, mean=DEFAULT_MEAN, std=DEFAULT_STD) -> T.Compose:
    """PIL image -> normalized [3, S, S]: Task 1's evaluation pipeline (144 -> 128) scaled to `input_size`."""
    resize = round(input_size * CACHE_SIZE / IMAGE_SIZE)
    return T.Compose([T.Lambda(_to_rgb), T.Resize(resize), T.CenterCrop(resize),
                      T.CenterCrop(input_size), T.ToTensor(), T.Normalize(mean=list(mean), std=list(std))])


class FrozenEncoder(nn.Module):
    """A feature extractor that is always frozen: no gradients, BatchNorm always in eval mode.

    forward(images [B,3,S,S]) -> the last feature map [B, C, h, w] (mode="spatial" of the team contract).
    `head` (optional) maps pooled features to class logits; it is only used for the sanity check.
    """

    def __init__(self, body: nn.Module, channels: int, mean, std, name: str, sha256: str,
                 head: nn.Module | None = None):
        super().__init__()
        self.body, self.head = body, head
        self.channels, self.mean, self.std, self.name, self.sha256 = channels, list(mean), list(std), name, sha256
        freeze(self)

    def train(self, mode: bool = True) -> "FrozenEncoder":
        return super().train(False)          # BatchNorm statistics can never be updated

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.body(images)

    @torch.no_grad()
    def classify(self, features: torch.Tensor) -> torch.Tensor:
        if self.head is None:
            raise ValueError(f"{self.name} has no classification head to check.")
        return self.head(features.float().mean(dim=(2, 3)))


def freeze(module: nn.Module) -> nn.Module:
    """requires_grad=False on every weight and eval() mode (team contract)."""
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module.eval()


def load_scratch_encoder(checkpoint: Path, device: torch.device | str = "cpu") -> FrozenEncoder:
    """The Task 1 scratch ResNet without pool/dropout/fc: stem + 4 stages -> 512 x S/16 x S/16."""
    classifier, _ = load_checkpoint(Path(checkpoint), torch.device(device))
    stride = classifier.stem[0].stride
    if stride != (EXPERIMENT_9_STEM_STRIDE, EXPERIMENT_9_STEM_STRIDE):   # the 22.6% bug guard
        raise ValueError(f"The encoder's stem stride must be {EXPERIMENT_9_STEM_STRIDE}, got {stride}")
    body = nn.Sequential(classifier.stem, *classifier.layers)
    return FrozenEncoder(body, 512, DEFAULT_MEAN, DEFAULT_STD, "scratch_resnet", file_sha256(checkpoint),
                         head=classifier.fc).to(device)


def load_resnet50_encoder(device: torch.device | str = "cpu") -> FrozenEncoder:
    """ImageNet ResNet-50 up to layer4 (2048 channels). PRETRAINED COMPARISON ONLY (team plan section 7)."""
    from torchvision.models import ResNet50_Weights, resnet50
    weights = ResNet50_Weights.DEFAULT                     # the weights Task 1's transfer learning used
    backbone = resnet50(weights=weights)
    body = nn.Sequential(*list(backbone.children())[:-2])  # drop avgpool and fc
    tag = Path(weights.url).stem                           # e.g. resnet50-11ad3fa6: names the exact weights
    return FrozenEncoder(body, 2048, weights.transforms().mean, weights.transforms().std, "resnet50",
                         tag).to(device)


def load_encoder(name: str = "scratch_resnet", checkpoint: Path | None = None,
                 device: torch.device | str = "cpu") -> FrozenEncoder:
    if name == "scratch_resnet":
        return load_scratch_encoder(checkpoint, device)
    if name == "resnet50":
        return load_resnet50_encoder(device)
    raise ValueError(f"Unknown encoder {name!r}; choose from {ENCODERS}")


def encoder_hash(encoder: FrozenEncoder) -> str:
    return encoder.sha256[:12] if encoder.name == "scratch_resnet" else encoder.sha256


def feature_dir(cfg: dict, encoder: FrozenEncoder, input_size: int) -> Path:
    """features/<encoder_hash>_<input_size>/ (team plan, shared Drive layout)."""
    return Path(cfg["features_dir"]) / f"{encoder_hash(encoder)}_{input_size}"


# ----------------------------------------------------------------------------- extraction
class SplitImages(Dataset):
    """The images of one partition of splits.csv, in splits.csv order, preprocessed for the encoder."""

    def __init__(self, rows: pd.DataFrame, sources: dict, transform):
        self.rows = rows.reset_index(drop=True)
        self.sources, self.transform = sources, transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        row = self.rows.iloc[i]
        record = self.sources[str(row["split"])][int(row["index"])]
        with _image_object(record["image"]) as image:
            return self.transform(image), i


@torch.no_grad()
def extract_split(cfg: dict, split: str, sources: dict, encoder: FrozenEncoder, input_size: int,
                  device: torch.device | str = "cpu", batch_size: int = 64, num_workers: int = 0,
                  dtype: torch.dtype = torch.float16) -> dict:
    split = partition_name(split)
    splits = read_splits(cfg)
    rows = splits[splits["partition"] == split].reset_index(drop=True)
    dataset = SplitImages(rows, sources, get_encoder_transform(input_size, encoder.mean, encoder.std))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    before = weights_fingerprint(encoder)
    chunks = []
    for images, _ in loader:
        chunks.append(encoder(images.to(device)).to(dtype).cpu())
    if weights_fingerprint(encoder) != before:
        raise RuntimeError("Encoder weights changed during feature extraction: it is not frozen.")
    features = torch.cat(chunks)
    return {"features": features, "image_ids": rows["image_id"].tolist(),
            "labels": torch.tensor(rows["label"].to_numpy(), dtype=torch.long), "split": split,
            "encoder": encoder.name, "encoder_sha256": encoder.sha256, "input_size": int(input_size),
            "weights_fingerprint": before, "dtype": str(dtype).replace("torch.", "")}


def load_features(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if len(payload["image_ids"]) != payload["features"].shape[0]:
        raise ValueError(f"{path}: {payload['features'].shape[0]} feature rows but {len(payload['image_ids'])} IDs")
    return payload


@torch.no_grad()
def head_accuracy(encoder: FrozenEncoder, payload: dict, batch_size: int = 512) -> float:
    """Accuracy of the encoder's own Task 1 head on the cached features (the sanity check)."""
    head = encoder.head
    device = next(head.parameters()).device
    correct = 0
    for start in range(0, len(payload["labels"]), batch_size):
        feats = payload["features"][start:start + batch_size].to(device)
        predictions = encoder.classify(feats).argmax(1).cpu()
        correct += int((predictions == payload["labels"][start:start + batch_size]).sum())
    return correct / len(payload["labels"])


def ensure_features(cfg: dict, splits=PARTITIONS, encoder_name: str | None = None, input_size: int | None = None,
                    device: str | None = None, sources: dict | None = None, force: bool = False,
                    num_workers: int = 0) -> dict[str, Path]:
    """Extract (if missing) and check the features of every split. Returns {split: path}."""
    enc_cfg = cfg["encoder"]
    encoder_name = encoder_name or enc_cfg["name"]
    input_size = int(input_size or enc_cfg["input_size"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder = load_encoder(encoder_name, enc_cfg["checkpoint"], device)
    out_dir = feature_dir(cfg, encoder, input_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = getattr(torch, enc_cfg.get("dtype", "float16"))
    paths, report = {}, {"encoder": encoder.name, "encoder_sha256": encoder.sha256, "input_size": input_size,
                         "checkpoint": str(enc_cfg["checkpoint"]) if encoder.name == "scratch_resnet" else None,
                         "splits": {}}
    for split in splits:
        split = partition_name(split)
        path = out_dir / f"{split}.pt"
        if force or not path.is_file():
            sources = sources if sources is not None else load_sources(cfg)
            payload = extract_split(cfg, split, sources, encoder, input_size, device,
                                    enc_cfg.get("batch_size", 64), num_workers, dtype)
            torch.save(payload, path)
        payload = load_features(path)
        expected_ids = read_splits(cfg).query("partition == @split")["image_id"].tolist()
        if payload["image_ids"] != expected_ids:
            raise ValueError(f"{path} does not follow splits.csv's order for '{split}'; rebuild with --force.")
        entry = {"n_images": len(expected_ids), "shape": list(payload["features"].shape[1:]), "file": str(path)}
        if encoder.head is not None:
            entry["head_accuracy"] = head_accuracy(encoder, payload)
        report["splits"][split] = entry
        print(f"{split:<10s} {tuple(payload['features'].shape)} -> {path}"
              + (f"  head accuracy {entry['head_accuracy']:.4f}" if "head_accuracy" in entry else ""))
        paths[split] = path
    check = check_reference_accuracy(cfg, report, input_size)
    # Written BEFORE failing, so the measured accuracy is on record either way.
    (out_dir / "features_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if check is not None and not check["passed"]:
        raise RuntimeError(f"Cached test features give {check['measured']:.4f} accuracy through the encoder's head, "
                           f"expected {check['expected']:.4f} +/- {check['tolerance']:.4f} (see {out_dir}/"
                           "features_report.json). Wrong preprocessing or stem stride: do not use these features.")
    return paths


def check_reference_accuracy(cfg: dict, report: dict, input_size: int) -> dict | None:
    """Compare the 128-pixel scratch features' test accuracy with Task 1's 56.04%. Records the result in `report`.

    Tolerance = encoder.accuracy_tolerance in the config (0.001 = 0.1 percentage points, about 6 of 5,794
    test images). It absorbs float32 vs mixed precision and GPU/CPU differences (56.02% vs 56.04% is 1 image),
    while a wrong stride (22.6%) or wrong preprocessing is far outside it. Not run for other sizes or encoders:
    their accuracy is expected to differ and is only reported.
    """
    test = report["splits"].get("test", {})
    expected = cfg["encoder"].get("expected_test_accuracy")
    if (report["encoder"] != "scratch_resnet" or input_size != IMAGE_SIZE or cfg.get("smoke")
            or expected is None or "head_accuracy" not in test):
        return None
    tolerance = float(cfg["encoder"].get("accuracy_tolerance", ACCURACY_TOLERANCE))
    measured = float(test["head_accuracy"])
    difference = measured - expected
    passed = abs(difference) <= tolerance + 1e-12          # inclusive boundary, robust to float rounding
    check = {"passed": passed, "measured": measured, "expected": expected, "difference": difference,
             "tolerance": tolerance}
    report["reference_check"] = check
    print(f"Reference check {'OK' if passed else 'FAILED'}: test accuracy {measured:.4f} vs expected {expected:.4f} "
          f"(difference {difference * 100:+.2f} points, tolerance +/-{tolerance * 100:.2f} points)")
    return check


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache frozen encoder features for captioning.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", default=None)
    parser.add_argument("--splits", nargs="+", default=list(PARTITIONS))
    parser.add_argument("--encoder", choices=ENCODERS, default=None)
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="re-extract existing files")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    from src.training.train_scratch_resnet import seed_everything
    cfg = load_config(args.config, root=args.root, smoke=args.smoke)
    seed_everything(cfg["seed"])
    ensure_features(cfg, args.splits, args.encoder, args.input_size, args.device, force=args.force,
                    num_workers=args.workers)


if __name__ == "__main__":
    main()
