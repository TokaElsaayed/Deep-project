"""Colorization dataset for Task 2.1: CUB images -> (L, ab) pairs in [-1, 1].

    from src.data.colorization_source import load_config
    from src.data.colorization_dataset import ColorizationDataset, make_loader

    cfg = load_config()                              # configs/colorization_data.yaml
    train = ColorizationDataset("train", cfg)        # also "validation" (or "val") and "test"
    item = train[0]   # {"L": [1,128,128], "ab": [2,128,128], "id": "Western_Grebe_0001_..."}
    loader = make_loader("train", cfg)               # batches of the same dict

Pipeline for one image (identical for raw JPEGs and the cache):
    decode -> RGB -> resize short side to 144 -> center crop 144x144 -> uint8 tensor   [cacheable]
    -> float in [0, 1] -> train: random resized crop 128 + horizontal flip | eval: center crop 128
    -> rgb_to_lab -> L [1,H,W], ab [2,H,W]
The geometric transform is applied to the RGB image before it is split into L and ab, so the
input and the target always come from exactly the same pixels.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.data.color import rgb_to_lab
from src.data.colorization_source import (
    ensure_excluded,
    exclusion_summary,
    load_sources,
    partition_name,
    partition_rows,
    read_splits,
    source_record,
)
from src.data.eda import _image_object

CACHE_VERSION = 1


# ----------------------------------------------------------------------------- transforms
def base_transform(resize_size: int) -> T.Compose:
    """PIL RGB -> uint8 [3, S, S]. The deterministic part, done once and cached."""
    return T.Compose([T.Resize(resize_size), T.CenterCrop(resize_size), T.PILToTensor()])


def geometric_transform(cfg: dict, train: bool) -> T.Compose:
    """Float RGB [3, S, S] -> [3, H, W]. Geometry only.

    No color jitter, hue, saturation, brightness or random grayscale: the colors ARE the target.
    Changing them would teach the model wrong colors and would break the link between L and ab.
    """
    size = cfg["image_size"]
    aug = cfg["augmentation"]
    if train and aug.get("enabled", True):
        return T.Compose([
            T.RandomResizedCrop(size, scale=tuple(aug["crop_scale"]), ratio=tuple(aug["crop_ratio"]),
                                antialias=True),
            T.RandomHorizontalFlip(p=aug["hflip_p"]),
        ])
    return T.Compose([T.CenterCrop(size)])


def to_lab_item(rgb_uint8: torch.Tensor, transform, image_id: str) -> dict:
    rgb = transform(rgb_uint8.float().div(255.0)).clamp(0.0, 1.0)
    L, ab = rgb_to_lab(rgb)
    return {"L": L, "ab": ab, "id": image_id}


def read_uint8(sources: dict, row, resize_size: int) -> torch.Tensor:
    with _image_object(source_record(sources, row)["image"]) as image:
        rgb = image.convert("RGB")
        rgb.load()
    return base_transform(resize_size)(rgb)


# ----------------------------------------------------------------------------- cache
def cache_path(cfg: dict, split: str) -> Path:
    return Path(cfg["cache_dir"]) / f"{partition_name(split)}_{cfg['resize_size']}.pt"


def kept_rows(cfg: dict, split: str, excluded: pd.DataFrame) -> pd.DataFrame:
    rows = partition_rows(cfg, split)
    return rows[~rows["image_id"].isin(set(excluded["image_id"]))].reset_index(drop=True)


class _DecodeRows(Dataset):
    """Decodes rows to uint8 tensors; used only to parallelise cache building."""

    def __init__(self, rows, sources, resize_size):
        self.rows, self.sources, self.resize_size = rows, sources, resize_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return read_uint8(self.sources, self.rows.iloc[i], self.resize_size)


def build_cache(cfg: dict, split: str, sources: dict | None = None, num_workers: int | None = None,
                force: bool = False) -> Path:
    """Decode + resize every kept image of one split once; save uint8 [N, 3, S, S] with its IDs.

    uint8 RGB, not Lab: it is exact (no rounding beyond the JPEG itself), half the size of
    float16 Lab, and the random crop must happen in RGB before the L/ab split anyway.
    """
    path = cache_path(cfg, split)
    if path.is_file() and not force:
        print(f"Cache exists, skipping: {path}")
        return path
    sources = sources if sources is not None else load_sources(cfg)
    excluded = ensure_excluded(cfg, sources)
    rows = kept_rows(cfg, split, excluded)
    workers = cfg["loader"]["num_workers"] if num_workers is None else num_workers
    loader = DataLoader(_DecodeRows(rows, sources, cfg["resize_size"]), batch_size=64, num_workers=workers)
    start = time.time()
    images = torch.cat(list(loader)) if len(rows) else torch.empty(0, 3, cfg["resize_size"], cfg["resize_size"], dtype=torch.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"version": CACHE_VERSION, "partition": partition_name(split), "resize_size": cfg["resize_size"],
                "ids": rows["image_id"].tolist(), "images": images}, tmp)
    tmp.replace(path)  # never leave a half-written cache behind
    print(f"Cached {len(rows)} {partition_name(split)} images in {time.time() - start:.0f}s: "
          f"{path} ({path.stat().st_size / 2**20:.0f} MB)")
    return path


def load_cache(cfg: dict, split: str, expected_ids: list[str]) -> torch.Tensor:
    saved = torch.load(cache_path(cfg, split), map_location="cpu", mmap=True, weights_only=True)
    if saved.get("version") != CACHE_VERSION or saved.get("resize_size") != cfg["resize_size"]:
        raise ValueError(f"{cache_path(cfg, split)} was built with different settings; rebuild with --force.")
    if saved["ids"] != expected_ids:
        raise ValueError(f"{cache_path(cfg, split)} does not match splits.csv minus excluded; rebuild with --force.")
    return saved["images"]


# ----------------------------------------------------------------------------- dataset
class ColorizationDataset(Dataset):
    """Item: {"L": [1,H,W] in [-1,1], "ab": [2,H,W] in [-1,1], "id": str}.

    split: "train", "validation" (or "val") or "test"; rows come from splits.csv only, minus the
    grayscale images in excluded_grayscale.csv. Augmentation is applied to "train" only.
    sources: the Hugging Face datasets ({"train": ..., "test": ...}); loaded when needed.
    """

    def __init__(self, split: str, cfg: dict, sources: dict | None = None, augment: bool | None = None,
                 use_cache: bool | None = None, verbose: bool = True):
        self.partition = partition_name(split)
        self.cfg = cfg
        use_cache = cfg.get("use_cache", True) if use_cache is None else use_cache
        from_cache = use_cache and cache_path(cfg, split).is_file()

        if not from_cache and sources is None:
            sources = load_sources(cfg)
        excluded = ensure_excluded(cfg, sources)
        rows = kept_rows(cfg, split, excluded)
        self.ids = rows["image_id"].tolist()
        self.rows = rows
        self.sources = sources
        self.images = load_cache(cfg, split, self.ids) if from_cache else None

        train = self.partition == "train" if augment is None else augment
        self.transform = geometric_transform(cfg, train)
        if verbose:
            summary = exclusion_summary(partition_rows(cfg, split), excluded).iloc[0]
            print(f"[colorization] {self.partition}: {summary['in_splits_csv']} in splits.csv, "
                  f"{summary['excluded_grayscale']} grayscale excluded, {len(self.ids)} used "
                  f"({'cache' if from_cache else 'raw JPEGs'}, augmentation {'on' if train else 'off'})")

    def __len__(self) -> int:
        return len(self.ids)

    def rgb_uint8(self, index: int) -> torch.Tensor:
        """The 144x144 uint8 RGB image before augmentation (for figures and checks)."""
        if self.images is not None:
            return self.images[index]
        return read_uint8(self.sources, self.rows.iloc[index], self.cfg["resize_size"])

    def __getitem__(self, index: int) -> dict:
        return to_lab_item(self.rgb_uint8(index), self.transform, self.ids[index])


# ----------------------------------------------------------------------------- loaders
def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(split: str, cfg: dict, dataset: ColorizationDataset | None = None, batch_size: int | None = None,
                shuffle: bool | None = None, sources: dict | None = None) -> DataLoader:
    """DataLoader with the config's batch size / workers; shuffles train only; seeded."""
    dataset = dataset if dataset is not None else ColorizationDataset(split, cfg, sources=sources)
    loader_cfg = cfg["loader"]
    generator = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(
        dataset,
        batch_size=batch_size or loader_cfg["batch_size"],
        shuffle=(dataset.partition == "train") if shuffle is None else shuffle,
        num_workers=loader_cfg["num_workers"],
        pin_memory=loader_cfg["pin_memory"] and torch.cuda.is_available(),
        persistent_workers=loader_cfg["num_workers"] > 0,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


def check_disjoint(cfg: dict) -> None:
    """Raise if any image ID appears in two partitions of splits.csv."""
    splits = read_splits(cfg)
    counts = splits.groupby("image_id")["partition"].nunique()
    shared = counts[counts > 1]
    if len(shared):
        raise ValueError(f"{len(shared)} image IDs appear in more than one partition, e.g. {shared.index[0]}")
