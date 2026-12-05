"""Where colorization images come from: config, split rows and the grayscale exclusion list.

No torch in this module, so the grayscale scan also runs on a machine without PyTorch.
The tensor side (Lab conversion, augmentation, cache, DataLoader) is in colorization_dataset.py.

    python -m src.data.colorization_source              # scan all splits, write excluded_grayscale.csv
    python -m src.data.colorization_source --smoke      # a few images per split
"""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data.eda import _image_object, load_cub_datasets
from src.data.smoke import make_smoke_splits

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "colorization_data.yaml"
PARTITIONS = ("train", "validation", "test")
ALIASES = {"val": "validation", "valid": "validation"}
GRAY_MODES = {"1", "L", "LA", "I", "I;16", "F"}
EXCLUDED_COLUMNS = ["image_id", "partition", "split", "index", "label", "mode", "max_channel_diff"]


# ----------------------------------------------------------------------------- config
def _merge(base: dict, overrides: dict) -> dict:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: Path | str = DEFAULT_CONFIG, overrides: dict | None = None,
                root: str | None = None, smoke: bool = False) -> dict:
    """Read the YAML, apply overrides, and resolve every path to an absolute Path.

    smoke=True switches to a small random subset of splits.csv (src/data/smoke.py) and keeps
    every smoke output in separate folders, so a smoke run never overwrites real results.
    """
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = _merge(copy.deepcopy(cfg), overrides or {})
    if root is not None:
        cfg["root"] = root
    if cfg["image_size"] > cfg["resize_size"]:
        raise ValueError(f"image_size {cfg['image_size']} must be <= resize_size {cfg['resize_size']}")

    repo = lambda p: Path(p) if Path(p).is_absolute() else ROOT / p  # noqa: E731
    work = Path(cfg["root"])
    cfg["root"] = work
    for key in ("eda_config", "splits", "output_dir", "excluded_csv"):
        cfg[key] = repo(cfg[key])
    cfg["cache_dir"] = work / cfg["cache_dir"]
    cfg["hf_cache"] = None if cfg.get("hf_cache") is None else work / cfg["hf_cache"]
    cfg["smoke"] = bool(smoke)
    if smoke:
        smoke_dir = cfg["output_dir"] / "smoke"
        cfg["splits"] = make_smoke_splits(cfg["splits"], smoke_dir / "splits.csv", seed=cfg["seed"])
        cfg["output_dir"] = smoke_dir
        cfg["excluded_csv"] = smoke_dir / "excluded_grayscale.csv"
        cfg["cache_dir"] = cfg["cache_dir"] / "smoke"
    return cfg


def partition_name(split: str) -> str:
    name = ALIASES.get(split, split)
    if name not in PARTITIONS:
        raise ValueError(f"Unknown split {split!r}; use one of {PARTITIONS} (or 'val').")
    return name


# ----------------------------------------------------------------------------- split rows
def image_id(file_name: str) -> str:
    """The image ID used everywhere in Task 2.1: the CUB file name without '.jpg'.

    splits.csv's `id` column is NOT unique (it is the row number inside each Hugging Face
    dataset, so train id 0 and test id 0 are different photos). The file name is unique.
    """
    return Path(str(file_name)).stem


def read_splits(cfg: dict) -> pd.DataFrame:
    splits = pd.read_csv(cfg["splits"])
    required = {"partition", "split", "index", "file_name", "label"}
    missing = required - set(splits.columns)
    if missing:
        raise ValueError(f"{cfg['splits']} is missing columns {sorted(missing)}")
    splits = splits.copy()
    splits["image_id"] = splits["file_name"].map(image_id)
    if splits["image_id"].duplicated().any():
        raise ValueError(f"{cfg['splits']} has duplicate file names; image IDs would collide.")
    return splits


def partition_rows(cfg: dict, split: str) -> pd.DataFrame:
    splits = read_splits(cfg)
    return splits[splits["partition"] == partition_name(split)].reset_index(drop=True)


# ----------------------------------------------------------------------------- images
def load_sources(cfg: dict) -> dict[str, Any]:
    """The Hugging Face datasets, keyed like splits.csv's `split` column ('train', 'test')."""
    if cfg.get("hf_cache") is not None:
        os.environ["HF_DATASETS_CACHE"] = str(cfg["hf_cache"])
    eda_cfg = yaml.safe_load(Path(cfg["eda_config"]).read_text(encoding="utf-8"))
    train, test = load_cub_datasets(eda_cfg)
    return {"train": train, "test": test}


def source_record(sources: dict, row) -> dict:
    record = sources[str(row["split"])][int(row["index"])]
    if int(record["label"]) != int(row["label"]):
        raise ValueError(f"Label mismatch for {row['file_name']}: CSV={row['label']}, dataset={record['label']}")
    return record


# ----------------------------------------------------------------------------- grayscale
def channel_difference(image) -> tuple[str, int]:
    """(original PIL mode, largest |R-G| or |G-B| over all pixels after RGB conversion)."""
    mode = image.mode
    pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    diff = max(int(np.abs(pixels[..., 0] - pixels[..., 1]).max()),
               int(np.abs(pixels[..., 1] - pixels[..., 2]).max()))
    return mode, diff


def is_grayscale(mode: str, max_channel_diff: int, tolerance: int = 0) -> bool:
    """A photo with no color information: stored as a gray mode, or R == G == B everywhere.

    Such an image has ab = 0 at every pixel, so as a training target it teaches "predict gray",
    and as a test target any color the model adds is counted as an error.
    """
    return mode in GRAY_MODES or max_channel_diff <= tolerance


def scan_grayscale(rows: pd.DataFrame, sources: dict, tolerance: int = 0) -> pd.DataFrame:
    found = []
    for _, row in rows.iterrows():
        with _image_object(source_record(sources, row)["image"]) as image:
            mode, diff = channel_difference(image)
        if is_grayscale(mode, diff, tolerance):
            found.append({"image_id": row["image_id"], "partition": row["partition"], "split": row["split"],
                          "index": int(row["index"]), "label": int(row["label"]), "mode": mode,
                          "max_channel_diff": diff})
    return pd.DataFrame(found, columns=EXCLUDED_COLUMNS)


def exclusion_summary(rows: pd.DataFrame, excluded: pd.DataFrame) -> pd.DataFrame:
    """Per partition: images in splits.csv, excluded as grayscale, and used."""
    total = rows.groupby("partition").size()
    removed = excluded.groupby("partition").size() if len(excluded) else pd.Series(dtype=int)
    table = pd.DataFrame({"in_splits_csv": total}).reindex([p for p in PARTITIONS if p in total.index])
    table["excluded_grayscale"] = removed.reindex(table.index).fillna(0).astype(int)
    table["used"] = table["in_splits_csv"] - table["excluded_grayscale"]
    return table


def ensure_excluded(cfg: dict, sources: dict | None = None, rescan: bool = False) -> pd.DataFrame:
    """The grayscale exclusion list. Read from excluded_csv; scan every partition if it is missing."""
    path = Path(cfg["excluded_csv"])
    if path.is_file() and not rescan:
        excluded = pd.read_csv(path, dtype={"image_id": str})
    else:
        sources = sources if sources is not None else load_sources(cfg)
        excluded = scan_grayscale(read_splits(cfg), sources, cfg.get("gray_max_channel_diff", 0))
        path.parent.mkdir(parents=True, exist_ok=True)
        excluded.to_csv(path, index=False)
        print(f"Wrote {len(excluded)} grayscale image IDs to {path}")
    return excluded


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan the split for grayscale images and write the exclusion list.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, root=args.root, smoke=args.smoke)
    excluded = ensure_excluded(cfg, rescan=True)
    print(excluded.to_string(index=False))
    print(exclusion_summary(read_splits(cfg), excluded).to_string())


if __name__ == "__main__":
    main()
