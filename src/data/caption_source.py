"""Where captioning data comes from: the config, the split rows and the caption table.

No torch in this module. One row of the caption table = one (image, caption) pair:

    image_id, partition, split, index, label, caption_number, original_caption, cleaned_caption, encoding_flag

How the table is built (Task 1.1 decisions are reused, never re-implemented):
  * images and partitions come only from outputs/eda/splits.csv (so the 2 removed duplicates stay
    removed and train / validation / test are exactly Task 1's);
  * each `description` is split into captions with src.data.eda.split_description (one per line);
  * train and validation captions are cleaned with src.data.clean_phase2._clean_caption (the six
    reviewed typo fixes, adjacent repeated words, grey -> gray). Test captions stay RAW, the same
    policy as Task 1.1: the references we are scored against are never edited;
  * blank lines (whitespace only) are dropped: they are not captions.
This gives exactly the `cleaned_caption` column of outputs/eda/clean_captions.csv. That file is
git-ignored and needs the full image EDA, so we rebuild the same column from the descriptions; when
clean_captions.csv exists, `check_against_task1` proves the two agree.

    python -m src.data.caption_source            # build <root>/captions.csv and print a summary
"""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path

import pandas as pd
import yaml

from src.data.clean_phase2 import _clean_caption
from src.data.eda import load_cub_datasets, split_description
from src.data.smoke import make_smoke_splits

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "caption_data.yaml"
PARTITIONS = ("train", "validation", "test")
ALIASES = {"val": "validation", "valid": "validation"}
CAPTIONS_PER_IMAGE = 10
TABLE_COLUMNS = ["image_id", "partition", "split", "index", "label", "caption_number",
                 "original_caption", "cleaned_caption", "encoding_flag"]


# ----------------------------------------------------------------------------- config
def _merge(base: dict, overrides: dict) -> dict:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def repo_path(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_config(path: Path | str = DEFAULT_CONFIG, overrides: dict | None = None,
                root: str | Path | None = None, smoke: bool = False) -> dict:
    """Read the YAML, apply overrides and resolve every path to an absolute Path.

    smoke=True uses a small random subset of splits.csv (src/data/smoke.py) and sends every output,
    including vocab.json, to separate smoke/ folders, so a smoke run never overwrites real results.
    """
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = _merge(copy.deepcopy(cfg), overrides or {})
    if root is not None:
        cfg["root"] = str(root)
    for key in ("eda_config", "splits", "output_dir", "vocab_file", "root"):
        cfg[key] = repo_path(cfg[key])
    work = cfg["root"]
    for key in ("captions_table", "features_dir", "tokens_dir"):
        cfg[key] = work / cfg[key]
    cfg["hf_cache"] = None if cfg.get("hf_cache") is None else work / cfg["hf_cache"]
    cfg["encoder"]["checkpoint"] = repo_path(cfg["encoder"]["checkpoint"])
    tracking = cfg.setdefault("tracking", {})
    tracking["root"] = None if tracking.get("root") is None else work / tracking["root"]
    cfg["config_file"] = repo_path(path)
    cfg["smoke"] = bool(smoke)
    if smoke:
        smoke_out = cfg["output_dir"] / "smoke"
        cfg["splits"] = make_smoke_splits(cfg["splits"], smoke_out / "splits.csv", seed=cfg["seed"])
        cfg["output_dir"] = smoke_out
        cfg["vocab_file"] = smoke_out / "vocab.json"
        for key in ("captions_table", "features_dir", "tokens_dir"):
            cfg[key] = cfg[key].parent / "smoke" / cfg[key].name
    return cfg


def partition_name(split: str) -> str:
    name = ALIASES.get(split, split)
    if name not in PARTITIONS:
        raise ValueError(f"Unknown split {split!r}; use one of {PARTITIONS} (or 'val').")
    return name


# ----------------------------------------------------------------------------- split rows
def image_id(file_name: str) -> str:
    """The image ID used in Milestone 2: the CUB file name without '.jpg' (the same as colorization).

    splits.csv's `id` is NOT unique across partitions (it restarts in each HF dataset); the file name is.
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


# ----------------------------------------------------------------------------- HF data
def load_sources(cfg: dict) -> dict:
    """The Hugging Face datasets keyed like splits.csv's `split` column ('train', 'test')."""
    if cfg.get("hf_cache") is not None:
        os.environ["HF_DATASETS_CACHE"] = str(cfg["hf_cache"])
    eda_cfg = yaml.safe_load(Path(cfg["eda_config"]).read_text(encoding="utf-8"))
    train, test = load_cub_datasets(eda_cfg)
    return {"train": train, "test": test}


def text_columns(sources: dict) -> dict[str, pd.DataFrame]:
    """description / file_name / label per HF split, WITHOUT decoding any image (fast)."""
    columns = {}
    for name, dataset in sources.items():
        keep = [c for c in ("description", "file_name", "label") if c in dataset.column_names]
        columns[name] = dataset.select_columns(keep).to_pandas()
    return columns


# ----------------------------------------------------------------------------- caption table
def clean_for_partition(caption: str, partition: str) -> str:
    """Task 1.1 policy: clean train/validation captions, keep test references exactly as written."""
    return caption if partition == "test" else _clean_caption(caption)[0]


def build_caption_table(splits: pd.DataFrame, texts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (image, caption) for every image in `splits` (any subset of splits.csv rows)."""
    rows = []
    for _, row in splits.iterrows():
        record = texts[str(row["split"])].iloc[int(row["index"])]
        if int(record["label"]) != int(row["label"]):
            raise ValueError(f"Label mismatch for {row['file_name']}: CSV={row['label']}, dataset={record['label']}")
        if "file_name" in record and str(record["file_name"]) != str(row["file_name"]):
            raise ValueError(f"File-name mismatch at {row['split']}[{row['index']}]: "
                             f"CSV={row['file_name']}, dataset={record['file_name']}")
        for number, caption in enumerate(split_description(record["description"]), start=1):
            if not caption.strip():          # keep Task 1.1's numbering (line position), skip blanks
                continue
            rows.append({"image_id": row["image_id"], "partition": row["partition"], "split": row["split"],
                         "index": int(row["index"]), "label": int(row["label"]), "caption_number": number,
                         "original_caption": caption,
                         "cleaned_caption": clean_for_partition(caption, row["partition"]),
                         "encoding_flag": "�" in caption})
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def check_against_task1(table: pd.DataFrame, clean_captions_csv: Path) -> int:
    """Compare with Task 1.1's clean_captions.csv when it exists. Returns the number of rows compared.

    Raises if any caption differs, so the captioning text can never drift from the Task 1.1 cleaning.
    """
    if not Path(clean_captions_csv).is_file():
        return 0
    task1 = pd.read_csv(clean_captions_csv, keep_default_na=False)
    task1 = task1[task1["original_caption"].astype(str).str.strip() != ""]
    key = ["split", "index", "caption_number"]
    if "index" not in task1.columns:          # Task 1.1 keys captions by (split, id); id == index there
        task1 = task1.assign(index=task1["id"].astype(int))
    merged = table.merge(task1[key + ["cleaned_caption"]], on=key, how="inner", suffixes=("", "_task1"))
    differ = merged[merged["cleaned_caption"] != merged["cleaned_caption_task1"].astype(str)]
    if len(differ):
        raise ValueError(f"{len(differ)} captions differ from {clean_captions_csv}, e.g.\n{differ.head().to_string()}")
    return len(merged)


def ensure_caption_table(cfg: dict, sources: dict | None = None, rebuild: bool = False) -> pd.DataFrame:
    """The caption table: read <root>/captions.csv, or build it from the HF descriptions if missing."""
    path = Path(cfg["captions_table"])
    if path.is_file() and not rebuild:
        return pd.read_csv(path, dtype={"image_id": str}, keep_default_na=False)
    sources = sources if sources is not None else load_sources(cfg)
    table = build_caption_table(read_splits(cfg), text_columns(sources))
    eda_cfg = yaml.safe_load(Path(cfg["eda_config"]).read_text(encoding="utf-8"))
    compared = check_against_task1(table, repo_path(eda_cfg["paths"]["cleaned_captions"]))
    if compared:
        print(f"Checked {compared} captions against Task 1.1's clean_captions.csv: identical.")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"Wrote {len(table)} captions of {table['image_id'].nunique()} images to {path}")
    return table


def captions_by_image(table: pd.DataFrame, partition: str, column: str = "cleaned_caption") -> dict[str, list[str]]:
    """{image_id: [its captions in order]} for one partition."""
    rows = table[table["partition"] == partition_name(partition)].sort_values(["image_id", "caption_number"])
    return {str(k): [str(c) for c in group[column]] for k, group in rows.groupby("image_id", sort=False)}


def table_summary(table: pd.DataFrame) -> pd.DataFrame:
    per_image = table.groupby(["partition", "image_id"]).size()
    summary = per_image.groupby("partition").agg(images="size", captions="sum",
                                                 min_per_image="min", max_per_image="max")
    summary["images_without_10"] = (per_image != CAPTIONS_PER_IMAGE).groupby("partition").sum()
    summary["changed_by_cleaning"] = (table["original_caption"] != table["cleaned_caption"]).groupby(table["partition"]).sum()
    return summary.reindex([p for p in PARTITIONS if p in summary.index])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the captioning caption table from splits.csv.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", default=None)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, root=args.root, smoke=args.smoke)
    table = ensure_caption_table(cfg, rebuild=args.rebuild)
    print(table_summary(table).to_string())


if __name__ == "__main__":
    main()
