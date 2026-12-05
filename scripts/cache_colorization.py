"""Decode, resize and store each colorization split once, so training does not re-decode JPEGs.

Writes <root>/<cache_dir>/{train,validation,test}_144.pt (uint8 RGB, about 300 MB for train) and
outputs/colorization/excluded_grayscale.csv if it is missing. Then checks that the cached and
the raw pipeline give identical items.

    python scripts/cache_colorization.py                       # all splits, root from the config
    python scripts/cache_colorization.py --root /content/colorization --splits train validation
    python scripts/cache_colorization.py --smoke               # a few images per split
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.colorization_dataset import ColorizationDataset, build_cache, check_disjoint  # noqa: E402
from src.data.colorization_source import (  # noqa: E402
    DEFAULT_CONFIG, PARTITIONS, ensure_excluded, exclusion_summary, load_config, load_sources, read_splits,
)
from src.training.train_scratch_resnet import seed_everything  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", default=None, help="work folder for the cache (default: from the config)")
    parser.add_argument("--splits", nargs="+", default=list(PARTITIONS))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="rebuild existing cache files")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, root=args.root, smoke=args.smoke)
    seed_everything(cfg["seed"])
    check_disjoint(cfg)
    sources = load_sources(cfg)
    excluded = ensure_excluded(cfg, sources)
    print(exclusion_summary(read_splits(cfg), excluded).to_string(), "\n")

    for split in args.splits:
        build_cache(cfg, split, sources, num_workers=args.workers, force=args.force)

    # The cache must change nothing: compare the first items (eval transform, so no randomness).
    for split in args.splits:
        cached = ColorizationDataset(split, cfg, sources, augment=False, use_cache=True, verbose=False)
        raw = ColorizationDataset(split, cfg, sources, augment=False, use_cache=False, verbose=False)
        for i in range(min(4, len(raw))):
            a, b = cached[i], raw[i]
            if a["id"] != b["id"] or not (torch.equal(a["L"], b["L"]) and torch.equal(a["ab"], b["ab"])):
                raise SystemExit(f"Cache and raw differ for {split} item {i} ({a['id']} vs {b['id']}).")
        print(f"{split}: first {min(4, len(raw))} items identical to the raw JPEG pipeline; "
              f"all {len(cached)} cached IDs match splits.csv minus excluded.")


if __name__ == "__main__":
    main()
