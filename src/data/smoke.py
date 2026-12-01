"""Small random subsets of the real split file, for --smoke runs (pipeline checks, not results)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SMOKE_SIZES = {"train": 64, "validation": 32, "test": 32}


def make_smoke_splits(splits_csv: Path, out_path: Path, sizes: dict[str, int] = SMOKE_SIZES, seed: int = 42) -> Path:
    """Same columns and partitions as splits_csv, but only `sizes[partition]` random rows of each."""
    splits = pd.read_csv(splits_csv)
    parts = []
    for partition, size in sizes.items():
        rows = splits[splits["partition"] == partition]
        if rows.empty:
            raise ValueError(f"{splits_csv} has no '{partition}' rows.")
        parts.append(rows.sample(n=min(size, len(rows)), random_state=seed))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts).to_csv(out_path, index=False)
    return out_path
