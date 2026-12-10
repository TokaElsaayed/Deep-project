"""Caption figures for Task 2.2 (Member 3): generated captions next to their references, and comparisons.

    # any model's predictions ({image_id: caption}) after `caption_metrics score` wrote its per-image scores
    python -m src.visualization.caption_figures examples --run caption/m4/lstm-greedy --split test \
        --predictions preds.json
    python -m src.visualization.caption_figures compare --split test        # bar charts from runs.csv

Writes to outputs/captioning/figures/<run>/:
    examples_<split>.png     8 images picked with a FIXED seed (not cherry-picked): prediction + 3 references
    best_<split>.png         the 4 images with the highest per-image CIDEr (labelled as best cases)
    worst_<split>.png        the 4 with the lowest per-image CIDEr (labelled as worst cases)
and outputs/captioning/figures/comparison_<split>.png (one panel for the 0-1 metrics, one for CIDEr).
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.caption_source import (DEFAULT_CONFIG, captions_by_image, ensure_caption_table, load_config,  # noqa: E402
                                     load_sources, partition_name, read_splits)
from src.data.eda import _image_object  # noqa: E402
from src.visualization.caption_eda import AXIS, GRID, INK, INK_2, _style  # noqa: E402

# Reference categorical palette (light), assigned in this fixed order, never cycled.
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ZERO_ONE = ["bleu1", "bleu4", "rouge_l", "meteor"]


def _run_dir(cfg: dict, run: str) -> Path:
    return Path(cfg["output_dir"]) / "figures" / run.replace("/", "__")


def _images(cfg: dict, ids: list[str], sources: dict) -> dict:
    rows = read_splits(cfg).set_index("image_id").loc[ids]
    found = {}
    for image_id, row in rows.iterrows():
        with _image_object(sources[str(row["split"])][int(row["index"])]["image"]) as image:
            found[image_id] = image.convert("RGB")
    return found


def caption_grid(cfg: dict, ids: list[str], predictions: dict, refs: dict, title: str, path: Path, sources: dict,
                 scores: pd.Series | None = None, n_refs: int = 3, columns: int = 4) -> Path:
    """Each panel: the photo, the generated caption (bold, "Generated:") and `n_refs` reference captions."""
    images = _images(cfg, ids, sources)
    rows = int(np.ceil(len(ids) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 5.6 * rows), squeeze=False)
    for ax, image_id in zip(axes.flat, ids):
        ax.imshow(images[image_id])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(AXIS)
        species = image_id.rsplit("_", 2)[0].replace("_", " ")
        head = species + (f"   CIDEr {scores[image_id]:.2f}" if scores is not None else "")
        ax.set_title(head, fontsize=9, color=INK_2, loc="left")
        generated = textwrap.fill("Generated: " + predictions[image_id], 48)
        references = "\n".join(textwrap.fill(f"Ref {k + 1}: {r}", 48) for k, r in enumerate(refs[image_id][:n_refs]))
        ax.text(0, -0.04, generated, transform=ax.transAxes, va="top", fontsize=8.5, color=INK, fontweight="bold")
        ax.text(0, -0.04 - 0.065 * (generated.count("\n") + 1), references, transform=ax.transAxes, va="top",
                fontsize=8, color=INK_2)
    for ax in list(axes.flat)[len(ids):]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def run_examples(cfg: dict, run: str, split: str, predictions: dict, n: int | None = None, k: int | None = None,
                 sources: dict | None = None) -> list[Path]:
    """Random examples (n, fixed seed) and the k best / k worst by per-image CIDEr; n and k default to the
    config's figures.n_random and figures.n_best_worst."""
    n = int(n if n is not None else cfg["figures"]["n_random"])
    k = int(k if k is not None else cfg["figures"]["n_best_worst"])
    split = partition_name(split)
    table = ensure_caption_table(cfg)
    refs = captions_by_image(table, split)
    per_image_csv = Path(cfg["output_dir"]) / "scores" / run.replace("/", "__") / f"{split}_per_image.csv"
    scores = pd.read_csv(per_image_csv, dtype={"image_id": str}).set_index("image_id")["cider"] \
        if per_image_csv.is_file() else None
    sources = sources or load_sources(cfg)
    ids = sorted(predictions)
    rng = np.random.default_rng(cfg["seed"])
    random_ids = list(rng.choice(ids, size=min(n, len(ids)), replace=False))
    out = _run_dir(cfg, run)
    paths = [caption_grid(cfg, random_ids, predictions, refs, f"{run} on {split}: random examples (seed {cfg['seed']})",
                          out / f"examples_{split}.png", sources, scores)]
    if scores is not None:
        ranked = scores.loc[[i for i in ids if i in scores.index]].sort_values()
        paths.append(caption_grid(cfg, list(ranked.index[::-1][:k]), predictions, refs,
                                  f"{run} on {split}: BEST {k} by per-image CIDEr", out / f"best_{split}.png",
                                  sources, scores))
        paths.append(caption_grid(cfg, list(ranked.index[:k]), predictions, refs,
                                  f"{run} on {split}: WORST {k} by per-image CIDEr", out / f"worst_{split}.png",
                                  sources, scores))
    for p in paths:
        print(f"Saved {p}")
    return paths


def plot_comparison(runs_csv: Path, split: str, path: Path, runs: list[str] | None = None) -> Path:
    """Grouped bars per run. CIDEr has its own panel: it is on a different scale (never a second y-axis)."""
    table = pd.read_csv(runs_csv)
    table = table[table["split"] == partition_name(split)]
    if runs:
        table = table.set_index("run").loc[runs].reset_index()
    if table.empty:
        raise ValueError(f"No runs for split {split} in {runs_csv}")
    if len(table) > len(CATEGORICAL):
        raise ValueError(f"At most {len(CATEGORICAL)} runs per chart; pass --runs to choose them.")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 1.2]})
    width = 0.8 / len(table)
    x = np.arange(len(ZERO_ONE))
    for k, (_, row) in enumerate(table.iterrows()):
        color = CATEGORICAL[k]
        left.bar(x + k * width, [row[m] for m in ZERO_ONE], width * 0.92, color=color, label=row["run"])
        right.bar(k, row["cider"], 0.75, color=color)
        right.annotate(f"{row['cider']:.2f}", (k, row["cider"]), xytext=(0, 3), textcoords="offset points",
                       ha="center", fontsize=8, color=INK)
    left.set_xticks(x + width * (len(table) - 1) / 2, [m.upper().replace("_", "-") for m in ZERO_ONE])
    _style(left, f"Caption metrics on {split} (higher is better)", "", "Score (0-1)")
    right.set_xticks(range(len(table)), [""] * len(table))
    _style(right, "CIDEr", "", "Score")
    left.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Saved {path}")
    return path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Caption figures.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("examples", "compare"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        sub.add_argument("--root", default=None)
        sub.add_argument("--split", default="test")
        sub.add_argument("--smoke", action="store_true")
    examples = commands.choices["examples"]
    examples.add_argument("--run", required=True)
    examples.add_argument("--predictions", type=Path, required=True)
    examples.add_argument("--n", type=int, default=None, help="random examples (default: figures.n_random)")
    examples.add_argument("--k", type=int, default=None, help="best and worst examples (default: figures.n_best_worst)")
    commands.choices["compare"].add_argument("--runs", nargs="+", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config, root=args.root, smoke=args.smoke)
    if args.command == "examples":
        run_examples(cfg, args.run, args.split, json.loads(args.predictions.read_text(encoding="utf-8")), args.n, args.k)
    else:
        plot_comparison(Path(cfg["output_dir"]) / "runs.csv", args.split,
                        Path(cfg["output_dir"]) / "figures" / f"comparison_{partition_name(args.split)}.png", args.runs)


if __name__ == "__main__":
    main()
