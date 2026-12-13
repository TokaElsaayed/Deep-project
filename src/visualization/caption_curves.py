"""Training curves of one caption decoder run (Member 4): history.csv -> curves.png.

    python -m src.visualization.caption_curves <run folder>/history.csv

Three panels: loss (train vs validation, teacher forcing), validation BLEU-4 and CIDEr of the greedy captions,
and the share of distinct validation captions (a collapse to one template sentence shows as a drop here).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.visualization.caption_eda import AXIS, GRID, INK, INK_2  # noqa: E402

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"   # the captioning figures' palette, in its fixed order


def _axes_style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("epoch", color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)
    ax.tick_params(colors=INK_2)


def plot_training_curves(history_csv: Path, path: Path, title: str = "") -> Path:
    history = pd.read_csv(history_csv)
    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    ax.plot(epochs, history["train_ce"], color=BLUE, marker="o", markersize=3, label="train")
    ax.plot(epochs, history["val_loss"], color=ORANGE, marker="o", markersize=3, label="validation")
    _axes_style(ax, "Cross-entropy per word (teacher forcing)", "loss")
    ax.legend(frameon=False)
    ax = axes[1]
    ax.plot(epochs, history["val_bleu4"], color=BLUE, marker="o", markersize=3, label="BLEU-4")
    ax.plot(epochs, history["val_cider"], color=ORANGE, marker="o", markersize=3, label="CIDEr")
    _axes_style(ax, "Validation, greedy captions", "score")
    ax.legend(frameon=False)
    ax = axes[2]
    ax.plot(epochs, 100 * history["val_unique_ratio"], color=GREEN, marker="o", markersize=3)
    _axes_style(ax, "Distinct validation captions", "% of images")
    ax.set_ylim(0, 100)
    if "val_cider" in history:
        best = history.loc[history["val_cider"].idxmax(), "epoch"]
        for ax in axes:
            ax.axvline(best, color=AXIS, linestyle="--", linewidth=0.8)
    fig.suptitle(title + "   (dashed: epoch with the best validation CIDEr)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: curves.png next to history.csv")
    parser.add_argument("--title", default="")
    args = parser.parse_args(argv)
    print(plot_training_curves(args.history, args.out or args.history.with_name("curves.png"), args.title))


if __name__ == "__main__":
    main()
