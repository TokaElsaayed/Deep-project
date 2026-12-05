"""Colorization EDA (Task 2.1): what the colors in the TRAIN images look like, before any model.

Uses only the train split, with the evaluation crop (center 128 x 128, no augmentation), i.e.
exactly the pixels the model is trained to predict. Validation and test are never read.

    python -m src.visualization.colorization_eda --root /content/colorization
    python -m src.visualization.colorization_eda --smoke

Writes to outputs/colorization/eda/:
    ab_histogram.png            2D (a, b) histogram, log scale, plus 1D histograms of a and b
    colorfulness.png            per-image colorfulness and mean chroma
    lab_examples.png            8 images: original | L | a | b
    augmentation_examples.png   one image, several training augmentations (RGB and L rows)
    per_image_color_stats.csv   per-image numbers behind colorfulness.png
    summary.json, findings.md   the numbers and what they mean
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.data.color import AB_SCALE, L_CENTER, L_HALF_RANGE, l_to_gray_rgb, lab_to_rgb  # noqa: E402
from src.data.colorization_dataset import ColorizationDataset, geometric_transform, to_lab_item  # noqa: E402
from src.data.colorization_source import DEFAULT_CONFIG, load_config  # noqa: E402

AB_LIMIT = int(AB_SCALE)                 # histogram range: -110 .. 110 in Lab units, 1 unit per bin
NEUTRAL_CHROMA = (5.0, 10.0, 20.0)       # chroma thresholds reported as "near gray"
# Hasler & Suesstrunk (2003) colorfulness categories, for reading the histogram.
HASLER_LEVELS = {"not": 0, "slightly": 15, "moderately": 33, "averagely": 45, "quite": 59,
                 "highly": 82, "extremely": 109}
A_CMAP = LinearSegmentedColormap.from_list("a_channel", ["#1a9850", "#bdbdbd", "#d01c8b"])  # green - gray - magenta/red
B_CMAP = LinearSegmentedColormap.from_list("b_channel", ["#2c7bb6", "#bdbdbd", "#fdae61"])  # blue - gray - yellow


# ----------------------------------------------------------------------------- statistics
def colorfulness(rgb: torch.Tensor) -> torch.Tensor:
    """Hasler & Suesstrunk (2003) colorfulness of each image in a batch [B,3,H,W] in [0, 1].

    rg = R - G, yb = (R + G)/2 - B on a 0-255 scale; M = sqrt(sd_rg^2 + sd_yb^2) + 0.3 sqrt(mean_rg^2 + mean_yb^2).
    0 = gray; about 33 = "moderately colorful"; above 59 = "quite colorful".
    """
    rgb = rgb * 255.0
    rg = rgb[:, 0] - rgb[:, 1]
    yb = 0.5 * (rgb[:, 0] + rgb[:, 1]) - rgb[:, 2]
    std = torch.sqrt(rg.flatten(1).var(1, unbiased=False) + yb.flatten(1).var(1, unbiased=False))
    mean = torch.sqrt(rg.flatten(1).mean(1) ** 2 + yb.flatten(1).mean(1) ** 2)
    return std + 0.3 * mean


class ColorStats:
    """Accumulates the (a, b) histogram, the L histogram and per-image numbers over batches."""

    def __init__(self):
        size = 2 * AB_LIMIT + 1
        self.ab_counts = torch.zeros(size * size, dtype=torch.int64)
        self.l_counts = torch.zeros(101, dtype=torch.int64)
        self.chroma_below = {t: 0 for t in NEUTRAL_CHROMA}
        self.pixels = 0
        self.rows: list[dict] = []

    def update(self, L: torch.Tensor, ab: torch.Tensor, ids: list[str]) -> None:
        L_raw = L.float() * L_HALF_RANGE + L_CENTER
        ab_raw = ab.float() * AB_SCALE
        a_idx = ab_raw[:, 0].round().long().clamp(-AB_LIMIT, AB_LIMIT) + AB_LIMIT
        b_idx = ab_raw[:, 1].round().long().clamp(-AB_LIMIT, AB_LIMIT) + AB_LIMIT
        self.ab_counts += torch.bincount((a_idx * (2 * AB_LIMIT + 1) + b_idx).flatten(),
                                         minlength=self.ab_counts.numel())
        self.l_counts += torch.bincount(L_raw.round().long().clamp(0, 100).flatten(), minlength=101)
        chroma = ab_raw.pow(2).sum(1).sqrt()                      # [B, H, W]
        for t in NEUTRAL_CHROMA:
            self.chroma_below[t] += int((chroma < t).sum())
        self.pixels += chroma.numel()
        rgb = lab_to_rgb(L, ab)
        for image_id, mean_chroma, cf, a_mean, b_mean, l_mean in zip(
                ids, chroma.flatten(1).mean(1).tolist(), colorfulness(rgb).tolist(),
                ab_raw[:, 0].flatten(1).mean(1).tolist(), ab_raw[:, 1].flatten(1).mean(1).tolist(),
                L_raw.flatten(1).mean(1).tolist()):
            self.rows.append({"image_id": image_id, "mean_chroma": mean_chroma, "colorfulness": cf,
                              "mean_a": a_mean, "mean_b": b_mean, "mean_L": l_mean})

    def ab_grid(self) -> np.ndarray:
        """Counts as a [a, b] array, a and b from -AB_LIMIT to AB_LIMIT."""
        size = 2 * AB_LIMIT + 1
        return self.ab_counts.view(size, size).numpy()

    def summary(self) -> dict:
        grid = self.ab_grid().astype(np.float64)
        values = np.arange(-AB_LIMIT, AB_LIMIT + 1)
        a_marginal, b_marginal = grid.sum(1), grid.sum(0)
        total = grid.sum()
        a_mean, b_mean = float((a_marginal * values).sum() / total), float((b_marginal * values).sum() / total)
        a_std = float(np.sqrt((a_marginal * (values - a_mean) ** 2).sum() / total))
        b_std = float(np.sqrt((b_marginal * (values - b_mean) ** 2).sum() / total))
        per_image = pd.DataFrame(self.rows)
        levels = list(HASLER_LEVELS.items())
        level_share = {}
        for (name, low), (_, high) in zip(levels, levels[1:] + [("", np.inf)]):
            share = ((per_image["colorfulness"] >= low) & (per_image["colorfulness"] < high)).mean()
            level_share[name] = round(float(share) * 100, 2)
        return {
            "split": "train", "images": len(per_image), "pixels": int(self.pixels),
            "a_mean": round(a_mean, 2), "a_std": round(a_std, 2), "b_mean": round(b_mean, 2), "b_std": round(b_std, 2),
            "pixels_chroma_below_pct": {str(int(t)): round(100 * n / self.pixels, 2) for t, n in self.chroma_below.items()},
            "pixels_abs_ab_above_100_pct": round(
                100 * float(grid[np.logical_or.outer(np.abs(values) > 100, np.abs(values) > 100)].sum()) / total, 4),
            "image_mean_chroma": {"median": round(float(per_image["mean_chroma"].median()), 2),
                                  "p10": round(float(per_image["mean_chroma"].quantile(0.1)), 2),
                                  "p90": round(float(per_image["mean_chroma"].quantile(0.9)), 2)},
            "colorfulness": {"median": round(float(per_image["colorfulness"].median()), 2),
                             "p10": round(float(per_image["colorfulness"].quantile(0.1)), 2),
                             "p90": round(float(per_image["colorfulness"].quantile(0.9)), 2)},
            "colorfulness_level_pct": level_share,
        }


def collect(dataset: ColorizationDataset, batch_size: int, workers: int) -> ColorStats:
    stats = ColorStats()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    for batch in loader:
        stats.update(batch["L"], batch["ab"], list(batch["id"]))
    return stats


# ----------------------------------------------------------------------------- figures
def plot_ab_histogram(stats: ColorStats, summary: dict, path: Path) -> None:
    grid = stats.ab_grid().astype(np.float64)
    values = np.arange(-AB_LIMIT, AB_LIMIT + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    image = axes[0].imshow(np.where(grid.T > 0, grid.T, np.nan), origin="lower", cmap="magma",
                           norm=LogNorm(vmin=1, vmax=grid.max()),
                           extent=[-AB_LIMIT - 0.5, AB_LIMIT + 0.5, -AB_LIMIT - 0.5, AB_LIMIT + 0.5])
    axes[0].set_facecolor("black")
    axes[0].axhline(0, color="white", lw=0.5, alpha=0.5)
    axes[0].axvline(0, color="white", lw=0.5, alpha=0.5)
    axes[0].set(xlabel="a  (green  <-  ->  red/magenta)", ylabel="b  (blue  <-  ->  yellow)",
                title=f"(a, b) of all {summary['pixels']:,} train pixels (log scale)")
    fig.colorbar(image, ax=axes[0], label="pixels per 1x1 bin")
    for axis, marginal, name, cmap in ((axes[1], grid.sum(1), "a", A_CMAP), (axes[2], grid.sum(0), "b", B_CMAP)):
        axis.bar(values, marginal, width=1.0, color=cmap((values + AB_LIMIT) / (2 * AB_LIMIT)))
        axis.set_yscale("log")
        axis.axvline(0, color="black", lw=0.8, ls="--")
        axis.set(xlabel=f"{name} (Lab units)", ylabel="pixels (log)",
                 title=f"{name}: mean {summary[name + '_mean']:+.1f}, std {summary[name + '_std']:.1f}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_colorfulness(per_image: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].hist(per_image["colorfulness"], bins=60, color="#4c72b0")
    for name, level in HASLER_LEVELS.items():
        if 0 < level < per_image["colorfulness"].max():
            axes[0].axvline(level, color="gray", ls=":", lw=1)
            axes[0].text(level, axes[0].get_ylim()[1] * 0.95, f" {name}", rotation=90, va="top", fontsize=8, color="gray")
    axes[0].axvline(per_image["colorfulness"].median(), color="crimson", lw=1.5,
                    label=f"median {per_image['colorfulness'].median():.1f}")
    axes[0].set(xlabel="colorfulness (Hasler & Suesstrunk 2003)", ylabel="images",
                title=f"Colorfulness per train image (n = {len(per_image):,})")
    axes[0].legend()
    axes[1].hist(per_image["mean_chroma"], bins=60, color="#dd8452")
    axes[1].axvline(per_image["mean_chroma"].median(), color="crimson", lw=1.5,
                    label=f"median {per_image['mean_chroma'].median():.1f}")
    axes[1].set(xlabel="mean chroma sqrt(a^2 + b^2) per image (Lab units)", ylabel="images",
                title="Mean color strength per train image")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _show(axis, image, title="", cmap=None, vmin=None, vmax=None):
    axis.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
    axis.set_title(title, fontsize=9)
    axis.axis("off")


def plot_lab_examples(dataset: ColorizationDataset, indices: list[int], path: Path) -> None:
    fig, axes = plt.subplots(len(indices), 4, figsize=(9, 2.3 * len(indices)))
    axes = np.atleast_2d(axes)
    for row, index in enumerate(indices):
        item = dataset[index]
        rgb = lab_to_rgb(item["L"], item["ab"]).permute(1, 2, 0).numpy()
        name = item["id"].rsplit("_", 2)[0].replace("_", " ")
        _show(axes[row, 0], rgb, name if row else f"original: {name}")
        _show(axes[row, 1], item["L"][0].numpy(), "L (model input)" if row == 0 else "", "gray", -1, 1)
        _show(axes[row, 2], item["ab"][0].numpy(), "a (target)" if row == 0 else "", A_CMAP, -0.6, 0.6)
        _show(axes[row, 3], item["ab"][1].numpy(), "b (target)" if row == 0 else "", B_CMAP, -0.6, 0.6)
    fig.suptitle("Train images split into L (input) and a, b (what the model must predict); "
                 "a/b color scale +-66 Lab units", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))   # leave room for the title
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_augmentations(dataset: ColorizationDataset, cfg: dict, index: int, path: Path, n: int = 6, seed: int = 0) -> None:
    """Row 1: RGB after each random crop/flip; row 2: the L the model gets for the same crop."""
    torch.manual_seed(seed)
    original = dataset.rgb_uint8(index)
    train_transform = geometric_transform(cfg, train=True)
    fig, axes = plt.subplots(2, n + 1, figsize=(2.2 * (n + 1), 4.8))
    _show(axes[0, 0], original.permute(1, 2, 0).numpy(), f"stored {original.shape[-1]}x{original.shape[-1]}")
    axes[1, 0].axis("off")
    axes[1, 0].text(0.5, 0.5, "same crop\nas L input", ha="center", va="center", fontsize=9)
    for col in range(1, n + 1):
        item = to_lab_item(original, train_transform, dataset.ids[index])
        _show(axes[0, col], lab_to_rgb(item["L"], item["ab"]).permute(1, 2, 0).numpy(), f"augmentation {col}")
        _show(axes[1, col], l_to_gray_rgb(item["L"]).permute(1, 2, 0).numpy())
    aug = cfg["augmentation"]
    fig.suptitle(f"Train augmentation: random resized crop (scale {aug['crop_scale'][0]}-{aug['crop_scale'][1]}) "
                 f"+ horizontal flip (p = {aug['hflip_p']}); colors are never changed", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- findings
def write_findings(summary: dict, path: Path) -> None:
    below = summary["pixels_chroma_below_pct"]
    levels = summary["colorfulness_level_pct"]
    dull = levels.get("not", 0) + levels.get("slightly", 0)
    text = f"""# Colorization EDA: findings (train split only)

Data: {summary['images']:,} train images (grayscale photos excluded), center crop 128x128, {summary['pixels']:,} pixels.
Generated by `python -m src.visualization.colorization_eda`; numbers in `summary.json`.

## 1. Most pixels are close to gray (`ab_histogram.png`)
- {below['5']}% of all pixels have chroma sqrt(a^2 + b^2) below 5, {below['10']}% below 10 and {below['20']}% below 20
  (for comparison, saturated sRGB colors reach a chroma of about 60-130).
- a: mean {summary['a_mean']:+.1f}, std {summary['a_std']:.1f}; b: mean {summary['b_mean']:+.1f}, std {summary['b_std']:.1f} (Lab units).
- **Why it matters:** if most (a, b) values sit near (0, 0), a model trained with an L1 or L2 loss is pulled toward
  that peak: when it is unsure of a color, "almost gray" (or the average color) is never far wrong. This is the
  known reason for dull, desaturated colorization outputs (Zhang, Isola & Efros, *Colorful Image Colorization*,
  ECCV 2016). It also means the grayscale baseline (ab = 0) is expected to score well on PSNR (measured in Step 5).
- Only {summary['pixels_abs_ab_above_100_pct']}% of pixels have |a| or |b| above 100, so the scaling ab / 110 clips nothing in practice.

## 2. Colorfulness per image (`colorfulness.png`)
- Median colorfulness {summary['colorfulness']['median']} (10th-90th percentile {summary['colorfulness']['p10']}-{summary['colorfulness']['p90']});
  median mean-chroma {summary['image_mean_chroma']['median']} Lab units.
- {dull:.1f}% of images are "not" or "slightly" colorful (colorfulness < 33) and {levels.get('quite', 0) + levels.get('highly', 0) + levels.get('extremely', 0):.1f}% are "quite" colorful or more (>= 59).
- Per-image values: `per_image_color_stats.csv`. They are reused later to check whether the model's errors are largest on the most colorful images.

## 3. Examples (`lab_examples.png`, `augmentation_examples.png`)
- Example IDs (fixed seed): see `summary.json` -> `example_ids`.
- Augmentation crops and flips the image; L and (a, b) are always cut from the same pixels, and colors are never changed.
- (Visual observations are added by hand after looking at the figures.)
"""
    path.write_text(text, encoding="utf-8")


# ----------------------------------------------------------------------------- main
def run(cfg: dict, output_dir: Path, batch_size: int = 256, workers: int | None = None, n_examples: int = 8) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = ColorizationDataset("train", cfg, augment=False)   # train only; evaluation crop
    workers = cfg["loader"]["num_workers"] if workers is None else workers
    stats = collect(dataset, batch_size, workers)
    summary = stats.summary()
    per_image = pd.DataFrame(stats.rows)
    per_image.round(3).to_csv(output_dir / "per_image_color_stats.csv", index=False)

    plot_ab_histogram(stats, summary, output_dir / "ab_histogram.png")
    plot_colorfulness(per_image, output_dir / "colorfulness.png")
    rng = np.random.default_rng(cfg["seed"])
    indices = sorted(rng.choice(len(dataset), size=min(n_examples, len(dataset)), replace=False).tolist())
    plot_lab_examples(dataset, indices, output_dir / "lab_examples.png")
    plot_augmentations(dataset, cfg, indices[0], output_dir / "augmentation_examples.png", seed=cfg["seed"])

    summary["example_ids"] = [dataset.ids[i] for i in indices]
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_findings(summary, output_dir / "findings.md")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", default=None, help="work folder with the image cache (default: from the config)")
    parser.add_argument("--output-dir", type=Path, default=None, help="default: <output_dir>/eda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    from src.training.train_scratch_resnet import seed_everything
    cfg = load_config(args.config, root=args.root, smoke=args.smoke)
    seed_everything(cfg["seed"])
    output_dir = args.output_dir or Path(cfg["output_dir"]) / "eda"
    summary = run(cfg, output_dir, args.batch_size, args.workers)
    print(json.dumps(summary, indent=2))
    print(f"Saved EDA to {output_dir}")


if __name__ == "__main__":
    main()
