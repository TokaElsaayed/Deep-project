"""Training curves and the experiment comparison for Task 2.1 colorization (Member 2). Matplotlib only.

Reads only what every training run already wrote to its run folder (history.csv, config.yaml),
so it works on the Drive folders long after the Colab session that trained them is gone.

    # all runs under one folder (Colab: the run folders on Drive)
    python -m src.visualization.colorization_curves --runs-root /content/drive/MyDrive/dl_project/checkpoints/colorization/m2

Writes to outputs/colorization/figures/m2_comparison/ (or --out):
    curves_<run>.png               train vs validation loss + validation PSNR, SSIM, colorfulness per epoch
    comparison_curves_validation.png   every run's validation curves on the same axes
    comparison_validation.png      bar chart of each run's best epoch (Member 1's plot_metric_comparison)
    comparison_validation.csv/.md  the same numbers as a table, with the grayscale lower bound
All numbers are VALIDATION numbers: the test split is used once, for the final model only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # no window: works on Colab, servers and in tests
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from src.evaluation.colorization_metrics import ALL_KEYS
from src.visualization.colorization_figures import plot_metric_comparison

ROOT = Path(__file__).resolve().parents[2]
GRAYSCALE_JSON = ROOT / "outputs/colorization/grayscale_baseline.json"   # Member 1's lower bound
DEFAULT_OUT = ROOT / "outputs/colorization/figures/m2_comparison"
HIGHER_IS_BETTER = {"val_psnr", "val_ssim"}


def grayscale_bound(split: str = "validation") -> dict | None:
    """Member 1's grayscale lower bound (ab = 0) for a split, or None if the file is missing."""
    if not GRAYSCALE_JSON.is_file():
        return None
    return json.loads(GRAYSCALE_JSON.read_text(encoding="utf-8"))["splits"].get(split)


def plot_training_curves(history: pd.DataFrame | str | Path, path: Path, title: str = "") -> Path:
    """2x2 figure: train vs validation loss, validation PSNR, SSIM and colorfulness per epoch."""
    h = pd.read_csv(history) if isinstance(history, (str, Path)) else history
    gray = grayscale_bound()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    ax = axes[0, 0]
    ax.plot(h["epoch"], h["train_loss"], "o-", ms=3, label="train")
    ax.plot(h["epoch"], h["val_loss"], "o-", ms=3, label="validation")
    ax.set_title("Loss (the training objective)")
    ax.legend()
    for ax, key, label in [(axes[0, 1], "val_psnr", "Validation PSNR (dB) ↑"),
                           (axes[1, 0], "val_ssim", "Validation SSIM ↑")]:
        ax.plot(h["epoch"], h[key], "o-", ms=3, color="tab:green", label="model")
        if gray:
            ax.axhline(gray[key.removeprefix("val_")], color="gray", ls="--", lw=1, label="grayscale lower bound")
        ax.set_title(label)
        ax.legend(fontsize=8)
    ax = axes[1, 1]
    ax.plot(h["epoch"], h["val_colorfulness_pred"], "o-", ms=3, color="tab:purple", label="prediction")
    ax.axhline(h["val_colorfulness_gt"].iloc[-1], color="black", ls="--", lw=1, label="real photos")
    ax.set_title("Validation colorfulness (closer to real is better)")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def find_runs(runs_root: Path) -> dict[str, Path]:
    """{run name: run folder} for every finished-or-running folder with a history.csv (smoke runs skipped)."""
    runs = {}
    for history in sorted(Path(runs_root).rglob("history.csv")):
        config = yaml.safe_load((history.parent / "config.yaml").read_text(encoding="utf-8"))
        if not history.parent.name.endswith("-smoke"):
            runs[config["run_name"]] = history.parent
    return runs


def best_row(run_dir: Path) -> pd.Series:
    """The epoch the run itself selected as best.pt (same rule as the trainer: train.select_by)."""
    h = pd.read_csv(run_dir / "history.csv")
    select_by = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))["train"]["select_by"]
    index = h[select_by].idxmax() if select_by in HIGHER_IS_BETTER else h[select_by].idxmin()
    return h.loc[index]


def describe(config: dict) -> str:
    """Short human-readable setting, e.g. 'scratch_resnet, frozen, l1'."""
    model = config["model"]
    return (f"{model['encoder']}, {'frozen' if model['freeze_encoder'] else 'fine-tuned'}, "
            f"{config['loss']['name']}" + (f" (w={config['loss']['perceptual_weight']})"
                                           if "perceptual_weight" in config["loss"] else ""))


def comparison_table(runs: dict[str, Path]) -> pd.DataFrame:
    """One row per run (its best epoch on validation) + the grayscale lower bound, in runs.csv's format."""
    rows = []
    gray = grayscale_bound()
    if gray:
        rows.append({"run": "grayscale_baseline", "split": "validation", **{k: gray[k] for k in ALL_KEYS},
                     "n_images": gray["n_images"], "notes": "ab = 0; lower bound (Member 1)"})
    for name, run_dir in runs.items():
        config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        best = best_row(run_dir)
        epochs = len(pd.read_csv(run_dir / "history.csv"))
        rows.append({"run": name, "split": "validation", **{k: best[f"val_{k}"] for k in ALL_KEYS},
                     "n_images": int(best["val_n_images"]),
                     "notes": f"{describe(config)}; best epoch {int(best['epoch'])} of {epochs}; "
                              f"tag {config['run_type']}"})
    return pd.DataFrame(rows)


def plot_comparison_curves(runs: dict[str, Path], path: Path) -> Path:
    """Every run's validation PSNR, MAE and colorfulness per epoch on shared axes."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    gray = grayscale_bound()
    for name, run_dir in runs.items():
        h = pd.read_csv(run_dir / "history.csv")
        for ax, key in zip(axes, ("val_psnr", "val_mae", "val_colorfulness_pred")):
            ax.plot(h["epoch"], h[key], "o-", ms=2, label=name.split("/")[-1])
    titles = {"val_psnr": "Validation PSNR (dB) ↑", "val_mae": "Validation MAE ↓",
              "val_colorfulness_pred": "Validation colorfulness (real photos dashed)"}
    for ax, key in zip(axes, titles):
        if gray and key != "val_colorfulness_pred":
            ax.axhline(gray[key.removeprefix("val_")], color="gray", ls="--", lw=1, label="grayscale")
        if key == "val_colorfulness_pred" and gray:
            ax.axhline(gray["colorfulness_gt"], color="black", ls="--", lw=1, label="real photos")
        ax.set_title(titles[key])
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def markdown_table(table: pd.DataFrame) -> str:
    """A DataFrame as a Markdown table (for the report), without extra packages."""
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def compare_runs(runs_root: Path, out: Path = DEFAULT_OUT) -> pd.DataFrame:
    """All figures and tables for the runs under runs_root (see the module docstring)."""
    runs = find_runs(runs_root)
    if not runs:
        raise FileNotFoundError(f"No run folders with history.csv under {runs_root}")
    out.mkdir(parents=True, exist_ok=True)
    for name, run_dir in runs.items():
        plot_training_curves(run_dir / "history.csv", out / f"curves_{name.split('/')[-1]}.png", title=name)
    plot_comparison_curves(runs, out / "comparison_curves_validation.png")
    table = comparison_table(runs)
    table.round(5).to_csv(out / "comparison_validation.csv", index=False)
    (out / "comparison_validation.md").write_text(markdown_table(table.round(4)), encoding="utf-8")
    plot_metric_comparison(table, out / "comparison_validation.png", "validation")
    print(table.round(4).to_string(index=False))
    print(f"Figures and tables: {out}")
    return table


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, required=True, help="folder that contains the run folders")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    compare_runs(args.runs_root, args.out)


if __name__ == "__main__":
    main()
