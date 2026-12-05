"""Colorization output figures (Task 2.1). Drawing only; scores come from colorization_metrics.

    plot_triplets(L, pred_rgb, gt_rgb, ids, path)       rows: gray input | prediction | ground truth (+PSNR)
    plot_best_worst(results, fetch, path, k=6)          the k best and k worst images by PSNR
    plot_metric_comparison(runs_table, path)            bar chart of metrics across runs (runs.csv)

    # whole pipeline for one model on one split (default: the grayscale STUB, until Member 2's model exists)
    python -m src.visualization.colorization_figures --root /content/colorization --split validation

Any model with forward(L) -> ab can be passed to run_figures() from Python; nothing else changes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from src.data.color import l_to_gray_rgb, lab_to_rgb  # noqa: E402
from src.evaluation.colorization_metrics import (  # noqa: E402
    HIGHER_IS_BETTER, evaluate_model, psnr_per_image,
)

Fetch = Callable[[Sequence[str]], "tuple[torch.Tensor, torch.Tensor, torch.Tensor]"]
COMPARISON_METRICS = ("psnr", "ssim", "mae_255", "colorfulness_pred")
LABELS = {"psnr": "PSNR (dB) ↑", "ssim": "SSIM ↑", "mae": "MAE [0,1] ↓", "mae_255": "MAE (x255) ↓",
          "colorfulness_pred": "colorfulness of prediction"}


def _image(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()


def _species(image_id: str) -> str:
    return image_id.rsplit("_", 2)[0].replace("_", " ")


def select_indices(n_total: int, n: int, seed: int = 42) -> list[int]:
    """Fixed-seed choice of which images to show, so figures are reproducible."""
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(n_total, size=min(n, n_total), replace=False).tolist())


# ----------------------------------------------------------------------------- figures
def plot_triplets(L: torch.Tensor, pred_rgb: torch.Tensor, gt_rgb: torch.Tensor, ids: Sequence[str], path: Path,
                  n: int = 8, seed: int = 42, title: str = "") -> list[str]:
    """Rows of gray input | prediction | ground truth, PSNR of each prediction in its title.

    L: [B,1,H,W] scaled; pred_rgb, gt_rgb: [B,3,H,W] in [0, 1]. Shows n images chosen with a
    fixed seed from the B given. Returns the IDs shown.
    """
    chosen = select_indices(len(ids), n, seed)
    gray = l_to_gray_rgb(L[chosen])
    pred, gt = pred_rgb[chosen].float(), gt_rgb[chosen].float()
    psnr = psnr_per_image(pred.clamp(0, 1), gt.clamp(0, 1))
    fig, axes = plt.subplots(len(chosen), 3, figsize=(7.5, 2.5 * len(chosen)))
    axes = np.atleast_2d(axes)
    for row, index in enumerate(chosen):
        for col, (img, name) in enumerate(((gray[row], "gray input"), (pred[row], "prediction"), (gt[row], "ground truth"))):
            axes[row, col].imshow(_image(img))
            axes[row, col].axis("off")
            label = name if row == 0 else ""
            if col == 1:
                label = f"{label}\nPSNR {psnr[row]:.2f} dB".strip()
            if col == 2:
                label = f"{label}\n{_species(ids[index])}".strip()
            axes[row, col].set_title(label, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985 if title else 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return [ids[i] for i in chosen]


def best_worst_ids(results: pd.DataFrame, k: int = 6, metric: str = "psnr") -> tuple[list[str], list[str]]:
    """(best k IDs, best first; worst k IDs, worst first) by `metric`."""
    higher = HIGHER_IS_BETTER.get(metric, True)
    ordered = results.sort_values(metric, ascending=not higher, kind="mergesort")
    return ordered["id"].head(k).tolist(), ordered["id"].tail(k).iloc[::-1].tolist()


def plot_best_worst(results: pd.DataFrame, fetch: Fetch, path: Path, k: int = 6, metric: str = "psnr",
                    title: str = "") -> tuple[list[str], list[str]]:
    """The k best and k worst images by `metric` (columns), each as gray input / prediction / ground truth.

    results: per-image table with columns id and `metric` (from evaluate_model or MetricAccumulator.frame()).
    fetch(ids) -> (L, pred_rgb, gt_rgb) for those IDs (see make_fetcher).
    """
    best, worst = best_worst_ids(results, k, metric)
    scores = results.set_index("id")[metric]
    fig, axes = plt.subplots(6, k, figsize=(2.1 * k, 13.2))
    axes = np.asarray(axes).reshape(6, k)
    for block, (ids, name, color) in enumerate(((best, "BEST", "darkgreen"), (worst, "WORST", "darkred"))):
        L, pred, gt = fetch(ids)
        gray = l_to_gray_rgb(L)
        for col, image_id in enumerate(ids):
            for r, img in enumerate((gray[col], pred[col], gt[col])):
                axis = axes[3 * block + r, col]
                axis.imshow(_image(img))
                axis.set_xticks([])
                axis.set_yticks([])
                if r == 1:
                    axis.set_title(f"{metric} {scores[image_id]:.2f}", fontsize=8, color=color)
                if r == 2:
                    axis.set_xlabel(_species(image_id), fontsize=7)
            for r, row_name in enumerate(("gray input", "prediction", "ground truth")):
                if col == 0:
                    axes[3 * block + r, 0].set_ylabel(f"{name}\n{row_name}" if r == 0 else row_name,
                                                      fontsize=9, color=color if r == 0 else "black")
        for col in range(len(ids), k):
            for r in range(3):
                axes[3 * block + r, col].axis("off")
    fig.suptitle(title or f"{k} best (top) and {k} worst (bottom) images by {metric}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return best, worst


def plot_metric_comparison(runs_table: pd.DataFrame | str | Path, path: Path, split: str | None = "validation",
                           metrics: Sequence[str] = COMPARISON_METRICS) -> Path:
    """Bar chart of metrics across runs. runs_table: DataFrame or CSV with columns run, split and the metrics
    (outputs/colorization/runs.csv; Member 2 adds one row per model). The grayscale baseline is hatched,
    and the ground-truth colorfulness is drawn as a dashed line for reference."""
    table = pd.read_csv(runs_table) if isinstance(runs_table, (str, Path)) else runs_table.copy()
    missing = {"run", *metrics} - set(table.columns)
    if missing:
        raise ValueError(f"runs table is missing columns {sorted(missing)}")
    if split is not None and "split" in table.columns:
        table = table[table["split"] == split]
    if table.empty:
        raise ValueError(f"No runs for split {split!r}")
    runs = table["run"].tolist()
    colors = ["#bdbdbd" if "baseline" in r else plt.cm.tab10(i % 10) for i, r in enumerate(runs)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 4.2))
    for axis, metric in zip(np.atleast_1d(axes), metrics):
        bars = axis.bar(range(len(runs)), table[metric], color=colors, edgecolor="black", linewidth=0.6)
        for bar, run, value in zip(bars, runs, table[metric]):
            if "baseline" in run:
                bar.set_hatch("//")
            axis.annotate(f"{value:.3g}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          ha="center", va="bottom", fontsize=8)
        if metric == "colorfulness_pred" and "colorfulness_gt" in table.columns:
            axis.axhline(table["colorfulness_gt"].mean(), color="black", ls="--", lw=1, label="ground truth")
            axis.legend(fontsize=8)
        axis.set_xticks(range(len(runs)))
        axis.set_xticklabels(runs, rotation=30, ha="right", fontsize=8)
        axis.set_title(LABELS.get(metric, metric), fontsize=10)
    fig.suptitle(f"Colorization metrics per run ({split or 'all splits'})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)


# ----------------------------------------------------------------------------- pipeline
def make_fetcher(dataset, model: nn.Module | Callable, device: torch.device | str = "cpu") -> Fetch:
    """fetch(ids) -> (L, pred_rgb, gt_rgb) on the CPU for those image IDs of `dataset`."""
    position = {image_id: i for i, image_id in enumerate(dataset.ids)}
    device = torch.device(device)

    @torch.no_grad()
    def fetch(ids: Sequence[str]):
        items = [dataset[position[i]] for i in ids]
        L = torch.stack([item["L"] for item in items]).to(device)
        ab = torch.stack([item["ab"] for item in items]).to(device)
        pred = lab_to_rgb(L, model(L))
        return L.cpu(), pred.cpu(), lab_to_rgb(L, ab).cpu()

    return fetch


def run_figures(cfg: dict, split: str, model: nn.Module | Callable, run_name: str, device: torch.device | str = "cpu",
                n: int = 8, k: int = 6, sources: dict | None = None, max_batches: int | None = None) -> dict:
    """Score `model` on `split`, then save triplets.png, best_worst.png and per_image_<split>.csv
    under outputs/colorization/figures/<run_name>/, and metric_comparison.png from runs.csv."""
    from src.data.colorization_dataset import ColorizationDataset, make_loader

    if isinstance(model, nn.Module):
        model = model.to(device).eval()
    out = Path(cfg["output_dir"]) / "figures" / run_name
    out.mkdir(parents=True, exist_ok=True)
    dataset = ColorizationDataset(split, cfg, sources=sources, augment=False)
    summary, results = evaluate_model(model, make_loader(split, cfg, dataset=dataset, shuffle=False), device,
                                      max_batches=max_batches)
    results.round(5).to_csv(out / f"per_image_{split}.csv", index=False)
    fetch = make_fetcher(dataset, model, device)

    shown = [results["id"].iloc[i] for i in select_indices(len(results), n, cfg["seed"])]
    L, pred, gt = fetch(shown)
    plot_triplets(L, pred, gt, shown, out / f"triplets_{split}.png", n=n, seed=cfg["seed"],
                  title=f"{run_name} on {split}: mean PSNR {summary['psnr']:.2f} dB")
    best, worst = plot_best_worst(results, fetch, out / f"best_worst_{split}.png", k=min(k, len(results)),
                                  title=f"{run_name} on {split}: best and worst images by PSNR")
    runs_csv = Path(cfg["output_dir"]) / "runs.csv"
    comparison = None
    if runs_csv.is_file():
        try:
            comparison = plot_metric_comparison(runs_csv, Path(cfg["output_dir"]) / "figures" / f"metric_comparison_{split}.png", split)
        except ValueError as error:   # no rows for this split yet
            print(f"Skipping metric comparison: {error}")
    return {"summary": summary, "shown": shown, "best": best, "worst": worst, "out_dir": str(out),
            "comparison": None if comparison is None else str(comparison)}


def main() -> None:
    from src.data.colorization_source import DEFAULT_CONFIG, load_config
    from src.models.colorization_stub import GrayscaleStub
    from src.training.train_scratch_resnet import seed_everything

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", default=None)
    parser.add_argument("--split", default="validation", choices=["validation", "val", "test"],
                        help="validation for development; test only for the final report of a chosen model")
    parser.add_argument("--model", default="grayscale", choices=["grayscale"],
                        help="only the stub for now; pass Member 2's model to run_figures() from Python")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, root=args.root, smoke=args.smoke)
    seed_everything(cfg["seed"])
    result = run_figures(cfg, args.split, GrayscaleStub(), "grayscale_stub", args.device, args.n, args.k)
    print({key: value for key, value in result.items() if key != "summary"})
    print("summary:", {k: round(v, 4) if isinstance(v, float) else v for k, v in result["summary"].items()})


if __name__ == "__main__":
    main()
