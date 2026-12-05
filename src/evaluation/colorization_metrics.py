"""Colorization metrics (Task 2.1) and the grayscale lower bound.

    from src.evaluation.colorization_metrics import evaluate, evaluate_model
    scores = evaluate(pred_rgb, target_rgb)        # RGB in [0, 1] from src.data.color.lab_to_rgb
    scores["psnr"], scores["ssim"], scores["mae"]   # dataset means; scores["per_image"] has every image

    python -m src.evaluation.colorization_metrics --root /content/colorization   # grayscale baseline, val + test

Every score is computed PER IMAGE and then averaged over images (each image counts equally,
whatever its content). Both inputs must be RGB in [0, 1] produced by lab_to_rgb, so a prediction
and its ground truth are converted back to RGB in exactly the same way.

The metrics
-----------
PSNR  (peak signal-to-noise ratio, dB, HIGHER is better)
    10 * log10(1 / MSE) with data_range = 1.0, MSE over all pixels and the 3 channels.
    Measures pixel-wise closeness. Weakness: it rewards safe, grayish or average colors. A wrong
    but saturated color (red instead of blue) costs far more than a dull gray guess, so a model
    that never commits to a color can score a high PSNR while looking colorless.
    Identical images give MSE = 0; MSE is clamped at 1e-10, so the maximum is 100 dB (finite, so
    dataset means stay defined).
SSIM  (structural similarity, -1..1, HIGHER is better; 1 = identical)
    Wang et al. (2004): compares local means, contrast and correlation in 11x11 Gaussian windows
    (sigma 1.5), per channel, then averaged. Measures whether local structure is preserved.
    Weakness: in colorization the structure is carried mostly by L, which the model receives
    unchanged, so SSIM is high for almost any output, including the gray image, and is weak at
    telling color quality apart.
MAE   (mean absolute error on RGB in [0, 1], LOWER is better; also reported x255 as `mae_255`)
    Average absolute difference per pixel and channel. Easy to read: mae_255 = 10 means the color
    is off by 10 intensity levels on average. Weakness: like PSNR, it favors the median color and
    does not tell whether the output looks colorful.
Colorfulness (Hasler & Suesstrunk 2003; extras `colorfulness_pred`, `colorfulness_gt`)
    Not a similarity score: it says how colorful the prediction is compared with the ground truth.
    It exposes the PSNR weakness: the gray image has colorfulness 0.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.color import lab_to_rgb

METRIC_KEYS = ("psnr", "ssim", "mae")                       # the agreed, fixed keys
EXTRA_KEYS = ("mae_255", "colorfulness_pred", "colorfulness_gt")
ALL_KEYS = METRIC_KEYS + EXTRA_KEYS
MSE_FLOOR = 1e-10                                            # -> PSNR at most 100 dB
SSIM_KERNEL, SSIM_SIGMA = 11, 1.5
HIGHER_IS_BETTER = {"psnr": True, "ssim": True, "mae": False, "mae_255": False}


# ----------------------------------------------------------------------------- per-image scores
def _check(pred_rgb: torch.Tensor, target_rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if pred_rgb.shape != target_rgb.shape or pred_rgb.dim() != 4 or pred_rgb.shape[1] != 3:
        raise ValueError(f"Expected two [B,3,H,W] tensors of equal shape, got {tuple(pred_rgb.shape)} "
                         f"and {tuple(target_rgb.shape)}")
    pred, target = pred_rgb.float(), target_rgb.float()
    for name, tensor in (("pred_rgb", pred), ("target_rgb", target)):
        if tensor.min() < -1e-4 or tensor.max() > 1 + 1e-4:
            raise ValueError(f"{name} must be RGB in [0, 1] (use lab_to_rgb); got [{tensor.min():.3f}, {tensor.max():.3f}]")
    return pred.clamp(0, 1), target.clamp(0, 1)


def psnr_per_image(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = (pred - target).pow(2).flatten(1).mean(1).clamp_min(MSE_FLOOR)
    return 10.0 * torch.log10(1.0 / mse)


def ssim_per_image(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    try:  # the image submodule avoids torchmetrics' deprecation warning for `torchmetrics.functional`
        from torchmetrics.functional.image import structural_similarity_index_measure
    except ImportError:  # pragma: no cover - older torchmetrics
        from torchmetrics.functional import structural_similarity_index_measure

    return structural_similarity_index_measure(
        pred, target, data_range=1.0, kernel_size=SSIM_KERNEL, sigma=SSIM_SIGMA, reduction="none")


def mae_per_image(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().flatten(1).mean(1)


def colorfulness(rgb: torch.Tensor) -> torch.Tensor:
    """Hasler & Suesstrunk (2003) colorfulness per image, RGB [B,3,H,W] in [0, 1].

    rg = R - G, yb = (R + G)/2 - B on a 0-255 scale; M = sqrt(sd_rg^2 + sd_yb^2) + 0.3 sqrt(mean_rg^2 + mean_yb^2).
    0 = gray; about 33 = "moderately colorful"; above 59 = "quite colorful".
    """
    rgb = rgb.float() * 255.0
    rg = rgb[:, 0] - rgb[:, 1]
    yb = 0.5 * (rgb[:, 0] + rgb[:, 1]) - rgb[:, 2]
    spread = torch.sqrt(rg.flatten(1).var(1, unbiased=False) + yb.flatten(1).var(1, unbiased=False))
    mean = torch.sqrt(rg.flatten(1).mean(1) ** 2 + yb.flatten(1).mean(1) ** 2)
    return spread + 0.3 * mean


def per_image_metrics(pred_rgb: torch.Tensor, target_rgb: torch.Tensor) -> dict[str, torch.Tensor]:
    """Every metric for every image in the batch, as CPU tensors of shape [B]."""
    pred, target = _check(pred_rgb, target_rgb)
    mae = mae_per_image(pred, target)
    scores = {
        "psnr": psnr_per_image(pred, target),
        "ssim": ssim_per_image(pred, target),
        "mae": mae,
        "mae_255": mae * 255.0,
        "colorfulness_pred": colorfulness(pred),
        "colorfulness_gt": colorfulness(target),
    }
    return {key: value.detach().float().cpu() for key, value in scores.items()}


# ----------------------------------------------------------------------------- aggregation
class MetricAccumulator:
    """Collects per-image scores over batches; result() averages per image, then over the dataset."""

    def __init__(self):
        self.ids: list[str] = []
        self.values: dict[str, list[float]] = {key: [] for key in ALL_KEYS}

    def update(self, pred_rgb: torch.Tensor, target_rgb: torch.Tensor, ids: list[str] | None = None) -> dict:
        scores = per_image_metrics(pred_rgb, target_rgb)
        batch = len(scores["psnr"])
        start = len(self.ids)
        self.ids.extend(list(ids) if ids is not None else [str(start + i) for i in range(batch)])
        for key in ALL_KEYS:
            self.values[key].extend(scores[key].tolist())
        return scores

    def frame(self) -> pd.DataFrame:
        """One row per image: id + every metric (for best/worst cases)."""
        return pd.DataFrame({"id": self.ids, **self.values})

    def result(self) -> dict:
        if not self.ids:
            raise ValueError("No images were scored.")
        summary = {key: float(torch.tensor(self.values[key], dtype=torch.float64).mean()) for key in ALL_KEYS}
        summary["n_images"] = len(self.ids)
        summary["per_image"] = {"id": list(self.ids), **{key: list(v) for key, v in self.values.items()}}
        return summary


def evaluate(pred_rgb: torch.Tensor, target_rgb: torch.Tensor, ids: list[str] | None = None) -> dict:
    """Scores for a batch of predictions. Keys: psnr, ssim, mae (agreed), plus mae_255,
    colorfulness_pred, colorfulness_gt, n_images, and per_image (lists, one value per image)."""
    accumulator = MetricAccumulator()
    accumulator.update(pred_rgb, target_rgb, ids)
    return accumulator.result()


def summary_only(scores: dict) -> dict:
    """Drop the per-image lists (for JSON reports and trackers)."""
    return {key: value for key, value in scores.items() if key != "per_image"}


# ----------------------------------------------------------------------------- models
@torch.no_grad()
def evaluate_model(model: nn.Module | Callable, loader: DataLoader, device: torch.device | str = "cpu",
                   max_batches: int | None = None) -> tuple[dict, pd.DataFrame]:
    """Run model(L) -> ab over a loader of {"L", "ab", "id"} batches and score it.

    Prediction and ground truth both go back to RGB through lab_to_rgb with the SAME L, so only
    the predicted colors differ. Returns (summary dict, per-image DataFrame).
    """
    device = torch.device(device)
    if isinstance(model, nn.Module):
        model = model.to(device).eval()
    accumulator = MetricAccumulator()
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        L = batch["L"].to(device, non_blocking=True)
        ab_true = batch["ab"].to(device, non_blocking=True)
        ab_pred = model(L)
        if ab_pred.shape != ab_true.shape:
            raise ValueError(f"model(L) returned {tuple(ab_pred.shape)}, expected {tuple(ab_true.shape)}")
        accumulator.update(lab_to_rgb(L, ab_pred), lab_to_rgb(L, ab_true), list(batch["id"]))
    return summary_only(accumulator.result()), accumulator.frame()


# ----------------------------------------------------------------------------- runs table
RUNS_COLUMNS = ["run", "split", *ALL_KEYS, "n_images", "notes"]


def update_runs_table(path: Path, run: str, split: str, summary: dict, notes: str = "") -> pd.DataFrame:
    """Insert or replace the (run, split) row of the comparison table Member 2 extends."""
    path = Path(path)
    table = pd.read_csv(path) if path.is_file() else pd.DataFrame(columns=RUNS_COLUMNS)
    table = table[~((table["run"] == run) & (table["split"] == split))]
    row = {"run": run, "split": split, **{k: summary.get(k) for k in ALL_KEYS},
           "n_images": summary.get("n_images"), "notes": notes}
    new = pd.DataFrame([row], columns=RUNS_COLUMNS)
    table = new if table.empty else pd.concat([table, new], ignore_index=True)[RUNS_COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.4f")
    return table


# ----------------------------------------------------------------------------- grayscale baseline
def grayscale_baseline(split: str, cfg: dict, device: torch.device | str = "cpu", sources: dict | None = None,
                       batch_size: int | None = None) -> tuple[dict, pd.DataFrame]:
    """Score the gray image itself (L with ab = 0) against the ground truth on `split`.

    The lower bound every colorization model must beat. Uses the evaluation crop (no augmentation).
    """
    from src.data.colorization_dataset import ColorizationDataset, make_loader
    from src.models.colorization_stub import GrayscaleStub

    dataset = ColorizationDataset(split, cfg, sources=sources, augment=False)
    loader = make_loader(split, cfg, dataset=dataset, batch_size=batch_size, shuffle=False)
    return evaluate_model(GrayscaleStub(), loader, device)


def main() -> None:
    from src.data.colorization_source import DEFAULT_CONFIG, load_config
    from src.tracking import get_tracker
    from src.training.train_scratch_resnet import seed_everything

    parser = argparse.ArgumentParser(description="Grayscale baseline (ab = 0) on validation and test.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", default=None)
    parser.add_argument("--splits", nargs="+", default=["validation", "test"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--tracker", default="none", help="none | mlflow | wandb")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, root=args.root, smoke=args.smoke)
    seed_everything(cfg["seed"])
    out = Path(cfg["output_dir"])
    tracker = get_tracker(args.tracker, experiment="cub200-colorization")
    report = {"model": "grayscale baseline (ab = 0)", "image_size": cfg["image_size"],
              "note": "Lower bound: the input gray image scored as a prediction. Per-image mean.", "splits": {}}
    with tracker.run("grayscale_baseline", tags={"task": "colorization", "smoke": str(args.smoke)}):
        tracker.log_params({"model": "GrayscaleStub", "image_size": cfg["image_size"], "splits": ",".join(args.splits)})
        for split in args.splits:
            summary, frame = grayscale_baseline(split, cfg, args.device, batch_size=args.batch_size)
            report["splits"][split] = summary
            (out / "baseline").mkdir(parents=True, exist_ok=True)
            frame.round(5).to_csv(out / "baseline" / f"grayscale_per_image_{split}.csv", index=False)
            update_runs_table(out / "runs.csv", "grayscale_baseline", split, summary,
                              notes="ab = 0; lower bound")
            tracker.log_metrics({f"{split}_{k}": v for k, v in summary.items() if k in ALL_KEYS})
            print(f"{split:<10s} " + "  ".join(f"{k} {summary[k]:.4f}" for k in ALL_KEYS) + f"  (n = {summary['n_images']})")
        (out / "grayscale_baseline.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out / 'grayscale_baseline.json'} and {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
