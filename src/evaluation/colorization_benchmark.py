"""Final TEST evaluation of the chosen colorization model + the Zhang et al. benchmark (Member 2).

The test split is used ONCE, for the final model chosen on validation (team plan, section 7).
This script refuses to run a second time for the same run unless --again is given (and then the
second run must be reported as such).

Fair comparison (team plan section 7, requirements section 7): every model gets
    - the same 5,790 test images of splits.csv (Member 1's dataset: short side 144, center crop 128),
    - the same L channel, and its predicted ab is put back together with that same L,
    - the same metrics (Member 1's evaluate_model: RGB in [0,1] after lab_to_rgb, mean per image).
The only difference: Zhang's networks were built for 256x256 inputs (their demo resizes to 256), so
L is upsampled 128 -> 256 (bicubic) before their network and their ab is resized back to 128.
This is stated next to their scores in the table.

    # Colab: clone Zhang's code once (BSD-2 license):  git clone https://github.com/richzhang/colorization /content/zhang
    python -m src.evaluation.colorization_benchmark --config configs/<final run>.yaml \\
        --data-root /content/colorization --checkpoint-root /content/drive/MyDrive/dl_project/checkpoints \\
        --zhang-repo /content/zhang --tracking-root /content/tracking
    python -m src.evaluation.colorization_benchmark --config configs/colorization.yaml --smoke   # pipeline check

Writes outputs/colorization/benchmark/ (benchmark_test.csv/.md, comparison_test.png, examples_test.png,
per-image CSVs) and adds one "test" row per model to outputs/colorization/runs.csv.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from src.data.color import AB_SCALE, L_CENTER, L_HALF_RANGE, l_to_gray_rgb, lab_to_rgb
from src.data.colorization_dataset import ColorizationDataset, make_loader
from src.data.colorization_source import load_config as load_data_config
from src.evaluation.colorization_metrics import ALL_KEYS, evaluate_model, update_runs_table
from src.models.colorization_unet import build_colorization_model
from src.tracking import get_tracker
from src.training.train_colorization import count_parameters, encoder_identity, git_commit, repo_path, sha256
from src.training.train_scratch_resnet import seed_everything
from src.visualization.colorization_curves import grayscale_bound, markdown_table
from src.visualization.colorization_figures import _image, _species, plot_metric_comparison, select_indices

ZHANG_MODELS = ("eccv16", "siggraph17")
ZHANG_INPUT_SIZE = 256
ZHANG_REPO_URL = "https://github.com/richzhang/colorization"
MARKER = "test_evaluated.json"   # written into the run folder: the test split was used for this run


# ----------------------------------------------------------------------------- Zhang et al.
class ZhangColorizer(nn.Module):
    """Wraps a Zhang et al. network so it has OUR interface: forward(L in [-1,1]) -> ab in [-1,1].

    Their networks take the raw Lab L channel (0..100) and return raw ab (about -110..110); they do
    their own normalization inside (base_color.py: l_cent 50, l_norm 100, ab_norm 110).
    """

    def __init__(self, net: nn.Module, input_size: int = ZHANG_INPUT_SIZE, chunk_size: int = 8):
        super().__init__()
        self.net = net.eval()
        self.input_size = input_size
        # Their networks at 256x256 are big: SIGGRAPH17 on 64 images at once needs more than a T4's
        # 15 GB. So each batch goes through in chunks of 8 images. The result is the same, only slower.
        self.chunk_size = chunk_size

    @torch.no_grad()
    def forward(self, L: torch.Tensor) -> torch.Tensor:
        return torch.cat([self._colorize(chunk) for chunk in L.split(self.chunk_size)])

    def _colorize(self, L: torch.Tensor) -> torch.Tensor:
        L_raw = L.float() * L_HALF_RANGE + L_CENTER                                    # [-1,1] -> 0..100
        L_big = F.interpolate(L_raw, size=(self.input_size, self.input_size), mode="bicubic",
                              align_corners=False).clamp(0, 100)                      # 128 -> 256
        ab_raw = self.net(L_big)                                                       # raw ab, 256x256
        ab = F.interpolate(ab_raw, size=L.shape[-2:], mode="bilinear", align_corners=False,
                           antialias=True)                                             # back to 128
        return (ab / AB_SCALE).clamp(-1, 1)                                            # our ab scale


def load_zhang(name: str, repo: Path) -> nn.Module:
    """Zhang's pretrained network from a clone of their repository (it is not pip-installable).
    Their code downloads the weights (fixed URL, hash-checked) on first use."""
    if name not in ZHANG_MODELS:
        raise ValueError(f"Unknown Zhang model {name!r}; available: {ZHANG_MODELS}")
    sys.path.insert(0, str(Path(repo).resolve()))
    colorizers = importlib.import_module("colorizers")
    return getattr(colorizers, name)(pretrained=True).eval()


# ----------------------------------------------------------------------------- test once
def check_not_evaluated(checkpoint: Path, again: bool = False) -> None:
    """Refuse a second test evaluation of the same run (team plan: test once per final model)."""
    marker = Path(checkpoint).parent / MARKER
    if marker.exists() and not again:
        raise RuntimeError(f"{marker} exists: this run was already scored on the test split "
                           f"({marker.read_text(encoding='utf-8').strip()}). The test set is used once per final "
                           "model. Use --again only if you must, and report that it was a second evaluation.")


# ----------------------------------------------------------------------------- figures
@torch.no_grad()
def plot_examples(dataset: ColorizationDataset, models: dict[str, nn.Module], path: Path, n: int = 6,
                  seed: int = 42, device: torch.device | str = "cpu") -> Path:
    """Fixed-seed test images (not cherry-picked): gray input | each model | ground truth."""
    indices = select_indices(len(dataset), n, seed)
    items = [dataset[i] for i in indices]
    L = torch.stack([item["L"] for item in items]).to(device)
    ab = torch.stack([item["ab"] for item in items]).to(device)
    columns = {"gray input": l_to_gray_rgb(L)}
    for name, model in models.items():
        columns[name] = lab_to_rgb(L, model(L).float())
    columns["ground truth"] = lab_to_rgb(L, ab)
    fig, axes = plt.subplots(len(items), len(columns), figsize=(2.3 * len(columns), 2.4 * len(items)),
                             squeeze=False)
    for row, item in enumerate(items):
        for col, (title, images) in enumerate(columns.items()):
            axes[row, col].imshow(_image(images[row]))
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(title, fontsize=9)
        axes[row, 0].text(-5, 64, _species(item["id"]), rotation=90, va="center", ha="right", fontsize=7)
    fig.suptitle(f"Test images chosen with seed {seed} (not cherry-picked)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- the evaluation
def run_test_evaluation(config_path: Path, checkpoint: Path | None = None, data_root: str | None = None,
                        checkpoint_root: Path | None = None, zhang_repo: Path | None = None,
                        zhang_models=ZHANG_MODELS, smoke: bool = False, device: str | None = None,
                        tracker_backend: str | None = None, tracking_root: Path | None = None,
                        out_dir: Path | None = None, again: bool = False) -> dict:
    """Score the final model (and Zhang's models) on the test split. Returns {name: summary}."""
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed_everything(config["seed"])
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    overrides = dict(config["data"].get("overrides") or {})
    if smoke:
        overrides["loader"] = {**overrides.get("loader", {}), "num_workers": 0}
        if config["smoke"].get("batch_size"):   # optional: a smaller batch so --smoke fits in a laptop's RAM
            overrides["loader"]["batch_size"] = config["smoke"]["batch_size"]
    data_cfg = load_data_config(repo_path(config["data"]["config"]), overrides=overrides, root=data_root,
                                smoke=smoke)
    out = Path(out_dir or Path(data_cfg["output_dir"]) / "benchmark")
    out.mkdir(parents=True, exist_ok=True)
    max_batches = config["smoke"]["max_batches"] if smoke else None
    model_cfg = config["model"]

    # ---- our final model: best.pt of the chosen run (selected on VALIDATION during training)
    run_name = config["run_name"]
    if checkpoint is None and not smoke:
        root = Path(checkpoint_root) if checkpoint_root else repo_path(config["output"]["checkpoint_root"])
        checkpoint = root / run_name / "best.pt"
    if checkpoint is not None:
        if not smoke:
            check_not_evaluated(Path(checkpoint), again)
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        ours = build_colorization_model(model_cfg["encoder"], None, model_cfg["freeze_encoder"],
                                        model_cfg["decoder_last_channels"], device, pretrained=False)
        ours.load_state_dict(state["model_state_dict"])
        ours_note = f"best epoch {state['best']['epoch']} on validation; {checkpoint}"
    else:   # --smoke without a checkpoint: random weights, a pipeline check only
        ours = build_colorization_model(model_cfg["encoder"], None, model_cfg["freeze_encoder"],
                                        model_cfg["decoder_last_channels"], device, pretrained=False)
        ours_note = "SMOKE: random weights"
    ours_name = run_name.split("/")[-1] + (" (smoke)" if smoke else "")
    models = {ours_name: ours.to(device).eval()}
    details = {ours_name: {"input_size": 128, "trained_on": "CUB train split (5,088 images)",
                           "params": count_parameters(ours), "notes": ours_note}}

    # ---- Zhang et al. (optional; needs a clone of their repository)
    if zhang_repo is not None:
        for name in zhang_models:
            net = load_zhang(name, zhang_repo)
            models[f"zhang-{name}"] = ZhangColorizer(net).to(device)
            details[f"zhang-{name}"] = {"input_size": "128 upsampled to 256", "trained_on": "ImageNet (1.3M images)",
                                        "params": count_parameters(net),
                                        "notes": f"pretrained weights from {ZHANG_REPO_URL} (ECCV16 / SIGGRAPH17)"}
    elif not smoke:
        print("No --zhang-repo: scoring only our model (no benchmark rows).")

    # ---- score every model on the same test loader
    dataset = ColorizationDataset("test", data_cfg, augment=False)
    loader = make_loader("test", data_cfg, dataset=dataset, shuffle=False)
    tracking = config["tracking"]
    tracker = get_tracker(tracker_backend or tracking["backend"], experiment=tracking["experiment"],
                          root=tracking_root or (repo_path(tracking["root"]) if tracking.get("root") else None))
    common = {"git_commit": git_commit(), "splits_sha256": sha256(Path(data_cfg["splits"])), "split": "test",
              "image_size": data_cfg["image_size"], "seed": config["seed"], "smoke": smoke}
    # Which weights are scored: the encoder the run started from, and the exact checkpoint file.
    identity = {"encoder_sha256": encoder_identity(model_cfg)[1],
                "checkpoint_sha256": sha256(Path(checkpoint)) if checkpoint is not None else None}
    summaries = {}
    for name, model in models.items():
        start = time.time()
        if device.type == "cuda":
            torch.cuda.empty_cache()   # give the next model the memory the previous one left cached
        summary, per_image = evaluate_model(model, loader, device, max_batches=max_batches)
        summaries[name] = summary
        safe = name.replace(" ", "_").replace("(", "").replace(")", "")
        per_image.round(5).to_csv(out / f"per_image_test_{safe}.csv", index=False)
        print(f"{name:28s} PSNR {summary['psnr']:.2f}  SSIM {summary['ssim']:.3f}  MAE {summary['mae']:.4f}  "
              f"colorfulness {summary['colorfulness_pred']:.1f}/{summary['colorfulness_gt']:.1f}  "
              f"({summary['n_images']} images, {time.time() - start:.0f}s)")
        is_ours = name == ours_name
        tags = {"task": "colorization", "member": "m2", "split": "test",
                "type": "smoke-test" if smoke else ("final" if is_ours else "experiment")}
        if not is_ours:
            tags["benchmark"] = "zhang"
        tracker_name = (f"{run_name}-test" if is_ours else f"colorization/m2/{name}-test") + ("-smoke" if smoke else "")
        with tracker.run(tracker_name, tags=tags):
            tracker.log_params({**common, **details[name], "model": name,
                                **({"config": config, "checkpoint": str(checkpoint), **identity} if is_ours
                                   else {"encoder_sha256": "none: Zhang et al.'s own network"})})
            tracker.log_metrics({f"test_{key}": summary[key] for key in (*ALL_KEYS, "n_images")})
        update_runs_table(Path(data_cfg["output_dir"]) / "runs.csv", tracker_name, "test", summary,
                          notes=f"{details[name]['notes']}; input {details[name]['input_size']}")

    # ---- the benchmark table (with the grayscale lower bound) and figures
    rows = []
    gray = grayscale_bound("test")
    if gray and not smoke:
        rows.append({"run": "grayscale_baseline", **{k: gray[k] for k in ALL_KEYS}, "n_images": gray["n_images"],
                     "input_size": 128, "trained_on": "-", "params": 0, "notes": "ab = 0; lower bound (Member 1)"})
    for name, summary in summaries.items():
        rows.append({"run": name, **{k: summary[k] for k in ALL_KEYS}, "n_images": summary["n_images"],
                     **details[name]})
    table = pd.DataFrame(rows)
    table.round(5).to_csv(out / "benchmark_test.csv", index=False)
    (out / "benchmark_test.md").write_text(markdown_table(table.round(4)), encoding="utf-8")
    plot_metric_comparison(table.assign(split="test"), out / "comparison_test.png", "test")
    plot_examples(dataset, models, out / "examples_test.png", seed=config["seed"], device=device)
    print(f"Benchmark table and figures: {out}")

    if checkpoint is not None and not smoke:
        (Path(checkpoint).parent / MARKER).write_text(json.dumps(
            {"date": time.strftime("%Y-%m-%d %H:%M"), "git_commit": common["git_commit"],
             "checkpoint_sha256": identity["checkpoint_sha256"], "psnr": summaries[ours_name]["psnr"]}), encoding="utf-8")
    return summaries


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="the config of the FINAL run (chosen on validation)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="default: <checkpoint_root>/<run_name>/best.pt")
    parser.add_argument("--checkpoint-root", type=Path, default=None, help="Colab: the checkpoints folder on Drive")
    parser.add_argument("--data-root", default=None, help="work folder with the image cache (Colab: /content/colorization)")
    parser.add_argument("--zhang-repo", type=Path, default=None, help=f"a clone of {ZHANG_REPO_URL}")
    parser.add_argument("--zhang-models", nargs="+", default=list(ZHANG_MODELS), choices=ZHANG_MODELS)
    parser.add_argument("--smoke", action="store_true", help="a few test images, random weights: pipeline check")
    parser.add_argument("--device", default=None)
    parser.add_argument("--tracker", default=None, choices=["none", "mlflow", "wandb"])
    parser.add_argument("--tracking-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None, help="default: outputs/colorization/benchmark")
    parser.add_argument("--again", action="store_true", help="allow a second test evaluation of the same run")
    args = parser.parse_args(argv)
    run_test_evaluation(args.config, args.checkpoint, args.data_root, args.checkpoint_root, args.zhang_repo,
                        args.zhang_models, args.smoke, args.device, args.tracker, args.tracking_root,
                        args.output_dir, args.again)


if __name__ == "__main__":
    main()
