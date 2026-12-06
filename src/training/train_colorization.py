"""Train the Task 2.1 colorization U-Net (Member 2). Config-driven; uses train and validation only.

TEMPORARY entry point until Member 5 registers colorization in the CLI (python -m src.cli train ...):
    python -m src.training.train_colorization --config configs/colorization.yaml --smoke
    python -m src.training.train_colorization --config configs/colorization.yaml --data-root /content/colorization
    python -m src.training.train_colorization --config configs/colorization.yaml --resume      # after a disconnect

What one run does:
    1. Read the config, set the seed (42), build the loaders (train augmented, validation not).
    2. Build the model, the loss and the optimizer from the config.
    3. Every epoch: train, then validate (loss + PSNR/SSIM/MAE + colorfulness, Member 1's metrics),
       log to the tracker, save last.pt (for --resume) and best.pt (lowest validation loss).
    4. At the end: draw the training curves (curves.png), write the best epoch's validation scores
       to outputs/colorization/runs.csv and save the figures (triplets, best/worst) for best.pt.
The test split is never loaded here (team plan, section 7): it is used once, for the final model only.

Run folder: <checkpoint_root>/<run_name>/ with last.pt, best.pt, history.csv, curves.png and config.yaml.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch import nn

from src.data.color import lab_to_rgb
from src.data.colorization_dataset import make_loader
from src.data.colorization_source import load_config as load_data_config
from src.evaluation.colorization_metrics import ALL_KEYS, MetricAccumulator, update_runs_table
from src.models.colorization_unet import build_colorization_model
from src.tracking import Tracker, get_tracker
from src.training.colorization_losses import build_loss
from src.training.train_scratch_resnet import seed_everything

ROOT = Path(__file__).resolve().parents[2]
TRAINING_SPLITS = ("train", "validation")       # never "test" in this file
HIGHER_IS_BETTER = {"val_psnr", "val_ssim"}      # every other select_by metric: lower is better


# ----------------------------------------------------------------------------- small helpers
def repo_path(path: str | Path) -> Path:
    """Relative paths in the config are relative to the repository root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    """Fingerprint of a file, so a run records exactly which encoder / split file it used."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    """The code version of this run; '+dirty' if there are uncommitted changes."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
        return commit + ("+dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def training_loader(split: str, data_cfg: dict):
    """make_loader for train/validation only. Refuses the test split on purpose."""
    if split not in TRAINING_SPLITS:
        raise ValueError(f"Training code may only use {TRAINING_SPLITS}, not {split!r}; "
                         "the test split is for the final model only.")
    return make_loader(split, data_cfg)


def encoder_identity(model_cfg: dict) -> tuple[Path | None, str]:
    """(checkpoint path or None, fingerprint) of the encoder, logged with every run.
    scratch_resnet: the SHA-256 of the Task 1 checkpoint file.
    resnet50:       torchvision's weights file name, which contains the start of its own hash."""
    if model_cfg["encoder"] == "resnet50":
        from src.models.colorization_unet import RESNET50_WEIGHTS
        fingerprint = f"torchvision {RESNET50_WEIGHTS} ({RESNET50_WEIGHTS.url.rsplit('/', 1)[-1]})"
        print(f"Encoder: ImageNet ResNet-50, PRETRAINED COMPARISON: {fingerprint}")
        return None, fingerprint
    checkpoint = repo_path(model_cfg["encoder_checkpoint"])
    fingerprint = sha256(checkpoint)
    print(f"Encoder checkpoint: {checkpoint}\n  SHA-256 {fingerprint}")
    return checkpoint, fingerprint


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


# ----------------------------------------------------------------------------- the trainer
class ColorizationTrainer:
    """Runs epochs, validation and checkpoints. It knows nothing about WHICH model or loss it got,
    so changing the encoder, decoder or loss never changes this class (Spec 5.2)."""

    def __init__(self, model: nn.Module, loss_fn: nn.Module, optimizer: torch.optim.Optimizer,
                 scheduler, device: torch.device, run_dir: Path, tracker: Tracker, amp: bool = True,
                 max_batches: int | None = None, select_by: str = "val_loss", config: dict | None = None):
        self.model, self.loss_fn, self.optimizer, self.scheduler = model, loss_fn, optimizer, scheduler
        self.device, self.run_dir, self.tracker = device, Path(run_dir), tracker
        self.amp = amp and device.type == "cuda"      # mixed precision only helps (and works) on the GPU
        # GradScaler: in float16 small gradients can round to 0; it scales the loss up before
        # backward() and the gradients back down before the optimizer step.
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.amp)
        self.max_batches = max_batches                # --smoke: only a few batches per epoch
        self.select_by = select_by
        self.config = config or {}
        self.history: list[dict] = []
        self.best: dict | None = None                 # {"epoch", "value", "metrics"} of best.pt
        self.start_epoch = 1

    def _batches(self, loader):
        """The loader's batches moved to the device; stops early in --smoke mode."""
        for index, batch in enumerate(loader):
            if self.max_batches is not None and index >= self.max_batches:
                break
            yield (batch["L"].to(self.device, non_blocking=True),
                   batch["ab"].to(self.device, non_blocking=True),
                   list(batch["id"]))

    def train_one_epoch(self, loader) -> float:
        """One pass over the training data; returns the mean training loss per image."""
        self.model.train()   # note: a frozen encoder stays in eval() (ColorizationUNet.train)
        total, count = 0.0, 0
        for L, ab, _ in self._batches(loader):
            with torch.autocast(device_type=self.device.type, enabled=self.amp):
                pred_ab = self.model(L)                      # forward pass
                loss = self.loss_fn(pred_ab, ab, L)          # how wrong the colors are
            self.optimizer.zero_grad(set_to_none=True)       # forget the previous batch's gradients
            self.scaler.scale(loss).backward()               # gradients of the loss
            self.scaler.step(self.optimizer)                 # update the trainable weights
            self.scaler.update()
            total += loss.item() * L.shape[0]
            count += L.shape[0]
        return total / max(count, 1)

    @torch.no_grad()   # no gradients needed: faster, less memory
    def validate(self, loader) -> dict:
        """Validation loss + Member 1's metrics (PSNR, SSIM, MAE, colorfulness), all per image."""
        self.model.eval()
        scores = MetricAccumulator()
        total, count = 0.0, 0
        for L, ab, ids in self._batches(loader):
            with torch.autocast(device_type=self.device.type, enabled=self.amp):
                pred_ab = self.model(L)
            total += self.loss_fn(pred_ab, ab, L).item() * L.shape[0]
            count += L.shape[0]
            # Both go back to RGB with the SAME L through lab_to_rgb, as the metrics require.
            scores.update(lab_to_rgb(L, pred_ab.float()), lab_to_rgb(L, ab), ids)
        summary = scores.result()
        return {"val_loss": total / max(count, 1), **{f"val_{key}": summary[key] for key in ALL_KEYS},
                "val_n_images": summary["n_images"]}

    def _improved(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.select_by in HIGHER_IS_BETTER:
            return value > self.best["value"]
        return value < self.best["value"]

    # ------------------------------------------------------------------ checkpoints
    def save_checkpoint(self, path: Path, epoch: int) -> None:
        """Everything needed to continue training exactly where it stopped."""
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "scaler_state_dict": self.scaler.state_dict(),
            "history": self.history,
            "best": self.best,
            "config": self.config,
        }
        # Write to a temporary file first, then rename: a Colab disconnect in the middle of
        # torch.save can never leave a half-written (corrupt) last.pt behind.
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def resume(self, path: Path) -> None:
        """Load last.pt and continue with the next epoch."""
        state = torch.load(path, map_location=self.device, weights_only=False)
        for section in ("model", "loss", "train"):
            if state["config"].get(section) != self.config.get(section):
                print(f"WARNING: the config's '{section}' section differs from the checkpoint's.")
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        if self.scheduler and state["scheduler_state_dict"]:
            self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.scaler.load_state_dict(state["scaler_state_dict"])
        self.history, self.best = state["history"], state["best"]
        self.start_epoch = state["epoch"] + 1
        print(f"Resumed from {path}: epoch {state['epoch']} done, continuing at epoch {self.start_epoch}")

    # ------------------------------------------------------------------ the loop
    def fit(self, train_loader, val_loader, epochs: int) -> dict:
        """Train until `epochs`; returns the best epoch's record."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(self.start_epoch, epochs + 1):
            start = time.time()
            train_loss = self.train_one_epoch(train_loader)
            val = self.validate(val_loader)
            lr = self.optimizer.param_groups[0]["lr"]     # decoder learning rate used this epoch
            if self.scheduler:
                self.scheduler.step()                     # lower the learning rate for the next epoch
            row = {"epoch": epoch, "train_loss": train_loss, **val, "lr": lr,
                   "epoch_seconds": time.time() - start}
            self.history.append(row)
            self.tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)

            improved = self._improved(val[self.select_by])
            if improved:
                self.best = {"epoch": epoch, "value": val[self.select_by], "metrics": val}
            self.save_checkpoint(self.run_dir / "last.pt", epoch)          # every epoch, for --resume
            if improved:
                shutil.copyfile(self.run_dir / "last.pt", self.run_dir / "best.pt")
            pd.DataFrame(self.history).to_csv(self.run_dir / "history.csv", index=False, float_format="%.5f")

            print(f"epoch {epoch:3d}/{epochs}  train_loss {train_loss:.4f}  val_loss {val['val_loss']:.4f}  "
                  f"PSNR {val['val_psnr']:.2f}  SSIM {val['val_ssim']:.3f}  "
                  f"colorfulness {val['val_colorfulness_pred']:.1f}/{val['val_colorfulness_gt']:.1f}  "
                  f"{row['epoch_seconds']:.0f}s" + ("  *best*" if improved else ""))
        return self.best


# ----------------------------------------------------------------------------- building a run
def build_optimizer(model: nn.Module, train_cfg: dict) -> torch.optim.Optimizer:
    """Adam with two learning rates: the decoder learns at lr; a fine-tuned encoder at encoder_lr."""
    if train_cfg["optimizer"] != "adam":
        raise ValueError(f"Unknown optimizer {train_cfg['optimizer']!r}; available: 'adam'")
    groups = [{"params": [p for p in model.decoder.parameters() if p.requires_grad], "lr": train_cfg["lr"]}]
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    if encoder_params:   # empty when the encoder is frozen
        groups.append({"params": encoder_params, "lr": train_cfg["encoder_lr"]})
    return torch.optim.Adam(groups, weight_decay=train_cfg["weight_decay"])


def build_scheduler(optimizer: torch.optim.Optimizer, train_cfg: dict, epochs: int):
    if train_cfg["scheduler"] == "none":
        return None
    if train_cfg["scheduler"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    raise ValueError(f"Unknown scheduler {train_cfg['scheduler']!r}; available: 'cosine', 'none'")


def run(config_path: Path, data_root: str | None = None, smoke: bool = False, resume: bool = False,
        device: str | None = None, tracker_backend: str | None = None, checkpoint_root: Path | None = None,
        tracking_root: Path | None = None, epochs: int | None = None, figures: bool = True) -> dict:
    """Train one run from a config file. Returns the best epoch's record."""
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed_everything(config["seed"])
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # ---- data (Member 1's config; --smoke = a small subset of splits.csv, outputs kept separate)
    overrides = dict(config["data"].get("overrides") or {})
    if smoke:   # no worker processes: faster to start for 2 batches, and safe on Windows
        overrides["loader"] = {**overrides.get("loader", {}), "num_workers": 0}
        if config["smoke"].get("batch_size"):   # optional: a smaller batch so --smoke fits in a laptop's RAM
            overrides["loader"]["batch_size"] = config["smoke"]["batch_size"]
    data_cfg = load_data_config(repo_path(config["data"]["config"]), overrides=overrides, root=data_root,
                                smoke=smoke)
    train_loader = training_loader("train", data_cfg)
    val_loader = training_loader("validation", data_cfg)

    # ---- model, loss, optimizer
    model_cfg, train_cfg = config["model"], config["train"]
    encoder_ckpt, encoder_hash = encoder_identity(model_cfg)
    model = build_colorization_model(model_cfg["encoder"], encoder_ckpt, model_cfg["freeze_encoder"],
                                     model_cfg["decoder_last_channels"], device)
    loss_fn = build_loss(config["loss"]).to(device)   # .to: a perceptual loss holds a (frozen) VGG
    epochs = epochs or (config["smoke"]["epochs"] if smoke else train_cfg["epochs"])
    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg, epochs)

    # ---- run folder: <checkpoint_root>/<run_name>/ ; smoke runs go to the git-ignored smoke folder
    run_name = config["run_name"] + ("-smoke" if smoke else "")
    if checkpoint_root is None:
        checkpoint_root = (Path(data_cfg["output_dir"]) / "checkpoints") if smoke else repo_path(
            config["output"]["checkpoint_root"])
    run_dir = Path(checkpoint_root) / run_name
    if (run_dir / "last.pt").exists() and not resume and not smoke:
        raise FileExistsError(f"{run_dir / 'last.pt'} exists. Use --resume to continue it, or change run_name "
                              "in the config for a new run (never overwrite a finished run).")
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.yaml")

    tracking = config["tracking"]
    tracker = get_tracker(tracker_backend or tracking["backend"], experiment=tracking["experiment"],
                          root=tracking_root or (repo_path(tracking["root"]) if tracking.get("root") else None))
    trainer = ColorizationTrainer(model, loss_fn, optimizer, scheduler, device, run_dir, tracker,
                                  amp=train_cfg["amp"], max_batches=config["smoke"]["max_batches"] if smoke else None,
                                  select_by=train_cfg["select_by"], config=config)
    if resume:
        if not (run_dir / "last.pt").exists():
            raise FileNotFoundError(f"--resume: no {run_dir / 'last.pt'} to continue from.")
        trainer.resume(run_dir / "last.pt")

    tags = {"task": "colorization", "member": "m2", "type": "smoke-test" if smoke else config["run_type"],
            "resumed": str(resume)}
    # Everything the team plan (section 6) asks each run to log.
    params = {**config, "git_commit": git_commit(), "encoder_sha256": encoder_hash,
              "splits_sha256": sha256(Path(data_cfg["splits"])), "image_size": data_cfg["image_size"],
              "batch_size": data_cfg["loader"]["batch_size"], "epochs_run": epochs, "device": str(device),
              "params_total": count_parameters(model), "params_trainable": count_parameters(model, True),
              "run_dir": str(run_dir), "smoke": smoke}
    print(f"Run {run_name} on {device}: {params['params_trainable']:,} of {params['params_total']:,} "
          f"parameters trainable; folder {run_dir}")

    with tracker.run(run_name, tags=tags):
        tracker.log_params(params)
        tracker.log_artifact(run_dir / "config.yaml")
        for row in trainer.history:   # after --resume: copy the earlier epochs into this tracker run
            tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=row["epoch"])
        best = trainer.fit(train_loader, val_loader, epochs)
        tracker.log_metrics({"best_epoch": best["epoch"], **{f"best_{k}": v for k, v in best["metrics"].items()}})
        tracker.log_artifact(run_dir / "history.csv")
        # training vs validation curves (Spec 5.9 "Training"), saved next to the checkpoints
        from src.visualization.colorization_curves import plot_training_curves
        tracker.log_artifact(plot_training_curves(run_dir / "history.csv", run_dir / "curves.png", title=run_name))

        # ---- the best epoch's validation scores go into the shared comparison table (runs.csv)
        summary = {key.removeprefix("val_"): value for key, value in best["metrics"].items()}
        update_runs_table(Path(data_cfg["output_dir"]) / "runs.csv", run_name, "validation", summary,
                          notes=f"best epoch {best['epoch']} of {epochs}; {config['loss']['name']}; "
                                f"encoder {'frozen' if model_cfg['freeze_encoder'] else 'fine-tuned'}")

        # ---- figures for the best checkpoint (validation only): triplets and best/worst cases
        if figures:
            from src.visualization.colorization_figures import run_figures
            model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device,
                                             weights_only=False)["model_state_dict"])
            result = run_figures(data_cfg, "validation", model, run_name, device,
                                 max_batches=config["smoke"]["max_batches"] if smoke else None)
            for name in ("triplets_validation.png", "best_worst_validation.png"):
                tracker.log_artifact(Path(result["out_dir"]) / name)
            print(f"Figures: {result['out_dir']}")

    print(f"Best epoch {best['epoch']}: " + "  ".join(f"{k} {v:.4f}" for k, v in best["metrics"].items()))
    return best


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="e.g. configs/colorization.yaml")
    parser.add_argument("--data-root", default=None, help="work folder with the image cache (Colab: /content/colorization)")
    parser.add_argument("--smoke", action="store_true", help="a few images, 1 epoch: checks the pipeline (CPU is fine)")
    parser.add_argument("--resume", action="store_true", help="continue from <run folder>/last.pt")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--tracker", default=None, choices=["none", "mlflow", "wandb"], help="overrides the config")
    parser.add_argument("--checkpoint-root", type=Path, default=None, help="overrides output.checkpoint_root (Colab: Drive)")
    parser.add_argument("--tracking-root", type=Path, default=None, help="folder for mlflow.db (Colab: Drive)")
    parser.add_argument("--epochs", type=int, default=None, help="overrides train.epochs")
    parser.add_argument("--no-figures", action="store_true", help="skip the figures at the end")
    args = parser.parse_args(argv)
    run(args.config, args.data_root, args.smoke, args.resume, args.device, args.tracker, args.checkpoint_root,
        args.tracking_root, args.epochs, figures=not args.no_figures)


if __name__ == "__main__":
    main()
