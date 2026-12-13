"""Train a Task 2.2 caption decoder (Member 4) on Member 3's cached encoder features. Train + validation only.

TEMPORARY entry point until Member 5 registers captioning in the CLI (python -m src.cli train --task caption ...):
    python -m src.training.train_caption --config configs/caption_lstm.yaml --root /content/drive/MyDrive/dl_project
    python -m src.training.train_caption --config configs/caption_attention.yaml --root <Drive>/dl_project --resume
    python -m src.training.train_caption --config configs/caption_attention.yaml --root <Drive>/dl_project --smoke

What one run does:
    1. Read the config, set the seed (42), load vocab.json, the cached features (train, validation) and the
       token ids, all through Member 3's code (src/data/caption_*.py): nothing is re-tokenized or re-extracted.
    2. Build the decoder (src/models/caption_decoder.py), Adam, the learning-rate schedule.
    3. Every epoch: train with teacher forcing (cross-entropy on the next word, <pad> ignored; plus the
       attention regularizer for the attention decoder), then validate:
         val_loss          teacher-forced cross-entropy on all 8,990 validation captions;
         val_bleu1..cider  greedy captions for the 899 validation images, Member 3's metrics (no METEOR:
                           it needs Java and ~1 min; the full scoring is done once on best.pt afterwards);
         val_unique_ratio  share of distinct captions: a collapse to one template sentence shows here first.
       Log to the shared tracker, save last.pt (for --resume) and best.pt (best select_by, default val_cider).
    4. Stop at train.epochs, or earlier after train.early_stopping epochs without improvement.
    5. Write history.csv and curves.png, and check that the cached features did not change (frozen encoder).
Then score best.pt with Member 3's one command (METEOR, figures, runs.csv), e.g.
    python -m src.evaluation.caption_evaluate --checkpoint <run folder>/best.pt --split validation \\
        --run caption/m4/attention --root <Drive>/dl_project --tracker mlflow

Run folder: <checkpoint_root>/<run_name without "caption/">/ = <Drive>/dl_project/checkpoints/caption/m4/<name>/
with last.pt, best.pt, history.csv, curves.png and config.yaml (team plan, shared Drive layout).
best.pt is written by Member 3's save_decoder_checkpoint, so it carries vocab.json with it (team plan section 2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd
import torch
import yaml
from torch import nn

from src.data.caption_dataset import ensure_tokens, load_tokens, make_caption_loader, references
from src.data.caption_features import load_features
from src.data.caption_source import load_config as load_data_config
from src.data.caption_source import partition_name, repo_path
from src.data.caption_vocab import Vocabulary
from src.evaluation.caption_evaluate import features_folder, generate_captions, save_decoder_checkpoint
from src.models.caption_decoder import BUILDER, build_decoder, model_config
from src.tracking import NoOpTracker, Tracker, flatten
from src.training.train_scratch_resnet import seed_everything

TRAINING_SPLITS = ("train", "validation")        # never "test" in this file (team plan section 7)
LOWER_IS_BETTER = {"val_loss"}                    # every other select_by metric: higher is better
COLLAPSE_WARNING = 0.10                           # unique-caption share below this = likely mode collapse


def training_split(split: str) -> str:
    split = partition_name(split)
    if split not in TRAINING_SPLITS:
        raise ValueError(f"Training code may only use {TRAINING_SPLITS}, not {split!r}; "
                         "the test split is for the final model only (caption_evaluate --final).")
    return split


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Fingerprint of a tensor's values: equal before and after training <=> the cached features are untouched."""
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def subset_payload(payload: Mapping, n: int) -> dict:
    """The first n images of a cached-features payload (for --smoke validation)."""
    return {**payload, "features": payload["features"][:n], "image_ids": list(payload["image_ids"])[:n]}


# ----------------------------------------------------------------------------- the trainer
class CaptionTrainer:
    """Epochs, validation, checkpoints. Knows nothing about which decoder it got (lstm or attention)."""

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, scheduler, device: torch.device,
                 run_dir: Path, vocab: Vocabulary, val_payload: Mapping, val_refs: Mapping[str, Sequence[str]],
                 train_features: Mapping, tracker: Tracker | None = None, train_cfg: Mapping | None = None,
                 config: Mapping | None = None, vocab_path: Path | None = None, max_batches: int | None = None):
        train_cfg = dict(train_cfg or {})
        self.model, self.optimizer, self.scheduler = model, optimizer, scheduler
        self.device, self.run_dir, self.vocab = device, Path(run_dir), vocab
        self.val_payload, self.val_refs, self.train_features = val_payload, val_refs, train_features
        self.tracker = tracker or NoOpTracker()
        self.config, self.vocab_path, self.max_batches = dict(config or {}), vocab_path, max_batches
        self.select_by = train_cfg.get("select_by", "val_cider")
        self.patience = train_cfg.get("early_stopping")
        self.grad_clip = train_cfg.get("grad_clip")
        self.attention_reg = float(train_cfg.get("attention_reg", 0.0))
        self.decode_batch = int(train_cfg.get("decode_batch_size", 128))
        self.criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad,
                                             label_smoothing=float(train_cfg.get("label_smoothing", 0.0)))
        self.amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.amp)
        self.history: list[dict] = []
        self.best: dict | None = None
        self.start_epoch = 1

    def _batches(self, loader):
        for index, batch in enumerate(loader):
            if self.max_batches is not None and index >= self.max_batches:
                break
            yield batch["features"].to(self.device, non_blocking=True), batch["caption"].to(self.device, non_blocking=True)

    def _loss(self, features: torch.Tensor, caption: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        """(total loss, cross-entropy, number of target words). Teacher forcing: input word t, predict word t+1."""
        inputs, targets = caption[:, :-1], caption[:, 1:]
        with torch.autocast(device_type=self.device.type, enabled=self.amp):
            logits, weights = self.model(features, inputs, return_attention=True)
        ce = self.criterion(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
        loss = ce
        if weights is not None and self.attention_reg > 0:
            # "Doubly stochastic" attention (Xu et al. 2015, eq. 14): over the caption, every region should
            # receive about the same total attention, so the model looks at the whole bird, not one spot.
            mask = (targets != self.vocab.pad).unsqueeze(2).float()
            coverage = (weights.float() * mask).sum(dim=1)                      # [B, N]
            loss = ce + self.attention_reg * ((1.0 - coverage) ** 2).mean()
        return loss, ce, int((targets != self.vocab.pad).sum())

    def train_one_epoch(self, loader) -> dict:
        self.model.train()
        total, ce_total, words = 0.0, 0.0, 0
        for features, caption in self._batches(loader):
            loss, ce, n = self._loss(features, caption)
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            if self.grad_clip:                       # LSTMs can get exploding gradients
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), float(self.grad_clip))
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total += loss.item() * n
            ce_total += ce.item() * n
            words += n
        return {"train_loss": total / max(words, 1), "train_ce": ce_total / max(words, 1)}

    @torch.no_grad()
    def validate(self, loader) -> dict:
        """Teacher-forced loss on every validation caption + greedy captions scored with Member 3's metrics."""
        from src.evaluation.caption_metrics import diagnostics, evaluate

        self.model.eval()
        ce_total, words = 0.0, 0
        for features, caption in self._batches(loader):
            _, ce, n = self._loss(features, caption)
            ce_total += ce.item() * n
            words += n
        predictions = generate_captions(self.model, self.val_payload, self.vocab, "greedy", 1, self.decode_batch,
                                        self.device)
        scores = evaluate(predictions, {i: self.val_refs[i] for i in predictions}, meteor=False)
        diag = diagnostics(predictions)
        result = {"val_loss": ce_total / max(words, 1), "val_perplexity": math.exp(min(ce_total / max(words, 1), 50))}
        result.update({f"val_{key}": value for key, value in scores.items() if key not in ("meteor", "n_images")})
        result.update(val_unique_ratio=diag["unique_ratio"], val_avg_length=diag["avg_length"],
                      val_vocab_used=diag["vocab_used"], val_most_common_share=diag["most_common_share"])
        self.last_predictions = predictions
        self.last_most_common = diag["most_common"]
        return result

    def _improved(self, value: float) -> bool:
        if self.best is None:
            return True
        return value < self.best["value"] if self.select_by in LOWER_IS_BETTER else value > self.best["value"]

    # ------------------------------------------------------------------ checkpoints
    def save_last(self, epoch: int) -> None:
        """Everything needed to continue exactly where training stopped (Colab disconnects)."""
        state = {"epoch": epoch, "model_state_dict": self.model.state_dict(),
                 "optimizer_state_dict": self.optimizer.state_dict(),
                 "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
                 "scaler_state_dict": self.scaler.state_dict(), "history": self.history, "best": self.best,
                 "config": self.config}
        tmp = self.run_dir / "last.tmp"          # write then rename: a disconnect never leaves a half-written file
        torch.save(state, tmp)
        tmp.replace(self.run_dir / "last.pt")

    def save_best(self, epoch: int, metrics: Mapping) -> None:
        """best.pt in Member 3's checkpoint format: weights + model config + vocab.json + which features."""
        extra = {"epoch": epoch, "run_name": self.config.get("run_name"), "select_by": self.select_by,
                 **{key: float(value) for key, value in metrics.items()}}
        tmp = self.run_dir / "best.tmp"
        save_decoder_checkpoint(tmp, self.model, BUILDER, self.config["model_resolved"], self.vocab,
                                self.train_features, extra=extra, vocab_path=self.vocab_path)
        tmp.replace(self.run_dir / "best.pt")

    def resume(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        for section in ("model_resolved", "train", "data"):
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
    def epochs_without_improvement(self) -> int:
        return 0 if self.best is None else len(self.history) - self.best_index()

    def best_index(self) -> int:
        return next(i for i, row in enumerate(self.history, 1) if row["epoch"] == self.best["epoch"])

    def fit(self, train_loader, val_loader, epochs: int) -> dict:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(self.start_epoch, epochs + 1):
            if self.patience and self.epochs_without_improvement() >= int(self.patience):
                print(f"Early stopping: no {self.select_by} improvement for {self.patience} epochs.")
                break
            start = time.time()
            train = self.train_one_epoch(train_loader)
            val = self.validate(val_loader)
            lr = self.optimizer.param_groups[0]["lr"]
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val[self.select_by])
            elif self.scheduler:
                self.scheduler.step()
            row = {"epoch": epoch, **train, **val, "lr": lr, "epoch_seconds": time.time() - start}
            self.history.append(row)
            self.tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            improved = self._improved(val[self.select_by])
            if improved:
                self.best = {"epoch": epoch, "value": val[self.select_by], "metrics": val}
                self.save_best(epoch, val)
            self.save_last(epoch)
            pd.DataFrame(self.history).to_csv(self.run_dir / "history.csv", index=False, float_format="%.5f")
            print(f"epoch {epoch:3d}/{epochs}  train {train['train_ce']:.3f}  val {val['val_loss']:.3f}  "
                  f"BLEU-4 {val['val_bleu4']:.3f}  CIDEr {val['val_cider']:.3f}  unique {val['val_unique_ratio']:.1%}  "
                  f"len {val['val_avg_length']:.1f}  {row['epoch_seconds']:.0f}s" + ("  *best*" if improved else ""))
            if val["val_unique_ratio"] < COLLAPSE_WARNING:
                print(f"  WARNING: only {val['val_unique_ratio']:.1%} distinct captions (mode collapse?). "
                      f"Most common: \"{self.last_most_common}\"")
        return self.best


# ----------------------------------------------------------------------------- building a run
def build_optimizer(model: nn.Module, train_cfg: Mapping) -> torch.optim.Optimizer:
    if train_cfg.get("optimizer", "adam") != "adam":
        raise ValueError(f"Unknown optimizer {train_cfg['optimizer']!r}; available: 'adam'")
    return torch.optim.Adam(model.parameters(), lr=float(train_cfg["lr"]),
                            weight_decay=float(train_cfg.get("weight_decay", 0.0)))


def build_scheduler(optimizer, train_cfg: Mapping, epochs: int):
    name = train_cfg.get("scheduler", "plateau")
    if name == "none":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if name == "plateau":   # halve the learning rate when select_by stops improving for `plateau_patience` epochs
        mode = "min" if train_cfg.get("select_by", "val_cider") in LOWER_IS_BETTER else "max"
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=mode, factor=0.5,
                                                          patience=int(train_cfg.get("plateau_patience", 2)))
    raise ValueError(f"Unknown scheduler {name!r}; available: 'plateau', 'cosine', 'none'")


def run_folder(config: Mapping, data_cfg: Mapping, root: str | None, smoke: bool,
               checkpoint_root: Path | None = None) -> Path:
    """<root>/checkpoints/caption/m4/<name>/ on Drive (team plan section 2); smoke runs in a git-ignored folder."""
    name = config["run_name"].removeprefix("caption/")
    if smoke:
        return Path(data_cfg["output_dir"]) / "smoke" / "checkpoints" / name
    if checkpoint_root is None:
        checkpoint_root = Path(root) / "checkpoints" / "caption" if root else repo_path(config["output"]["checkpoint_root"])
    return Path(checkpoint_root) / name


def run(config_path: Path, root: str | None = None, smoke: bool = False, resume: bool = False,
        device: str | None = None, tracker_backend: str | None = None, checkpoint_root: Path | None = None,
        epochs: int | None = None) -> dict:
    """Train one run from a config file. Returns the best epoch's record."""
    from src.evaluation.caption_tracking import caption_tracker, log_config, run_context, run_tags

    config_path = repo_path(config_path)
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed_everything(config["seed"])
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data_cfg = load_data_config(repo_path(config["data"]["config"]), root=root)
    train_cfg = config["train"]

    # ---- data: Member 3's vocabulary, cached features and token ids (never the test split)
    vocab = Vocabulary.load(data_cfg["vocab_file"])
    folder = (Path(data_cfg["features_dir"]) / config["data"]["features"]) if config["data"].get("features") \
        else features_folder(data_cfg)
    payloads = {split: load_features(folder / f"{training_split(split)}.pt") for split in TRAINING_SPLITS}
    token_paths = ensure_tokens(data_cfg, vocab, splits=TRAINING_SPLITS)
    tokens = {split: load_tokens(token_paths[split], vocab) for split in TRAINING_SPLITS}
    val_refs = references(data_cfg, "validation")
    batch_size = int(train_cfg["batch_size"])
    train_loader = make_caption_loader("train", data_cfg, payloads["train"], tokens["train"], batch_size=batch_size,
                                       mode=config["data"].get("mode", "all_pairs"))
    val_loader = make_caption_loader("validation", data_cfg, payloads["validation"], tokens["validation"],
                                     batch_size=batch_size, mode="all_pairs", shuffle=False)
    val_payload = subset_payload(payloads["validation"], config["smoke"]["val_images"]) if smoke \
        else payloads["validation"]
    features_before = tensor_sha256(payloads["train"]["features"])

    # ---- model, optimizer, schedule
    shape = payloads["train"]["features"].shape
    config["model_resolved"] = model_config({**config["model"], "in_channels": int(shape[1])})
    model = build_decoder(config["model_resolved"], vocab).to(device)
    epochs = epochs or (config["smoke"]["epochs"] if smoke else train_cfg["epochs"])
    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg, epochs)

    # ---- run folder (never overwrite a finished run)
    run_name = config["run_name"] + ("-smoke" if smoke else "")
    run_dir = run_folder(config, data_cfg, root, smoke, checkpoint_root)
    if (run_dir / "last.pt").exists() and not resume and not smoke:
        raise FileExistsError(f"{run_dir / 'last.pt'} exists. Use --resume to continue it, or change run_name "
                              "in the config for a new run (never overwrite a finished run).")
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.yaml")

    tracker = caption_tracker(data_cfg, tracker_backend)
    trainer = CaptionTrainer(model, optimizer, scheduler, device, run_dir, vocab, val_payload, val_refs,
                             payloads["train"], tracker, train_cfg, config, data_cfg["vocab_file"],
                             max_batches=config["smoke"]["max_batches"] if smoke else None)
    if resume:
        if not (run_dir / "last.pt").exists():
            raise FileNotFoundError(f"--resume: no {run_dir / 'last.pt'} to continue from.")
        trainer.resume(run_dir / "last.pt")

    context = run_context(data_cfg, features_folder=folder.name, input_size=payloads["train"].get("input_size"),
                          encoder_sha256=payloads["train"]["encoder_sha256"])
    params = {"run": run_name, "task": "caption", "member": "m4", "split": "train", "model": config["model_resolved"],
              "train": train_cfg, "data": config["data"], **context, "encoder": payloads["train"].get("encoder"),
              "encoder_weights_fingerprint": payloads["train"].get("weights_fingerprint"),
              "feature_shape": list(shape[1:]), "vocab_size": len(vocab), "max_len": vocab.max_len,
              "epochs_run": epochs, "device": str(device), "params_trainable": count_parameters(model, True),
              "run_dir": str(run_dir), "resumed": resume}
    print(f"Run {run_name} on {device}: {config['model_resolved']['type']} decoder, "
          f"{params['params_trainable']:,} trainable parameters; features {folder.name} {list(shape[1:])}; "
          f"folder {run_dir}")

    tags = {"type": "smoke-test"} if smoke else run_tags(data_cfg, config["run_type"])
    with tracker.run(f"{run_name}/train", tags=tags):
        tracker.log_params(flatten(params))
        log_config(tracker, data_cfg)
        tracker.log_artifact(run_dir / "config.yaml")
        for row in trainer.history:   # after --resume: copy the earlier epochs into this tracker run
            tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=row["epoch"])
        best = trainer.fit(train_loader, val_loader, epochs)
        features_after = tensor_sha256(payloads["train"]["features"])
        if features_after != features_before:
            raise RuntimeError("The cached encoder features changed during training: the encoder is not frozen.")
        tracker.log_metrics({"best_epoch": best["epoch"], "features_unchanged": 1.0,
                             **{f"best_{k}": v for k, v in best["metrics"].items()}})
        tracker.log_artifact(run_dir / "history.csv")
        from src.visualization.caption_curves import plot_training_curves
        tracker.log_artifact(plot_training_curves(run_dir / "history.csv", run_dir / "curves.png", title=run_name))
        summary = {"run_name": run_name, "finished": True, "best_epoch": best["epoch"], "select_by": trainer.select_by,
                   "epochs_run": len(trainer.history), "best_metrics": best["metrics"],
                   "features_folder": folder.name, "features_sha256": features_before, "git_commit": context["git_commit"]}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        tracker.log_artifact(run_dir / "summary.json")

    print(f"Best epoch {best['epoch']} by {trainer.select_by}: "
          + "  ".join(f"{k} {v:.4f}" for k, v in best["metrics"].items()))
    print(f"Cached features unchanged (SHA-256 {features_before[:12]}): the encoder stayed frozen.")
    print(f"Next: python -m src.evaluation.caption_evaluate --checkpoint {run_dir / 'best.pt'} --split validation "
          f"--run {config['run_name']} --root {data_cfg['root']} --tracker mlflow")
    return best


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="e.g. configs/caption_attention.yaml")
    parser.add_argument("--root", default=None, help="Member 3's data folder (Colab: /content/drive/MyDrive/dl_project)")
    parser.add_argument("--smoke", action="store_true", help="1 epoch, a few batches: checks the pipeline")
    parser.add_argument("--resume", action="store_true", help="continue from <run folder>/last.pt")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--tracker", default=None, choices=["none", "mlflow", "wandb"],
                        help="overrides tracking.backend of the data config")
    parser.add_argument("--checkpoint-root", type=Path, default=None,
                        help="default: <root>/checkpoints/caption (or output.checkpoint_root without --root)")
    parser.add_argument("--epochs", type=int, default=None, help="overrides train.epochs")
    args = parser.parse_args(argv)
    run(args.config, args.root, args.smoke, args.resume, args.device, args.tracker, args.checkpoint_root, args.epochs)


if __name__ == "__main__":
    main()
