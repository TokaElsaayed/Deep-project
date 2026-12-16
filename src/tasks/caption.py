"""Captioning task (Task 2.2, Member 4): the Trainer, the Predictor and the CLI adapter.

Registered in src/tasks/__init__.py: python -m src.cli train|evaluate|predict --config configs/caption_*.yaml.
--data-root is Member 3's data folder on Drive. Decoding comes from --decode / --k, else from the config's `decode`
block (the final model, configs/caption_lstm.yaml: beam search, k = 3), else greedy.
The direct entry points still work:
    python -m src.training.train_caption --config configs/caption_attention.yaml --root <Drive>/dl_project  # train
    python -m src.evaluation.caption_evaluate --checkpoint <run>/best.pt --split validation --run ...     # evaluate
    python -m src.tasks.caption --checkpoint <run>/best.pt --image bird.jpg                                # predict

Nothing here re-implements training or scoring: CaptionTrainer is in src/training/train_caption.py, the
evaluation command is Member 3's src/evaluation/caption_evaluate.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from src.data.caption_features import file_sha256, get_encoder_transform, load_encoder
from src.data.caption_source import repo_path
from src.data.caption_vocab import Vocabulary
from src.evaluation.caption_evaluate import CHECKPOINT_FORMAT, resolve
from src.tasks.base import Task
from src.training.train_caption import CaptionTrainer, run

__all__ = ["CaptionTrainer", "CaptionPredictor", "CaptionTask"]
DEFAULT_ENCODER = repo_path("outputs/baseline/best.pth")      # the Task 1 scratch ResNet (configs/caption_data.yaml)


class CaptionPredictor:
    """Caption single photos: photo -> frozen encoder (exactly as the features were cached) -> decoder -> words."""

    def __init__(self, encoder, decoder, vocab: Vocabulary, input_size: int, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self.encoder, self.decoder = encoder.to(self.device).eval(), decoder.to(self.device).eval()
        self.vocab, self.input_size = vocab, int(input_size)
        self.transform = get_encoder_transform(self.input_size, encoder.mean, encoder.std)

    @classmethod
    def from_checkpoint(cls, checkpoint: Path, encoder_checkpoint: Path | None = None,
                        device: torch.device | str = "cpu") -> "CaptionPredictor":
        """best.pt (save_decoder_checkpoint format) + the encoder it was trained on, checked by its hash."""
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{checkpoint} is not a decoder checkpoint written by train_caption (best.pt).")
        vocab = Vocabulary(state["vocab"]["itos"], state["vocab"]["max_len"])       # the vocabulary saved with it
        decoder = resolve(state["builder"])(state["model_config"], vocab)
        decoder.load_state_dict(state["state_dict"])
        features = state["features"]
        if features["encoder"] == "scratch_resnet":
            encoder_checkpoint = Path(encoder_checkpoint or DEFAULT_ENCODER)
            if file_sha256(encoder_checkpoint) != features["encoder_sha256"]:
                raise ValueError(f"{encoder_checkpoint} is not the encoder this decoder was trained on "
                                 f"(SHA-256 {features['encoder_sha256'][:12]}...).")
        encoder = load_encoder(features["encoder"], encoder_checkpoint, device)
        if features["encoder"] != "scratch_resnet" and encoder.sha256 != features["encoder_sha256"]:
            raise ValueError(f"The {features['encoder']} weights ({encoder.sha256}) differ from the training ones "
                             f"({features['encoder_sha256']}).")
        return cls(encoder, decoder, vocab, features["input_size"], device)

    @torch.no_grad()
    def caption(self, image: Image.Image, method: str = "greedy", k: int = 3) -> dict:
        """PIL image -> {"caption", "tokens", and "attention" [n_words, h, w] for the attention decoder (greedy)}."""
        features = self.encoder(self.transform(image).unsqueeze(0).to(self.device))
        tokens = self.decoder.generate(features, method=method, k=k)[0]
        result = {"caption": self.vocab.decode(tokens), "tokens": tokens, "decode": method,
                  "k": k if method == "beam" else None}
        if getattr(self.decoder, "uses_attention", False):
            from src.visualization.caption_attention import attend
            words, weights = attend(self.decoder, features, self.vocab)[0]
            result.update(attention_words=words, attention=weights)
        return result

    def caption_file(self, image_path: Path, output_dir: Path | None = None, method: str = "greedy", k: int = 3) -> dict:
        """Caption one file; with output_dir, also save <name>_attention.png (attention decoder only)."""
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            result = self.caption(image, method, k)
        if output_dir is not None and "attention" in result:
            from src.visualization.caption_attention import encoder_view, plot_attention
            path = Path(output_dir) / f"{Path(image_path).stem}_attention.png"
            plot_attention([encoder_view(image, self.input_size)], [(result["attention_words"], result["attention"])],
                           path, f"{Path(image_path).name}: attention per word (greedy)")
            result["attention_figure"] = str(path)
        return result


FINAL_RUN = "caption/m4/final"                 # run name of the one test evaluation
FINAL_DECODE = {"method": "beam", "k": 3}      # the final model's decoding (DECISIONS.md, 2026-12-13)


def decoding(config: dict, options) -> tuple[str, int | None]:
    """(method, k): the command line first, then the config's `decode` block, then greedy."""
    settings = config.get("decode") or {}
    method = getattr(options, "decode", None) or settings.get("method") or "greedy"
    if method != "beam":
        return method, None
    return method, int(getattr(options, "k", None) or settings.get("k") or 3)


class CaptionTask(Task):
    """Adapter between src/cli.py's train / evaluate / predict commands and the captioning code."""

    name = "caption"

    def train(self, config, options):
        run(options.config, root=getattr(options, "data_root", None), smoke=options.smoke,
            resume=getattr(options, "resume", False), device=options.device, tracker_backend=options.tracker,
            epochs=getattr(options, "epochs", None))

    def evaluate(self, config, options):
        """Member 3's evaluation command on best.pt: validation by default, test only with final=True."""
        from src.data.caption_source import load_config
        from src.evaluation.caption_evaluate import evaluate_checkpoint
        from src.evaluation.caption_tracking import caption_tracker
        if options.smoke:
            raise ValueError("caption evaluate has no --smoke mode: `train --smoke` also scores a few captions.")
        cfg = load_config(repo_path(config["data"]["config"]), root=getattr(options, "data_root", None))
        checkpoint = options.checkpoint or default_checkpoint(config, getattr(options, "data_root", None))
        method, k = decoding(config, options)
        split, final = getattr(options, "split", None) or "validation", getattr(options, "final", False)
        run_name = config["run_name"] + (f"-beam{k}" if method == "beam" else f"-{method}")   # as in the launcher
        if split == "test" and final:
            run_name = FINAL_RUN
            done = Path(cfg["output_dir"]) / "scores" / run_name.replace("/", "__") / "test_scores.json"
            if done.is_file() and not getattr(options, "again", False):
                raise RuntimeError(f"{done} exists: the final model was already scored on test. Use --again only to "
                                   "recreate the same model's results, and say so in the report.")
        # figures=False: the comparison chart takes at most 8 runs, and runs.csv holds more.
        evaluate_checkpoint(cfg, checkpoint, split, run_name, method, k, getattr(options, "batch_size", None),
                            options.device, tracker=caption_tracker(cfg, options.tracker), final=final, figures=False)

    def predict(self, config, options):
        if options.image is None:
            raise ValueError("caption predict needs --image (it has no --smoke mode).")
        device = options.device or ("cuda" if torch.cuda.is_available() else "cpu")
        method, k = decoding(config, options)
        checkpoint = options.checkpoint or default_checkpoint(config, getattr(options, "data_root", None))
        predictor = CaptionPredictor.from_checkpoint(checkpoint, getattr(options, "encoder_checkpoint", None), device)
        result = predictor.caption_file(Path(options.image), options.output_dir or repo_path("outputs/captioning/predictions"),
                                        method, k or 3)
        if getattr(options, "json", False):
            print(json.dumps({k: v for k, v in result.items() if k != "attention"}, default=str))
        else:
            print(f"{Path(options.image).name}: {result['caption']}")
            if "attention_figure" in result:
                print(f"Saved {result['attention_figure']}")


def default_checkpoint(config: dict, data_root: str | None = None) -> Path:
    """<root>/checkpoints/caption/m4/<name>/best.pt: the best-on-validation decoder of the config's run.
    If that run folder has no best.pt, the config's committed `final_checkpoint` (only the final config has one)."""
    from src.training.train_caption import run_folder
    run = run_folder(config, {}, data_root, smoke=False) / "best.pt"
    if not run.is_file() and config.get("final_checkpoint"):
        return repo_path(config["final_checkpoint"])
    return run


def main(argv=None) -> None:
    """Direct predict entry point (same as `python -m src.cli predict`)."""
    parser = argparse.ArgumentParser(description="Caption one bird photo with a trained decoder.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="best.pt of a captioning run")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--decode", choices=["greedy", "beam"], default=None,
                        help="default: the final model's decoding (beam, k = 3)")
    parser.add_argument("--k", type=int, default=None, help="beam width")
    parser.add_argument("--encoder-checkpoint", type=Path, default=None, help="default: outputs/baseline/best.pth")
    parser.add_argument("--output-dir", type=Path, default=repo_path("outputs/captioning/predictions"),
                        help="where the attention figure goes")
    parser.add_argument("--device", default=None)
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args(argv)
    config = {"run_name": "caption/m4/predict", "output": {"checkpoint_root": "outputs/captioning/checkpoints"},
              "decode": FINAL_DECODE}
    CaptionTask().predict(config, options)


if __name__ == "__main__":
    main()
