"""One command to evaluate a trained caption decoder (Task 2.2, Member 3 for Member 4's model).

    # validation: pick the model, epoch and decoding here (as often as needed)
    python -m src.evaluation.caption_evaluate --checkpoint <ckpt> --split validation --run caption/m4/lstm-greedy \\
        --root /content/drive/MyDrive/dl_project --tracker mlflow
    python -m src.evaluation.caption_evaluate --checkpoint <ckpt> --split validation --decode beam --k 3 \\
        --run caption/m4/lstm-beam3 --tracker mlflow
    # Member 4's own checkpoint format: name their loading function (see "loader hook" below)
    python -m src.evaluation.caption_evaluate --checkpoint <ckpt> --loader src.models.caption_decoder:load_for_eval ...
    # test: ONCE, for the final model (team plan: the test set is only for the final evaluation)
    python -m src.evaluation.caption_evaluate --checkpoint <ckpt> --split test --final --run caption/m4/final ...
    # a predictions file from anywhere ({"image_id": "caption", ...}) goes through exactly the same scoring
    python -m src.evaluation.caption_evaluate --predictions preds.json --split validation --run caption/m4/x

What it does, in order: load the decoder (loader hook) and check it against vocab.json and the cached
features -> generate one caption per image from the cached features -> score with caption_metrics.evaluate
(same normalization and references as every other system) + diagnostics -> runs.csv, scores/<run>/ ->
the shared tracker (src/tracking via caption_tracking: params, metrics, artifacts; tag type experiment or
final) -> example / best / worst figures, comparison chart.

WHAT IT NEEDS FROM THE DECODER (team plan's interface):
    model.generate(features, method="greedy" | "beam", k=...) -> list of token-id lists, one per image
  * features: the cached maps, float32 [B, C, H, W] (512 x 8 x 8 in the main setting), on the model's device;
  * k is passed only for beam search (a decoder that calls it `beam_size` works too), and max_len only if
    generate() has a `max_len` parameter (then vocab.json's max_len, 26);
  * a [B, T] tensor is accepted as well as a list; a leading <start>, <pad> and anything after the first
    <end> are ignored when the ids are turned into words.

LOADER HOOK: --loader "module.path:function" (or evaluation.loader in the config), called as
    function(checkpoint_path, vocab, device) -> model, or (model, info)
  info is optional; with it the command checks more and logs more. Recognized keys: vocab_fingerprint (checked
  against vocab.json), encoder_sha256 + input_size (pick and check the cached-features folder), name, and
  anything else (logged as train.* params). The default loader reads checkpoints written by the OPTIONAL helper
  `save_decoder_checkpoint`; Member 4 does not have to use it.
The encoder is not needed: the features are cached from the frozen encoder, so it cannot have changed.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from src.data.caption_features import file_sha256, load_features
from src.data.caption_source import DEFAULT_CONFIG, load_config, partition_name
from src.data.caption_vocab import Vocabulary

CHECKPOINT_FORMAT = "cub200-caption-decoder/1"
DECODE_METHODS = ("greedy", "beam")
DEFAULT_LOADER = "src.evaluation.caption_evaluate:load_decoder"


def resolve(target: str):
    """'module.path:function' -> the function."""
    module, _, name = target.partition(":")
    if not module or not name:
        raise ValueError(f"expected 'module.path:function', got {target!r}")
    return getattr(importlib.import_module(module), name)


# ----------------------------------------------------------------------------- optional checkpoint helper
def save_decoder_checkpoint(path: Path | str, model: torch.nn.Module, builder: str, model_config: Mapping,
                            vocab: Vocabulary, features: Mapping | Path | str, extra: Mapping | None = None,
                            vocab_path: Path | str | None = None) -> Path:
    """OPTIONAL helper for Member 4: one file the default loader can rebuild and check.

    Saves, as the team plan requires, the vocabulary WITH the model: the whole vocab.json content, its
    fingerprint and the path it came from. Also: the weights, builder ("module.path:function" taking
    (model_config, vocab) -> nn.Module), model_config, which cached features it was trained on, and `extra`
    (epoch, val loss, hyperparameters...). Any other format works too, through a loader hook.
    """
    resolve(builder)                                            # fail now, not at evaluation time
    if not isinstance(features, Mapping):
        features_path = Path(features)
        features = load_features(features_path if features_path.suffix == ".pt" else features_path / "train.pt")
    payload = {
        "format": CHECKPOINT_FORMAT,
        "builder": builder,
        "model_config": dict(model_config),
        "state_dict": model.state_dict(),
        "vocab": vocab.to_dict(),
        "vocab_fingerprint": vocab.fingerprint(),
        "vocab_path": str(vocab_path) if vocab_path is not None else None,
        "features": {"encoder": features["encoder"], "encoder_sha256": features["encoder_sha256"],
                     "input_size": int(features["input_size"]), "shape": list(features["features"].shape[1:])},
        "extra": dict(extra or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_decoder(path: Path | str, vocab: Vocabulary, device: str | torch.device = "cpu"):
    """The default loader hook: reads a save_decoder_checkpoint file. Returns (model, info)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} was not written by save_decoder_checkpoint. For another checkpoint format, "
                         "pass --loader module.path:function (see this module's docstring).")
    saved = Vocabulary(checkpoint["vocab"]["itos"], checkpoint["vocab"]["max_len"])
    if saved.fingerprint() != checkpoint["vocab_fingerprint"]:
        raise ValueError(f"{path}: the saved vocabulary does not match its own fingerprint (corrupt checkpoint).")
    model = resolve(checkpoint["builder"])(checkpoint["model_config"], saved)
    model.load_state_dict(checkpoint["state_dict"])
    features = checkpoint["features"]
    info = {"name": checkpoint["builder"], "vocab_fingerprint": checkpoint["vocab_fingerprint"],
            "vocab_path": checkpoint.get("vocab_path"), "encoder_sha256": features["encoder_sha256"],
            "input_size": features["input_size"], "model": checkpoint["model_config"], **checkpoint.get("extra", {})}
    return model.to(device), info


def load_model(loader: str, path: Path | str, vocab: Vocabulary, device: str | torch.device):
    """Call the loader hook; check what it can check. Returns (model in eval mode, info dict)."""
    result = resolve(loader)(Path(path), vocab, device)
    model, info = (result if isinstance(result, tuple) else (result, {}))
    info = dict(info or {})
    if not callable(getattr(model, "generate", None)):
        raise TypeError(f"{loader} returned a {type(model).__name__} without a generate() method.")
    fingerprint = info.get("vocab_fingerprint")
    if fingerprint is None:
        print(f"Note: {loader} gave no vocab_fingerprint, so the vocabulary match with vocab.json "
              f"({vocab.fingerprint()}) is NOT checked.")
    elif fingerprint != vocab.fingerprint():
        raise ValueError(f"{path} was trained with vocabulary {fingerprint}, but vocab.json is {vocab.fingerprint()}: "
                         "the token ids would not match.")
    return model.to(device).eval(), info


def features_folder(cfg: dict, encoder_sha256: str | None = None, input_size: int | None = None) -> Path:
    """The cached-features folder features/<encoder_hash>_<input_size>/ for this encoder and size.

    Defaults to the config's encoder (encoder.checkpoint, encoder.input_size) when the loader does not say.
    """
    if encoder_sha256 is None:
        encoder_sha256 = file_sha256(cfg["encoder"]["checkpoint"])
    input_size = int(input_size or cfg["encoder"]["input_size"])
    for folder in sorted(Path(cfg["features_dir"]).glob(f"*_{input_size}")):
        report = folder / "features_report.json"
        if report.is_file():
            if json.loads(report.read_text(encoding="utf-8")).get("encoder_sha256") == encoder_sha256:
                return folder
            continue
        sample = next(iter(sorted(folder.glob("*.pt"))), None)
        if sample is not None and load_features(sample).get("encoder_sha256") == encoder_sha256:
            return folder
    raise FileNotFoundError(f"No cached features in {cfg['features_dir']} for encoder SHA-256 {encoder_sha256[:12]}... "
                            f"at {input_size}. Run src.data.caption_prepare (or src.data.caption_features) "
                            "with the same --root first.")


# ----------------------------------------------------------------------------- generation
def _generate_kwargs(model, method: str, k: int, max_len: int) -> dict:
    """Keyword arguments for model.generate, adapted to its signature (k or beam_size; max_len if it has one)."""
    params = inspect.signature(model.generate).parameters
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = {"method": method}
    if method == "beam":
        if "k" in params or takes_any:
            kwargs["k"] = k
        elif "beam_size" in params:
            kwargs["beam_size"] = k
        else:
            raise TypeError("generate() has no `k` (or `beam_size`) parameter for beam search.")
    if "max_len" in params:
        kwargs["max_len"] = max_len
    return kwargs


def _token_rows(output) -> list[list[int]]:
    """A list of token lists (the plan's interface) or a [B, T] tensor -> list of int lists."""
    if torch.is_tensor(output):
        if output.dim() != 2:
            raise ValueError(f"generate() returned a tensor of shape {tuple(output.shape)}, expected [B, T].")
        return output.cpu().tolist()
    return [[int(t) for t in (row.cpu().tolist() if torch.is_tensor(row) else row)] for row in output]


@torch.no_grad()
def generate_captions(model, payload: Mapping, vocab: Vocabulary, method: str = "greedy", k: int = 1,
                      batch_size: int = 64, device: str | torch.device | None = None) -> dict[str, str]:
    """{image_id: caption} for every image of a cached-features payload."""
    if method not in DECODE_METHODS:
        raise ValueError(f"decode must be one of {DECODE_METHODS}, got {method!r}")
    if device is None:
        first = next(iter(model.parameters()), None)
        device = first.device if first is not None else "cpu"
    kwargs = _generate_kwargs(model, method, k, vocab.max_len)
    features, ids = payload["features"], list(payload["image_ids"])
    predictions = {}
    for start in range(0, len(ids), batch_size):
        batch = features[start:start + batch_size].to(device=device, dtype=torch.float32)
        rows = _token_rows(model.generate(batch, **kwargs))
        if len(rows) != batch.shape[0]:
            raise ValueError(f"generate() returned {len(rows)} captions for {batch.shape[0]} images.")
        for image_id, row in zip(ids[start:start + batch_size], rows):
            predictions[image_id] = vocab.decode(row)
    return predictions


# ----------------------------------------------------------------------------- one evaluation
def record_run(cfg: dict, run: str, split: str, predictions: Mapping[str, str], tracker=None, params: Mapping | None = None,
               extra_params: Mapping | None = None, notes: str = "", refs: Mapping[str, Sequence[str]] | None = None,
               train_captions: Sequence[str] | None = None, figures: bool = True, meteor: bool = True,
               final: bool = False) -> dict:
    """Score predictions and record them everywhere: runs.csv, scores/<run>/, the tracker, figures.

    The test split needs final=True: it is scored once, for the final model (team plan).
    """
    from src.data.caption_dataset import references
    from src.data.caption_source import captions_by_image, ensure_caption_table
    from src.evaluation.caption_metrics import score_and_record
    from src.evaluation.caption_tracking import log_config, member_of, run_context, run_tags
    from src.tracking import NoOpTracker, flatten

    split = partition_name(split)
    if split == "test" and not final:
        raise PermissionError("The test split is scored once, for the final model: add --final (final=True). "
                              "Choose the model, epoch and decoding on validation.")
    if split == "train":
        raise ValueError("Score validation or test; train captions are what the decoder was fitted on.")
    if refs is None or train_captions is None:
        table = ensure_caption_table(cfg)
        refs = refs if refs is not None else references(cfg, split, table)
        if train_captions is None:
            train_captions = [c for caps in captions_by_image(table, "train").values() for c in caps]
    missing, extra = sorted(set(refs) - set(predictions)), sorted(set(predictions) - set(refs))
    if missing or extra:
        raise ValueError(f"Predictions do not cover the {split} split: {len(missing)} images without a caption "
                         f"(e.g. {missing[:3]}), {len(extra)} captions for images not in it (e.g. {extra[:3]}).")
    tracker = tracker or NoOpTracker()
    params = dict(params or {})
    context = run_context(cfg, **{k: params.pop(k) for k in ("encoder_sha256", "features_folder", "input_size",
                                                              "vocab_fingerprint") if k in params})
    extra = {"task": "caption", "member": member_of(run), "split": split, "final": final, **(extra_params or {})}
    with tracker.run(f"{run}/{split}", tags=run_tags(cfg, "final" if final else "experiment")):
        tracker.log_params(flatten({"run": run, "notes": notes, **extra, **context, **params}))
        log_config(tracker, cfg)
        result = score_and_record(cfg, run, split, predictions, {i: refs[i] for i in predictions}, train_captions,
                                  notes, tracker, meteor)
        run_dir = Path(cfg["output_dir"]) / "scores" / run.replace("/", "__")
        artifacts = [run_dir / f"{split}_{name}" for name in ("predictions.json", "scores.json", "per_image.csv")]
        if figures:
            from src.visualization.caption_figures import plot_comparison, run_examples
            artifacts += run_examples(cfg, run, split, dict(predictions))
            artifacts.append(plot_comparison(Path(cfg["output_dir"]) / "runs.csv", split,
                                             Path(cfg["output_dir"]) / "figures" / f"comparison_{split}.png"))
        for path in artifacts:
            if Path(path).is_file():
                tracker.log_artifact(Path(path))
    return result


def evaluate_checkpoint(cfg: dict, checkpoint_path: Path | str, split: str, run: str, method: str | None = None,
                        k: int | None = None, batch_size: int | None = None, device: str | None = None,
                        loader: str | None = None, tracker=None, final: bool = False, figures: bool = True,
                        meteor: bool = True, refs=None, train_captions=None, notes: str = "") -> dict:
    """Checkpoint -> (loader hook) -> captions for every image of the split -> record_run."""
    settings = cfg.get("evaluation", {})
    method = method or settings.get("decode", "greedy")
    k = int(k or (settings.get("k", 3) if method == "beam" else 1))
    batch_size = int(batch_size or settings.get("batch_size", 64))
    loader = loader or settings.get("loader") or DEFAULT_LOADER
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    split = partition_name(split)
    if split == "test" and not final:        # check before spending time on generation
        raise PermissionError("The test split is scored once, for the final model: add --final.")
    vocab = Vocabulary.load(cfg["vocab_file"])
    model, info = load_model(loader, checkpoint_path, vocab, device)
    folder = features_folder(cfg, info.get("encoder_sha256"), info.get("input_size"))
    payload = load_features(folder / f"{split}.pt")
    if info.get("encoder_sha256") not in (None, payload["encoder_sha256"]):
        raise ValueError(f"{folder / (split + '.pt')} comes from a different encoder than the decoder was trained on.")
    name = info.get("name", Path(checkpoint_path).name)
    print(f"{run}: {name} on {split} ({len(payload['image_ids'])} images, {folder.name}), decode {method}"
          + (f" (k {k})" if method == "beam" else "") + f", {device}")
    predictions = generate_captions(model, payload, vocab, method, k, batch_size, device)
    known = {"name", "vocab_fingerprint", "vocab_path", "encoder_sha256", "input_size", "model"}
    params = {"decode": method, "k": k if method == "beam" else None, "max_len": vocab.max_len, "loader": loader,
              "checkpoint": str(checkpoint_path), "checkpoint_sha256": file_sha256(checkpoint_path)[:12],
              "decoder": name, "vocab_fingerprint": vocab.fingerprint(),
              "vocab_checked": info.get("vocab_fingerprint") is not None, "features_folder": folder.name,
              "encoder_sha256": payload["encoder_sha256"], "input_size": payload.get("input_size"),
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
              if isinstance(model, torch.nn.Module) else None,
              "model": info.get("model", {}), "train": {key: v for key, v in info.items() if key not in known}}
    notes = notes or f"{name}, {folder.name}, decode {method}" + (f" k {k}" if method == "beam" else "")
    return record_run(cfg, run, split, predictions, tracker, params, {"source": "checkpoint"}, notes, refs,
                      train_captions, figures, meteor, final)


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="decoder checkpoint (any format, see --loader)")
    source.add_argument("--predictions", type=Path, help='JSON {"image_id": "caption", ...}')
    parser.add_argument("--split", required=True, help="validation | test (test needs --final)")
    parser.add_argument("--run", required=True, help="run name, e.g. caption/m4/lstm-greedy")
    parser.add_argument("--final", action="store_true", help="allow the test split: the one final evaluation")
    parser.add_argument("--decode", choices=DECODE_METHODS, default=None, help="default: evaluation.decode in config")
    parser.add_argument("--k", "--beam-size", dest="k", type=int, default=None,
                        help="beam width for --decode beam (default: evaluation.k in config)")
    parser.add_argument("--loader", default=None, help="'module.path:function' that loads the checkpoint "
                                                       "(default: evaluation.loader, else save_decoder_checkpoint's format)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--notes", default="")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", default=None, help="folder with features/, tokens/, captions.csv (Drive on Colab)")
    parser.add_argument("--tracker", default=None, help="none | mlflow | wandb (default: tracking.backend)")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--no-meteor", action="store_true", help="skip METEOR (no Java)")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    from src.evaluation.caption_tracking import caption_tracker
    cfg = load_config(args.config, root=args.root, smoke=args.smoke)
    tracker = caption_tracker(cfg, args.tracker)
    common = dict(tracker=tracker, final=args.final, figures=not args.no_figures, meteor=not args.no_meteor)
    if args.checkpoint is not None:
        evaluate_checkpoint(cfg, args.checkpoint, args.split, args.run, args.decode, args.k, args.batch_size,
                            args.device, args.loader, notes=args.notes, **common)
    else:
        predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
        record_run(cfg, args.run, args.split, predictions, params={"predictions": str(args.predictions)},
                   extra_params={"source": "predictions"}, notes=args.notes, **common)


if __name__ == "__main__":
    main()
