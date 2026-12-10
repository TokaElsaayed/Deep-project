"""BLIP zero-shot captioning benchmark (Task 2.2, Member 3; Spec 5.11).

BLIP (Li et al., 2022, "BLIP: Bootstrapping Language-Image Pre-training") is an open-source captioner
pretrained on web-scale image-text pairs; the Hugging Face captioning checkpoints are fine-tuned on COCO
captions (see their model cards; verify before citing). We run it ZERO-SHOT (never
trained on CUB) on OUR split and score it with OUR metrics (src/evaluation/caption_metrics.py), with the
same text normalization, against the same 10 references per image.

    python -m src.evaluation.caption_benchmark --split test                        # all 5,794 test images (GPU)
    python -m src.evaluation.caption_benchmark --split test --limit 500            # fixed random subset (CPU)
    python -m src.evaluation.caption_benchmark --model Salesforce/blip-image-captioning-large --split test
    python -m src.evaluation.caption_benchmark --smoke

What is NOT the same as our models (and must be stated next to its score, team plan section 7):
  * input: BLIP's own processor (the full photo resized to 384 x 384, its own mean/std), not our
    128 x 128 center crop. Each model gets the input it was trained for;
  * BLIP is far larger (its parameter count is measured and saved in the *_meta.json) and pretrained on
    web data; our decoders are trained on 5,092 CUB images;
  * BLIP learned COCO's caption style ("a bird sitting on a branch"), not CUB's part-and-color
    descriptions ("this bird has a red crown and white wingbars"). Much of the gap is style, not vision.
Predictions are saved after every batch, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.data.caption_source import (DEFAULT_CONFIG, captions_by_image, ensure_caption_table, load_config,
                                     load_sources, partition_name, read_splits)
from src.data.eda import _image_object


def model_tag(model_name: str) -> str:
    return model_name.split("/")[-1].replace("image-captioning-", "")       # blip-base, blip-large


def select_rows(cfg: dict, split: str, limit: int | None, seed: int):
    rows = read_splits(cfg)
    rows = rows[rows["partition"] == partition_name(split)]
    if limit is not None and limit < len(rows):
        rows = rows.sample(n=limit, random_state=seed)       # fixed seed: never hand-picked images
    return rows.reset_index(drop=True)


def benchmark_settings(cfg: dict, model: str | None = None, batch_size: int | None = None, num_beams: int | None = None,
                       max_new_tokens: int | None = None) -> dict:
    """BLIP settings: the `benchmark:` block of the config, each overridden by an argument that is not None."""
    settings = dict(cfg["benchmark"])
    for key, value in (("model", model), ("batch_size", batch_size), ("num_beams", num_beams),
                       ("max_new_tokens", max_new_tokens)):
        if value is not None:
            settings[key] = value
    return settings


@torch.no_grad()
def run_blip(cfg: dict, split: str, model_name: str | None = None, limit: int | None = None,
             batch_size: int | None = None, num_beams: int | None = None, max_new_tokens: int | None = None,
             device: str | None = None, prompt: str | None = None) -> Path:
    """Caption the split's images with BLIP; returns the predictions JSON ({image_id: caption}).

    Settings left as None come from the config's `benchmark:` block.
    """
    from transformers import BlipForConditionalGeneration, BlipProcessor

    settings = benchmark_settings(cfg, model_name, batch_size, num_beams, max_new_tokens)
    model_name, batch_size = settings["model"], int(settings["batch_size"])
    num_beams, max_new_tokens = int(settings["num_beams"]), int(settings["max_new_tokens"])

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    split = partition_name(split)
    rows = select_rows(cfg, split, limit, cfg["seed"])
    out_dir = Path(cfg["output_dir"]) / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_n{len(rows)}" if limit is not None else ""
    path = out_dir / f"{model_tag(model_name)}_{split}{suffix}_predictions.json"
    predictions = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    todo = rows[~rows["image_id"].isin(predictions)]
    print(f"{model_name} on {split}: {len(rows)} images, {len(predictions)} already done, {len(todo)} to go ({device})")
    if len(todo) == 0:
        return path

    processor = BlipProcessor.from_pretrained(model_name)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = BlipForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    sources = load_sources(cfg)
    start = time.time()
    for begin in range(0, len(todo), batch_size):
        chunk = todo.iloc[begin:begin + batch_size]
        images = []
        for _, row in chunk.iterrows():
            with _image_object(sources[str(row["split"])][int(row["index"])]["image"]) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, text=[prompt] * len(images) if prompt else None, return_tensors="pt")
        inputs = {k: (v.to(device, dtype) if v.is_floating_point() else v.to(device)) for k, v in inputs.items()}
        output = model.generate(**inputs, num_beams=num_beams, max_new_tokens=max_new_tokens)
        for image_id, text in zip(chunk["image_id"], processor.batch_decode(output, skip_special_tokens=True)):
            predictions[image_id] = text.strip()
        path.write_text(json.dumps(predictions, indent=0) + "\n", encoding="utf-8")
        done = begin + len(chunk)
        print(f"  {done}/{len(todo)} images, {time.time() - start:.0f} s", flush=True)
    import transformers

    meta = {"model": model_name, "revision": model_revision(model_name), "transformers": transformers.__version__,
            "split": split, "n_images": len(rows), "limit": limit, "seed": cfg["seed"],
            "num_beams": num_beams, "max_new_tokens": max_new_tokens, "prompt": prompt, "device": device,
            "input": "BLIP processor: full photo resized to 384x384 (not our 128x128 crop)",
            "parameters": sum(p.numel() for p in model.parameters()), "seconds": round(time.time() - start, 1)}
    path.with_name(path.stem.replace("_predictions", "_meta") + ".json").write_text(json.dumps(meta, indent=2) + "\n",
                                                                                     encoding="utf-8")
    return path


def model_revision(model_name: str) -> str | None:
    """Commit hash of the Hugging Face snapshot that was loaded (read from the local cache path, works offline)."""
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(model_name, "config.json")
    return Path(cached).parent.name if isinstance(cached, (str, Path)) else None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--model", default=None, help="default: benchmark.model in the config")
    parser.add_argument("--limit", type=int, default=None, help="a fixed random subset of this many images")
    parser.add_argument("--batch-size", type=int, default=None, help="default: benchmark.batch_size in the config")
    parser.add_argument("--beams", type=int, default=None, help="default: benchmark.num_beams in the config")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="default: benchmark.max_new_tokens")
    parser.add_argument("--prompt", default=None, help='optional text prefix, e.g. "a picture of a bird"')
    parser.add_argument("--device", default=None)
    parser.add_argument("--tracker", default=None, help="none | mlflow | wandb (default: tracking.backend)")
    parser.add_argument("--no-meteor", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="8 images of the smoke split")
    args = parser.parse_args(argv)

    from src.evaluation.caption_metrics import score_and_record
    from src.evaluation.caption_tracking import caption_tracker, log_config, run_context, run_tags
    cfg = load_config(args.config, root=args.root, smoke=args.smoke)
    limit = 8 if args.smoke else args.limit
    settings = benchmark_settings(cfg, args.model, args.batch_size, args.beams, args.max_new_tokens)
    args.model, args.batch_size, args.beams, args.max_new_tokens = (
        settings["model"], settings["batch_size"], settings["num_beams"], settings["max_new_tokens"])
    path = run_blip(cfg, args.split, args.model, limit, args.batch_size, args.beams, args.max_new_tokens,
                    args.device, args.prompt)
    predictions = json.loads(path.read_text(encoding="utf-8"))
    table = ensure_caption_table(cfg)
    refs = captions_by_image(table, args.split)
    train_captions = [c for caps in captions_by_image(table, "train").values() for c in caps]
    split = partition_name(args.split)
    run = f"benchmark/{model_tag(args.model)}-zeroshot" + (f"-n{len(predictions)}" if limit else "")
    # The settings that PRODUCED the predictions: from the meta file when it exists (scoring a saved file),
    # otherwise the ones just used.
    meta_path = path.with_name(path.stem.replace("_predictions", "_meta") + ".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    used = {"model": meta.get("model", args.model), "revision": meta.get("revision") or model_revision(args.model),
            "transformers": meta.get("transformers"), "num_beams": meta.get("num_beams", args.beams),
            "max_new_tokens": meta.get("max_new_tokens", args.max_new_tokens), "prompt": meta.get("prompt", args.prompt),
            "device": meta.get("device"), "parameters": meta.get("parameters")}
    notes = (f"zero-shot, beams {used['num_beams']}, BLIP processor 384x384 full image (ours: 128x128 crop)"
             + (f", random subset of {len(predictions)} (seed {cfg['seed']})" if limit else ""))
    context = run_context(cfg, encoder_sha256=None, input_size=384,
                          features_folder=None)   # BLIP: its own vision encoder and processor, not our features
    tracker = caption_tracker(cfg, args.tracker)
    with tracker.run(f"caption/m3/{run}/{split}", tags=run_tags(cfg, "baseline")):
        tracker.log_params({"run": run, "split": split, "task": "caption", "member": "m3", "benchmark": True,
                            "limit": limit, "predictions": str(path), "notes": notes, **context,
                            **{f"blip_{k}": v for k, v in used.items()},
                            "encoder": "BLIP's own vision encoder (not the scratch ResNet)"})
        log_config(tracker, cfg)
        score_and_record(cfg, run, split, predictions, {i: refs[i] for i in predictions}, train_captions, notes,
                         tracker, meteor=not args.no_meteor)
        tracker.log_artifact(path)
        tracker.log_artifact(meta_path)


if __name__ == "__main__":
    main()
