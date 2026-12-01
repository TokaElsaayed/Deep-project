"""Benchmark an open-source model on OUR exact CUB splits: CLIP zero-shot and CLIP linear probe.

    python -m src.evaluation.benchmark                                   # openai/clip-vit-base-patch16, GPU ~10 min
    python -m src.evaluation.benchmark --model openai/clip-vit-large-patch14
    python -m src.evaluation.benchmark --smoke                           # 64/32/32 images, ViT-B/32

- Zero-shot: no training at all. Each class becomes the text "a photo of a {name}, a type of bird."
  (the CLIP paper's Birdsnap template); an image gets the class whose text embedding is closest.
- Linear probe: CLIP's image encoder stays frozen; a logistic-regression classifier is trained on
  the 5,092 training images' features, its regularization C is chosen on the 899 validation images,
  and the test split is scored once. Same protocol as our own models, so the numbers are comparable.

Writes outputs/benchmark/clip_<model>.json (+ test predictions CSV). Published numbers from papers
are in docs/report/benchmark.md; they are not computed here.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "openai/clip-vit-base-patch16"
SMOKE_MODEL = "openai/clip-vit-base-patch32"
TEMPLATE = "a photo of a {}, a type of bird."
C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


# ----------------------------------------------------------------------------- pure numpy / sklearn (tested without torch)

def l2_normalize(features: np.ndarray) -> np.ndarray:
    return features / np.linalg.norm(features, axis=1, keepdims=True).clip(min=1e-12)


def zero_shot_predict(image_features: np.ndarray, text_features: np.ndarray) -> np.ndarray:
    """Cosine similarity between each image and each class text; highest wins."""
    return (l2_normalize(image_features) @ l2_normalize(text_features).T).argmax(axis=1)


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}


def linear_probe(train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray,
                 c_grid=C_GRID, seed: int = 42) -> tuple[LogisticRegression, float, dict[float, float]]:
    """Fit one logistic regression per C on train; keep the C with the best validation accuracy."""
    train_x, val_x = l2_normalize(train_x), l2_normalize(val_x)
    validation: dict[float, float] = {}
    best_model, best_c = None, None
    for c in c_grid:
        model = LogisticRegression(C=c, max_iter=2000, random_state=seed)
        model.fit(train_x, train_y)
        validation[c] = float(accuracy_score(val_y, model.predict(val_x)))
        if best_c is None or validation[c] > validation[best_c]:
            best_model, best_c = model, c
    return best_model, best_c, validation


# ----------------------------------------------------------------------------- data + CLIP (torch / transformers)

def load_partitions(splits_csv: Path, dataset_config: Path) -> dict[str, Any]:
    """Raw PIL images for train / validation / test, from the same split file as all our models."""
    from src.data.eda import load_cub_datasets
    from src.data.transfer_dataset import CUBTransferDataset

    splits = pd.read_csv(splits_csv)
    train_source, test_source = load_cub_datasets(yaml.safe_load(Path(dataset_config).read_text(encoding="utf-8")))
    sources = {"train": train_source, "test": test_source}
    return {partition: CUBTransferDataset(splits[splits["partition"] == partition], sources, transform=None)
            for partition in ("train", "validation", "test")}


def _embeddings(output, field: str):
    """get_*_features returns a tensor in transformers 4.x; some versions return an output object."""
    import torch
    if torch.is_tensor(output):
        return output
    value = getattr(output, field, None)
    return value if value is not None else output.pooler_output


def _collate(batch):
    images, labels, ids = zip(*batch)
    return list(images), np.asarray(labels), list(ids)


def encode_images(model, processor, dataset, device, batch_size: int, workers: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    import torch
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=_collate)
    features, labels, ids = [], [], []
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        for images, batch_labels, batch_ids in tqdm(loader, desc="Encoding images"):
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            features.append(_embeddings(model.get_image_features(pixel_values=pixels), "image_embeds").float().cpu().numpy())
            labels.append(batch_labels)
            ids.extend(batch_ids)
    return np.concatenate(features), np.concatenate(labels), ids


def encode_texts(model, tokenizer, names: list[str], device) -> np.ndarray:
    import torch
    texts = [TEMPLATE.format(name) for name in names]
    with torch.no_grad():
        tokens = tokenizer(texts, padding=True, return_tensors="pt").to(device)
        return _embeddings(model.get_text_features(**tokens), "text_embeds").float().cpu().numpy()


# ----------------------------------------------------------------------------- main

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help=f"Hugging Face CLIP model (default {DEFAULT_MODEL}; {SMOKE_MODEL} with --smoke)")
    parser.add_argument("--splits", type=Path, default=ROOT / "outputs/eda/splits.csv")
    parser.add_argument("--dataset-config", type=Path, default=ROOT / "configs/eda.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/benchmark")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tracker", default="none", help="none | mlflow | wandb")
    parser.add_argument("--smoke", action="store_true", help="64/32/32 images: checks the pipeline only")
    args = parser.parse_args(argv)

    import torch
    from transformers import CLIPModel, CLIPProcessor

    from src.data.smoke import make_smoke_splits
    from src.models.registry import class_names
    from src.tracking import get_tracker

    model_name = args.model or (SMOKE_MODEL if args.smoke else DEFAULT_MODEL)
    output_dir = args.output_dir / "smoke" if args.smoke else args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = make_smoke_splits(args.splits, output_dir / "smoke_splits.csv") if args.smoke else args.splits
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    names = class_names()
    print(f"Model: {model_name} | device: {device} | splits: {splits}")

    start = time.perf_counter()
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_name)
    data = load_partitions(splits, args.dataset_config)
    encoded = {p: encode_images(model, processor, data[p], device, args.batch_size, args.workers) for p in data}
    text_features = encode_texts(model, processor.tokenizer, names, device)
    encode_seconds = time.perf_counter() - start

    test_x, test_y, test_ids = encoded["test"]
    zero_shot = zero_shot_predict(test_x, text_features)
    zero_shot_val = zero_shot_predict(encoded["validation"][0], text_features)
    probe, best_c, probe_validation = linear_probe(encoded["train"][0], encoded["train"][1],
                                                   encoded["validation"][0], encoded["validation"][1])
    probe_test = probe.predict(l2_normalize(test_x))

    slug = model_name.split("/")[-1]
    results = {
        "model": model_name,
        "smoke": args.smoke,
        "images": {p: int(len(encoded[p][1])) for p in encoded},
        "prompt_template": TEMPLATE,
        "zero_shot": {"validation": scores(encoded["validation"][1], zero_shot_val), "test": scores(test_y, zero_shot)},
        "linear_probe": {"selected_C": best_c, "validation_accuracy_per_C": {str(c): a for c, a in probe_validation.items()},
                         "test": scores(test_y, probe_test)},
        "encode_seconds": encode_seconds,
        "device": str(device),
        "protocol": "same splits.csv as our models; probe trained on train, C chosen on validation, test scored once",
    }
    (output_dir / f"clip_{slug}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame({"sample_id": test_ids, "true_label": test_y, "zero_shot_pred": zero_shot,
                  "linear_probe_pred": probe_test}).to_csv(output_dir / f"clip_{slug}_test_predictions.csv", index=False)

    tracker = get_tracker(args.tracker, "cub200-classification", ROOT)
    with tracker.run(f"clip_{slug}" + ("-smoke" if args.smoke else ""),
                     {"origin": "live", "family": "benchmark", "model": model_name, "smoke": str(args.smoke).lower()}):
        tracker.log_params({"model": model_name, "template": TEMPLATE, "selected_C": best_c, "c_grid": list(C_GRID)})
        tracker.log_metrics({"zero_shot_test_accuracy": results["zero_shot"]["test"]["accuracy"],
                             "zero_shot_test_macro_f1": results["zero_shot"]["test"]["macro_f1"],
                             "linear_probe_test_accuracy": results["linear_probe"]["test"]["accuracy"],
                             "linear_probe_test_macro_f1": results["linear_probe"]["test"]["macro_f1"]})
        tracker.log_artifact(output_dir / f"clip_{slug}.json")

    print(f"Zero-shot     test accuracy {results['zero_shot']['test']['accuracy']:.2%}  "
          f"macro F1 {results['zero_shot']['test']['macro_f1']:.2%}")
    print(f"Linear probe  test accuracy {results['linear_probe']['test']['accuracy']:.2%}  "
          f"macro F1 {results['linear_probe']['test']['macro_f1']:.2%}  (C={best_c}, chosen on validation)")
    print(f"Saved {output_dir / f'clip_{slug}.json'}")


if __name__ == "__main__":
    main()
