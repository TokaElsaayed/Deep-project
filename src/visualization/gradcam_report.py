"""Grad-CAM report: scratch ResNet vs transfer models on the same test images.

    python -m src.visualization.gradcam_report --config configs/gradcam.yaml
    python -m src.visualization.gradcam_report --smoke          # random weights + synthetic images, CPU, seconds

Examples are chosen from the saved test predictions (no full test-set pass needed), with a fixed
seed. Every chosen image is re-predicted live and compared with the saved CSV before it is
explained, so a model/preprocessing mismatch (like the 22.6% bug) stops the run instead of
producing misleading heatmaps.

Writes to <output_dir>:
  gradcam_<model>.png       4 correct + 4 wrong per model; wrong ones show the predicted AND the true class
  gradcam_side_by_side.png  the same images under each model, grouped by which models got them right
  gradcam_confused_pairs.png most-confused class pairs of the reference model
  selection.csv             every candidate image, whether it was used, and why
  summary.json              checkpoints, target layers, map sizes, live-check results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from src.visualization.gradcam import GradCAM, GradCAMResult
from src.visualization.gradcam_figures import CORRECT_COLOR, WRONG_COLOR, Panel, save_panel_grid
from src.visualization.gradcam_targets import SUPPORTED_MODELS, GradCAMTarget, load_target

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "gradcam.yaml"
NUM_CLASSES = 200

# Agreement groups for the side-by-side figure: (first model correct, second model correct).
SIDE_BY_SIDE_GROUPS = {
    "both_correct": (True, True),
    "only_second_correct": (False, True),
    "only_first_correct": (True, False),
    "both_wrong": (False, False),
}


# ----------------------------------------------------------------------------- predictions & selection

def load_predictions(path: Path) -> pd.DataFrame:
    """Saved test predictions -> sample_id, true_label, predicted_label (scratch CSV calls the id image_id)."""
    frame = pd.read_csv(path).rename(columns={"image_id": "sample_id"})
    missing = {"sample_id", "true_label", "predicted_label"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    return frame[["sample_id", "true_label", "predicted_label"]].astype(int)


def merge_predictions(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per test image: sample_id, true_label, pred_<model>. All models must cover the same images
    with the same labels; otherwise they were not evaluated on the same test split."""
    merged: pd.DataFrame | None = None
    for name, frame in predictions.items():
        frame = frame.rename(columns={"predicted_label": f"pred_{name}"})
        if merged is None:
            merged = frame
            continue
        if set(frame["sample_id"]) != set(merged["sample_id"]):
            raise ValueError(f"{name} predictions cover different test images than the other models.")
        merged = merged.merge(frame, on="sample_id", suffixes=("", "_other"), validate="one_to_one")
        if (merged["true_label"] != merged["true_label_other"]).any():
            raise ValueError(f"{name} predictions disagree with the other models on true labels.")
        merged = merged.drop(columns="true_label_other")
    if merged is None:
        raise ValueError("No predictions given.")
    return merged.sort_values("sample_id").reset_index(drop=True)


def select_examples(merged: pd.DataFrame, models: list[str], side_models: list[str], reference: str | None,
                    per_model: int, side_by_side: int, confused_pairs: int, oversample: int, seed: int) -> pd.DataFrame:
    """Candidate images per figure slot, in random order (fixed seed). Each slot needs `needed` images;
    `oversample` x that many candidates are listed so mismatching ones can be skipped later."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    def add(mask: pd.Series, figure: str, group: str, needed: int, role: str = "", **extra) -> None:
        ids = rng.permutation(merged.loc[mask, "sample_id"].to_numpy())[: needed * oversample]
        for rank, sample_id in enumerate(ids):
            rows.append({"figure": figure, "group": group, "role": role, "rank": rank,
                         "needed": needed, "sample_id": int(sample_id), **extra})

    truth = merged["true_label"]
    for model in models:
        correct = merged[f"pred_{model}"] == truth
        add(correct, f"grid_{model}", "correct", per_model)
        add(~correct, f"grid_{model}", "wrong", per_model)

    if len(side_models) >= 2 and side_by_side:
        first = merged[f"pred_{side_models[0]}"] == truth
        second = merged[f"pred_{side_models[1]}"] == truth
        for group, (first_ok, second_ok) in SIDE_BY_SIDE_GROUPS.items():
            add((first == first_ok) & (second == second_ok), "side_by_side", group, side_by_side)

    if reference in models and confused_pairs:
        predicted = merged[f"pred_{reference}"]
        errors = merged[predicted != truth]
        counts = (errors.groupby(["true_label", f"pred_{reference}"]).size().reset_index(name="count")
                  .sort_values(["count", "true_label", f"pred_{reference}"], ascending=[False, True, True])
                  .head(confused_pairs))
        for number, (true_class, predicted_class, count) in enumerate(counts.itertuples(index=False), start=1):
            pair = {"pair_true": int(true_class), "pair_pred": int(predicted_class), "pair_count": int(count)}
            add((truth == true_class) & (predicted == predicted_class), "confused_pairs", f"pair{number}", 1,
                role="confused", **pair)
            add((truth == predicted_class) & (predicted == predicted_class), "confused_pairs", f"pair{number}", 1,
                role="reference", **pair)
    return pd.DataFrame(rows)


def figure_models(figure: str, side_models: list[str], reference: str | None) -> list[str]:
    if figure.startswith("grid_"):
        return [figure[len("grid_"):]]
    if figure == "side_by_side":
        return side_models
    if figure == "confused_pairs":
        return [reference]
    raise ValueError(figure)


def finalize_selection(selection: pd.DataFrame, live_ok: dict[tuple[str, int], bool],
                       side_models: list[str], reference: str | None) -> pd.DataFrame:
    """Use the first `needed` candidates per slot whose live predictions match the saved CSV."""
    selection = selection.copy()
    selection["used"] = False
    selection["status"] = "not needed"
    for _, index in selection.groupby(["figure", "group", "role"], sort=False).groups.items():
        taken = 0
        for i in selection.loc[index].sort_values("rank").index:
            row = selection.loc[i]
            if taken >= row["needed"]:
                break
            bad = [m for m in figure_models(row["figure"], side_models, reference)
                   if not live_ok[(m, int(row["sample_id"]))]]
            if bad:
                selection.at[i, "status"] = "skipped: live prediction differs from saved CSV for " + ", ".join(bad)
            else:
                selection.at[i, "used"] = True
                selection.at[i, "status"] = "used"
                taken += 1
    return selection


# ----------------------------------------------------------------------------- data

def rgb_image(field: Any) -> Image.Image:
    from src.data.eda import _image_object
    from src.training.train_scratch_resnet import to_pil
    if isinstance(field, (dict, str, Path)):
        return _image_object(field).convert("RGB")
    return to_pil(field)


def class_names_from(dataset: Any) -> list[str]:
    try:
        names = dataset.features["label"].names
        if len(names) == NUM_CLASSES:
            return [str(name).replace("_", " ") for name in names]
    except (AttributeError, KeyError, TypeError):
        pass
    return [f"Class {i}" for i in range(NUM_CLASSES)]


def load_test_images(splits_path: Path, sample_ids: set[int], dataset_id: str, split: str,
                     expected_labels: dict[int, int]) -> tuple[dict[int, Image.Image], list[str]]:
    from src.training.train_scratch_resnet import load_hf_split
    splits = pd.read_csv(splits_path)
    test = splits[splits["partition"] == "test"].set_index("id")
    source = load_hf_split(dataset_id, split)
    images = {}
    for sample_id in sorted(sample_ids):
        row = test.loc[sample_id]
        record = source[int(row["index"])]
        labels = {int(row["label"]), int(record["label"]), expected_labels[sample_id]}
        if len(labels) != 1:
            raise ValueError(f"Label mismatch for test image {sample_id}: splits/dataset/predictions = {labels}")
        images[sample_id] = rgb_image(record["image"])
    return images, class_names_from(source)


@torch.no_grad()
def predict_live(target: GradCAMTarget, tensors: list[torch.Tensor], device: torch.device, batch_size: int = 32) -> list[int]:
    target.model.eval()
    predictions: list[int] = []
    for start in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[start:start + batch_size]).to(device)
        predictions.extend(target.model(batch).float().argmax(1).cpu().tolist())
    return predictions


# ----------------------------------------------------------------------------- report

class Explainer:
    """Caches preprocessed inputs and Grad-CAM results per (model, image, class)."""

    def __init__(self, targets: dict[str, GradCAMTarget], images: dict[int, Image.Image]):
        self.targets = targets
        self.images = images
        self.cams = {name: GradCAM(t.model, t.target_layer) for name, t in targets.items()}
        self._inputs: dict[tuple[str, int], torch.Tensor] = {}
        self._results: dict[tuple[str, int, int], GradCAMResult] = {}

    def tensor(self, model: str, sample_id: int) -> torch.Tensor:
        key = (model, sample_id)
        if key not in self._inputs:
            self._inputs[key] = self.targets[model].preprocess(self.images[sample_id])
        return self._inputs[key]

    def display(self, model: str, sample_id: int) -> np.ndarray:
        return self.targets[model].display(self.tensor(model, sample_id))

    def explain(self, model: str, sample_id: int, class_index: int) -> GradCAMResult:
        key = (model, sample_id, class_index)
        if key not in self._results:
            self._results[key] = self.cams[model](self.tensor(model, sample_id), class_index)
        return self._results[key]

    def close(self) -> None:
        for cam in self.cams.values():
            cam.close()


def short(name: str, limit: int = 26) -> str:
    return name if len(name) <= limit else name[: limit - 1] + "…"


def build_report(selection: pd.DataFrame, merged: pd.DataFrame, explainer: Explainer, names: list[str],
                 labels: dict[str, str], models: list[str], side_models: list[str], reference: str | None,
                 output_dir: Path, title_suffix: str = "") -> list[str]:
    used = selection[selection["used"]].merge(merged, on="sample_id", how="left")
    written: list[str] = []

    def panel(model: str, sample_id: int, class_index: int, prefix: str, color: str) -> Panel:
        result = explainer.explain(model, sample_id, class_index)
        return Panel(image=explainer.display(model, sample_id), heatmap=result.heatmap, color=color,
                     title=f"{prefix}: {short(names[class_index])} ({result.class_probability:.0%})")

    # 1. one grid per model: correct and wrong predictions; for wrong ones also the true class
    for model in models:
        rows = []
        for group in ("correct", "wrong"):
            for row in used[(used["figure"] == f"grid_{model}") & (used["group"] == group)].itertuples():
                truth, predicted = int(row.true_label), int(getattr(row, f"pred_{model}"))
                ok = truth == predicted
                cells = [Panel(image=explainer.display(model, row.sample_id), title=f"True: {short(names[truth])}"),
                         panel(model, row.sample_id, predicted, "Pred", CORRECT_COLOR if ok else WRONG_COLOR)]
                cells.append(Panel(note="correct:\nsame class as predicted") if ok
                             else panel(model, row.sample_id, truth, "True", "black"))
                rows.append(cells)
        path = save_panel_grid(rows, ["Test image", "Grad-CAM: predicted class", "Grad-CAM: true class"],
                               f"{labels[model]}: Grad-CAM on correct and wrong test predictions{title_suffix}",
                               output_dir / f"gradcam_{model}.png")
        if path:
            written.append(path.name)

    # 2. side by side: same image, each model's explanation of its own prediction
    if len(side_models) >= 2:
        first, second = labels[side_models[0]], labels[side_models[1]]
        group_titles = {"both_correct": "Both correct", "only_second_correct": f"Only {second} correct",
                        "only_first_correct": f"Only {first} correct", "both_wrong": "Both wrong"}
        rows = []
        for group in SIDE_BY_SIDE_GROUPS:
            for row in used[(used["figure"] == "side_by_side") & (used["group"] == group)].itertuples():
                truth = int(row.true_label)
                cells = [Panel(image=explainer.display(side_models[1], row.sample_id),
                               title=f"{group_titles[group]}\nTrue: {short(names[truth])}")]
                for model in side_models:
                    predicted = int(getattr(row, f"pred_{model}"))
                    cells.append(panel(model, row.sample_id, predicted, "Pred",
                                       CORRECT_COLOR if predicted == truth else WRONG_COLOR))
                rows.append(cells)
        path = save_panel_grid(rows, ["Test image"] + [labels[m] for m in side_models],
                               f"Same test images, each model's Grad-CAM for its own prediction{title_suffix}",
                               output_dir / "gradcam_side_by_side.png")
        if path:
            written.append(path.name)

    # 3. most-confused pairs of the reference model
    if reference in models:
        rows = []
        pairs = used[used["figure"] == "confused_pairs"]
        for group, pair in pairs.groupby("group", sort=False):
            confused, example = pair[pair["role"] == "confused"], pair[pair["role"] == "reference"]
            if confused.empty or example.empty:
                continue
            a_id, b_id = int(confused.iloc[0]["sample_id"]), int(example.iloc[0]["sample_id"])
            true_class, predicted_class = int(pair.iloc[0]["pair_true"]), int(pair.iloc[0]["pair_pred"])
            count = int(pair.iloc[0]["pair_count"])
            first = panel(reference, a_id, predicted_class, "CAM for predicted", WRONG_COLOR)
            first.title = f"{short(names[true_class])} → {short(names[predicted_class])} ({count} errors)\n" + first.title
            rows.append([first,
                         panel(reference, a_id, true_class, "CAM for true", "black"),
                         panel(reference, b_id, predicted_class, "Real example", CORRECT_COLOR)])
        path = save_panel_grid(rows, ["Misclassified image:\nwhy the wrong class", "Same image:\nevidence for the true class",
                                      "Correct image of the\nclass it was confused with"],
                               f"{labels[reference]}: most-confused class pairs{title_suffix}",
                               output_dir / "gradcam_confused_pairs.png")
        if path:
            written.append(path.name)
    return written


# ----------------------------------------------------------------------------- main

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", type=Path, default=ROOT, help="Base for relative paths in the config (e.g. a Drive folder).")
    parser.add_argument("--models", nargs="+", choices=SUPPORTED_MODELS, help="Subset of the configured models.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true", help="Random weights and synthetic images: checks the pipeline only.")
    return parser.parse_args(argv)


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def smoke_inputs(models: list[str], targets: dict[str, GradCAMTarget], device: torch.device, seed: int):
    """Synthetic images whose 'saved' predictions are the random models' own predictions."""
    rng = np.random.default_rng(seed)
    sample_ids = list(range(12))
    images = {i: Image.fromarray(rng.integers(0, 256, (180, 240, 3), dtype=np.uint8)) for i in sample_ids}
    live = {m: predict_live(targets[m], [targets[m].preprocess(images[i]) for i in sample_ids], device) for m in models}
    truth = [live[models[0]][k] if k % 2 == 0 else (live[models[0]][k] + 1) % NUM_CLASSES for k in range(len(sample_ids))]
    predictions = {m: pd.DataFrame({"sample_id": sample_ids, "true_label": truth, "predicted_label": live[m]})
                   for m in models}
    return images, predictions, [f"Class {i}" for i in range(NUM_CLASSES)]


def main(argv=None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = args.root.resolve()
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    models = list(args.models or config["models"])
    side_models = [m for m in config.get("side_by_side_models", []) if m in models]
    reference = config.get("reference_model") if config.get("reference_model") in models else None
    labels = {m: config["models"][m].get("label", m) for m in models}
    examples = dict(config["examples"])
    output_dir = resolve(root, args.output_dir or config["output_dir"])
    if args.smoke:
        output_dir = output_dir / "smoke"
        examples.update(per_model=1, side_by_side=1, confused_pairs=1, oversample=2)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    print(f"Device: {device} | models: {', '.join(models)} | output: {output_dir}")

    targets = {m: load_target(m, None if args.smoke else resolve(root, config["models"][m]["checkpoint"]),
                              device, random_weights=args.smoke) for m in models}

    if args.smoke:
        images, predictions, names = smoke_inputs(models, targets, device, seed)
    else:
        predictions = {m: load_predictions(resolve(root, config["models"][m]["predictions"])) for m in models}
    merged = merge_predictions(predictions)
    selection = select_examples(merged, models, side_models, reference, int(examples["per_model"]),
                                int(examples["side_by_side"]), int(examples["confused_pairs"]),
                                int(examples["oversample"]), seed)
    candidates = sorted(set(selection["sample_id"]))
    if not args.smoke:
        expected = dict(zip(merged["sample_id"], merged["true_label"]))
        images, names = load_test_images(resolve(root, config["splits"]), set(candidates),
                                         config["test_dataset"]["id"], config["test_dataset"]["split"], expected)

    # Live check: every candidate is re-predicted with the loaded model and evaluation preprocessing.
    saved = merged.set_index("sample_id")
    live_ok: dict[tuple[str, int], bool] = {}
    live_check: dict[str, Any] = {}
    for m in models:
        live = predict_live(targets[m], [targets[m].preprocess(images[i]) for i in candidates], device)
        mismatched = [i for i, p in zip(candidates, live) if p != int(saved.loc[i, f"pred_{m}"])]
        live_ok.update({(m, i): i not in mismatched for i in candidates})
        rate = len(mismatched) / max(len(candidates), 1)
        live_check[m] = {"checked": len(candidates), "mismatched": len(mismatched), "mismatched_ids": mismatched}
        print(f"Live check {m}: {len(candidates) - len(mismatched)}/{len(candidates)} predictions match the saved CSV")
        if rate > float(examples["max_mismatch_rate"]):
            raise RuntimeError(
                f"{m}: {rate:.1%} of live predictions differ from {config['models'][m]['predictions']}. "
                "The checkpoint, architecture or preprocessing does not match the evaluation that produced the CSV; "
                "heatmaps would not explain the reported model.")
    selection = finalize_selection(selection, live_ok, side_models, reference)

    explainer = Explainer(targets, images)
    try:
        written = build_report(selection, merged, explainer, names, labels, models, side_models, reference,
                               output_dir, " (SMOKE: random weights)" if args.smoke else "")
        map_sizes = {m: list(explainer.explain(m, candidates[0], 0).raw_map_size) for m in models}
    finally:
        explainer.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    table = selection.merge(merged, on="sample_id", how="left")
    table.insert(table.columns.get_loc("true_label") + 1, "true_class", [names[c] for c in table["true_label"]])
    table.to_csv(output_dir / "selection.csv", index=False)
    summary = {
        "smoke": args.smoke,
        "seed": seed,
        "device": str(device),
        "models": {m: {"label": labels[m],
                       "checkpoint": None if args.smoke else config["models"][m]["checkpoint"],
                       "predictions": None if args.smoke else config["models"][m]["predictions"],
                       "target_layer": targets[m].layer_name,
                       "feature_map_size": map_sizes[m],
                       "live_check": live_check[m]} for m in models},
        "figures": written,
        "images_used": int(selection["used"].sum()),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {', '.join(written)}, selection.csv and summary.json to {output_dir}")


if __name__ == "__main__":
    main()
