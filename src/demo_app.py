"""Demo web page: one bird photo -> species (Task 1), colors (Task 2.1), caption (Task 2.2).

    python -m src.demo_app                          # http://127.0.0.1:7860
    python -m src.demo_app --share                  # also a public link (Colab: open it in any browser)
    python -m src.demo_app --share --examples DIR   # photos in DIR are shown as one-click examples

The page uses the final models committed in the repo (run `git lfs pull` first) and the same predictor
classes as `python -m src.cli predict`, so it gives the same answers as the CLI. Needs `pip install gradio`.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from src.evaluation.predict import Predictor
from src.models.registry import class_names, is_lfs_pointer, load_classifier
from src.tasks.caption import FINAL_DECODE, CaptionPredictor
from src.tasks.colorization import ColorizationPredictor

ROOT = Path(__file__).resolve().parents[1]
ENCODER = ROOT / "outputs/baseline/best.pth"
CLASSIFIERS = {   # label shown on the page -> (model name, checkpoint)
    "EfficientNet-B3, frozen backbone (final model, 70.31% test)":
        ("efficientnet_b3", ROOT / "outputs/transfer_learning/efficientnet_b3/feature_extraction/best_checkpoint.pth"),
    "Scratch ResNet (our encoder for Tasks 2.1 and 2.2, 56.04% test)": ("scratch_resnet", ENCODER),
}
COLORIZATION = ROOT / "outputs/colorization/final/unet-l1-finetuned/best.pt"
CAPTION = ROOT / "outputs/captioning/final/best.pt"
SHOW_SIZE = 384   # the colorization model works at 128 x 128; shown 3x larger


def check_files() -> None:
    files = [path for _, path in CLASSIFIERS.values()] + [COLORIZATION, CAPTION]
    missing = [str(p.relative_to(ROOT)) for p in files if not p.is_file() or is_lfs_pointer(p)]
    if missing:
        raise SystemExit("Missing or Git LFS pointer only (run `git lfs pull`):\n  " + "\n  ".join(missing))


class Models:
    """Every model loaded once, when the page starts."""

    def __init__(self, device: torch.device):
        names = class_names()
        self.classifiers = {label: Predictor(load_classifier(name, path, device), names)
                            for label, (name, path) in CLASSIFIERS.items()}
        self.colorizer = ColorizationPredictor.from_checkpoint(COLORIZATION, device)
        self.captioner = CaptionPredictor.from_checkpoint(CAPTION, ENCODER, device)


def run_all(models: Models, image: Image.Image, classifier: str, decode: str, k: int):
    """-> (species {name: probability}, gray input, colorized, caption, timings)."""
    image = image.convert("RGB")
    times = {}

    start = time.perf_counter()
    predictions = models.classifiers[classifier].predict(image, top_k=5)
    species = {p.class_name: p.probability for p in predictions}
    times["classification"] = time.perf_counter() - start

    start = time.perf_counter()
    gray, colorized = models.colorizer.colorize(image)
    show = lambda t: to_pil_image(t).resize((SHOW_SIZE, SHOW_SIZE), Image.Resampling.LANCZOS)
    times["colorization"] = time.perf_counter() - start

    start = time.perf_counter()
    result = models.captioner.caption(image, method=decode, k=int(k))
    times["captioning"] = time.perf_counter() - start

    timing = " | ".join(f"{task}: {seconds * 1000:.0f} ms" for task, seconds in times.items())
    return species, show(gray), show(colorized), result["caption"], timing


def build_page(models: Models, device: torch.device, examples: list[str]):
    import gradio as gr

    def on_run(image, classifier, decode, k):
        if image is None:
            raise gr.Error("Upload a bird photo first.")
        species, gray, colorized, caption, timing = run_all(models, image, classifier, decode, k)
        return species, gray, colorized, caption, f"*{timing} (device: {device})*"

    with gr.Blocks(title="From Pixels to Language: demo") as page:
        gr.Markdown("# From Pixels to Language: CUB-200 birds\n"
                    "Upload one bird photo. It goes through all three tasks with the final models: "
                    "**species** (Task 1), **colorization** (Task 2.1, the model sees only the lightness) "
                    "and a **caption** (Task 2.2).")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="pil", label="Bird photo")
                classifier = gr.Radio(list(CLASSIFIERS), value=next(iter(CLASSIFIERS)), label="Task 1 classifier")
                decode = gr.Radio(["beam", "greedy"], value=FINAL_DECODE["method"],
                                  label="Task 2.2 decoding (final model: beam search, k = 3)")
                k = gr.Slider(1, 5, value=FINAL_DECODE["k"], step=1, label="Beam width k (beam only)")
                button = gr.Button("Run all three tasks", variant="primary")
            with gr.Column(scale=2):
                species = gr.Label(num_top_classes=5, label="Task 1: species, top 5")
                with gr.Row():
                    gray = gr.Image(label="Task 2.1: model input (lightness only, 128 x 128)")
                    colorized = gr.Image(label="Task 2.1: colorized by our U-Net")
                caption = gr.Textbox(label="Task 2.2: caption (LSTM decoder on our scratch ResNet)")
                timing = gr.Markdown()
        if examples:
            gr.Examples(examples, inputs=image)
        button.click(on_run, [image, classifier, decode, k], [species, gray, colorized, caption, timing])
    return page


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--share", action="store_true", help="also create a public gradio.live link")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", default=None, help="cuda | cpu (default: cuda when available)")
    parser.add_argument("--examples", type=Path, default=None, help="folder of photos shown as examples")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    check_files()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Loading the models on {device} ...")
    models = Models(device)
    examples = sorted(str(p) for p in args.examples.iterdir()
                      if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if args.examples and args.examples.is_dir() else []
    build_page(models, device, examples).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
