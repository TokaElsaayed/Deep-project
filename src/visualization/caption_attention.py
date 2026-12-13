"""Attention heatmaps of the attention decoder (Member 4): where the model looks for each generated word.

    python -m src.visualization.caption_attention --checkpoint <run folder>/best.pt --split validation \\
        --root /content/drive/MyDrive/dl_project --run caption/m4/attention

Writes outputs/captioning/figures/<run>/attention_<split>.png: for each image (picked at random with the
config's seed, so not cherry-picked), the photo as the encoder saw it, then one panel per generated word with
that word's attention weights over the h x w grid (8 x 8 at 128), upsampled onto the photo.
Also prints and returns the attention entropy over the whole split: the entropy of each word's weights divided
by log(h*w), averaged. 1.0 means uniform attention (the risk "attention maps uniform", team plan section 10);
lower means more focused.
"""
from __future__ import annotations

import argparse
import json
import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms as T  # noqa: E402

from src.data.caption_features import load_features  # noqa: E402
from src.data.caption_source import DEFAULT_CONFIG, load_config, partition_name  # noqa: E402
from src.data.caption_vocab import Vocabulary  # noqa: E402
from src.training.train_scratch_resnet import CACHE_SIZE, IMAGE_SIZE  # noqa: E402
from src.visualization.caption_eda import INK, INK_2  # noqa: E402


def encoder_view(image: Image.Image, input_size: int) -> Image.Image:
    """The crop the encoder saw (get_encoder_transform without the normalization): 144 -> 128 at 128."""
    resize = round(input_size * CACHE_SIZE / IMAGE_SIZE)
    return T.Compose([T.Resize(resize), T.CenterCrop(resize), T.CenterCrop(input_size)])(image.convert("RGB"))


@torch.no_grad()
def attend(model, features: torch.Tensor, vocab: Vocabulary) -> list[tuple[list[str], np.ndarray]]:
    """Greedy captions with their attention: per image (words incl. <end>, weights [n_words, h, w])."""
    if not getattr(model, "uses_attention", False):
        raise ValueError("This decoder has no attention (the LSTM baseline); heatmaps need the attention decoder.")
    h, w = features.shape[2:]
    rows, weights = model.greedy(features)
    out = []
    for row, alpha in zip(rows, weights.float().cpu()):
        words = [vocab.itos[t] for t in row]
        out.append((words, alpha[:len(row)].reshape(len(row), h, w).numpy()))
    return out


@torch.no_grad()
def attention_entropy(model, payload: dict, vocab: Vocabulary, batch_size: int = 128, device="cpu") -> float:
    """Mean normalized entropy of the attention weights over every generated word of every image (1 = uniform)."""
    total, count = 0.0, 0
    features = payload["features"]
    regions = features.shape[2] * features.shape[3]
    for start in range(0, features.shape[0], batch_size):
        batch = features[start:start + batch_size].to(device=device, dtype=torch.float32)
        rows, weights = model.greedy(batch)
        for row, alpha in zip(rows, weights.float()):
            alpha = alpha[:len(row)].clamp_min(1e-12)
            total += float(-(alpha * alpha.log()).sum(dim=1).sum()) / math.log(regions)
            count += len(row)
    return total / max(count, 1)


def plot_attention(images: list[Image.Image], captions: list[tuple[list[str], np.ndarray]], path: Path,
                   title: str, max_words: int = 12, labels: list[str] | None = None) -> Path:
    """One row per image: the photo, then one heatmap per word (at most max_words, <end> included)."""
    columns = 1 + min(max_words, max(len(words) for words, _ in captions))
    fig, axes = plt.subplots(len(images), columns, figsize=(1.9 * columns, 2.3 * len(images)), squeeze=False)
    for r, (image, (words, weights)) in enumerate(zip(images, captions)):
        array = np.asarray(image)
        size = array.shape[:2]
        axes[r, 0].imshow(array)
        caption = textwrap.fill(" ".join(w for w in words if w != "<end>"), 30)
        axes[r, 0].set_title((labels[r] + "\n" if labels else "") + caption, fontsize=7, color=INK, loc="left")
        top = float(weights[:len(words)].max())          # one color scale per image: uniform attention looks flat
        for c in range(1, columns):
            ax = axes[r, c]
            if c - 1 < len(words):
                heat = F.interpolate(torch.from_numpy(weights[c - 1])[None, None], size=size, mode="bilinear",
                                     align_corners=False)[0, 0].numpy()
                ax.imshow(array)
                ax.imshow(heat, cmap="viridis", alpha=0.55, vmin=0.0, vmax=top)
                ax.set_title(words[c - 1], fontsize=9, color=INK)
            ax.axis("off")
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.text(0.01, 0.005, "Heatmap = the word's attention weights over the encoder grid, upsampled onto the image. "
             "Color scale: 0 to the largest weight of that image's caption (shared along each row).",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def run_attention_figure(cfg: dict, checkpoint: Path, split: str, run: str, n: int = 6, ids: list[str] | None = None,
                         device: str | None = None, sources: dict | None = None) -> dict:
    """best.pt -> attention figure for n random images of the split (fixed seed) + the split's attention entropy."""
    from src.data.caption_source import load_sources
    from src.evaluation.caption_evaluate import features_folder, load_decoder
    from src.visualization.caption_figures import _images

    split = partition_name(split)
    if split == "test":
        print("Note: attention figures on test are for the final model's report figure only.")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocabulary.load(cfg["vocab_file"])
    model, info = load_decoder(checkpoint, vocab, device)
    model.eval()
    payload = load_features(features_folder(cfg, info["encoder_sha256"], info["input_size"]) / f"{split}.pt")
    all_ids = list(payload["image_ids"])
    if ids is None:
        rng = np.random.default_rng(cfg["seed"])
        ids = [str(i) for i in rng.choice(all_ids, size=min(n, len(all_ids)), replace=False)]
    index = [all_ids.index(i) for i in ids]
    captions = attend(model, payload["features"][index].to(device=device, dtype=torch.float32), vocab)
    sources = sources or load_sources(cfg)
    photos = _images(cfg, ids, sources)
    images = [encoder_view(photos[i], int(info["input_size"])) for i in ids]
    labels = [i.rsplit("_", 2)[0].replace("_", " ") for i in ids]
    out_dir = Path(cfg["output_dir"]) / "figures" / run.replace("/", "__")
    path = plot_attention(images, captions, out_dir / f"attention_{split}.png",
                          f"{run} on {split}: attention per word (greedy; images picked with seed {cfg['seed']})",
                          labels=labels)
    entropy = attention_entropy(model, payload, vocab, device=device)
    summary = {"run": run, "split": split, "images": ids, "attention_entropy": entropy,
               "grid": list(payload["features"].shape[2:])}
    (out_dir / f"attention_{split}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"Saved {path}\nAttention entropy on {split}: {entropy:.3f} (1.0 = uniform over "
          f"{payload['features'].shape[2]}x{payload['features'].shape[3]})")
    return {"figure": path, **summary}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="best.pt of an attention run")
    parser.add_argument("--run", required=True, help="run name, e.g. caption/m4/attention")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--n", type=int, default=6, help="number of random images (seed from the config)")
    parser.add_argument("--ids", nargs="*", default=None, help="explicit image ids instead of random ones")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config, root=args.root)
    run_attention_figure(cfg, args.checkpoint, args.split, args.run, args.n, args.ids, args.device)


if __name__ == "__main__":
    main()
