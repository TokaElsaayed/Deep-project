"""Caption dataset for Task 2.2 (Member 3 -> Member 4): cached encoder features + token-ID captions.

    from src.data.caption_source import load_config
    from src.data.caption_dataset import CaptionDataset, make_caption_loader, references

    cfg = load_config()                                         # configs/caption_data.yaml
    features = "<root>/features/<encoder_hash>_128/train.pt"    # from src.data.caption_features
    train = make_caption_loader("train", cfg, features, batch_size=64, mode="all_pairs", shuffle=True)
    for batch in train:
        batch["features"]   # [B, C, h, w] float32  (512 x 8 x 8 for the scratch ResNet at 128)
        batch["caption"]    # [B, max_len] long: <start> w1 ... wn <end> <pad> ...
        batch["image_id"]   # list of B str
    val = make_caption_loader("validation", cfg, features_val, mode="images")   # one item per image, no caption
    refs = references(cfg, "validation")                        # {image_id: [10 reference strings]}

Token cache (team contract): <root>/tokens/<vocab_hash>/{split}.pt with
    captions      [N, 10, max_len] int32, padded with <pad> (0); rows past num_captions are all <pad>
    num_captions  [N] how many real captions each image has (10 for every CUB image)
    image_ids     the same order as splits.csv and the feature files
Modes:
    all_pairs   every (image, caption) pair is one item: 10 x N items per epoch (default for training)
    sample_one  one item per image, a random one of its captions each time (10x shorter epochs)
    images      one item per image, features only (for generation and evaluation)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.caption_features import load_features
from src.data.caption_source import CAPTIONS_PER_IMAGE, captions_by_image, ensure_caption_table, partition_name, read_splits
from src.data.caption_vocab import Vocabulary

MODES = ("all_pairs", "sample_one", "images")


# ----------------------------------------------------------------------------- token cache
def encode_split(table: pd.DataFrame, vocab: Vocabulary, image_ids: list[str], split: str) -> dict:
    """Token IDs of every caption of `image_ids` (in that order) -> the token-cache payload."""
    by_image = captions_by_image(table, split)
    missing = [i for i in image_ids if i not in by_image]
    if missing:
        raise ValueError(f"{len(missing)} {split} images have no captions, e.g. {missing[:3]}")
    captions = torch.full((len(image_ids), CAPTIONS_PER_IMAGE, vocab.max_len), vocab.pad, dtype=torch.int32)
    counts = torch.zeros(len(image_ids), dtype=torch.int16)
    for row, image in enumerate(image_ids):
        texts = by_image[image][:CAPTIONS_PER_IMAGE]
        counts[row] = len(texts)
        for column, text in enumerate(texts):
            captions[row, column] = torch.tensor(vocab.encode(text), dtype=torch.int32)
    return {"captions": captions, "num_captions": counts, "image_ids": list(image_ids), "split": split,
            "vocab_fingerprint": vocab.fingerprint(), "max_len": vocab.max_len}


def token_dir(cfg: dict, vocab: Vocabulary) -> Path:
    return Path(cfg["tokens_dir"]) / vocab.fingerprint()


def ensure_tokens(cfg: dict, vocab: Vocabulary, table: pd.DataFrame | None = None, splits=("train", "validation", "test"),
                  force: bool = False) -> dict[str, Path]:
    table = table if table is not None else ensure_caption_table(cfg)
    order = read_splits(cfg)
    out_dir = token_dir(cfg, vocab)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split in splits:
        split = partition_name(split)
        path = out_dir / f"{split}.pt"
        if force or not path.is_file():
            ids = order[order["partition"] == split]["image_id"].tolist()
            torch.save(encode_split(table, vocab, ids, split), path)
        paths[split] = path
    return paths


def load_tokens(path: Path, vocab: Vocabulary | None = None) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if vocab is not None and payload["vocab_fingerprint"] != vocab.fingerprint():
        raise ValueError(f"{path} was encoded with another vocabulary ({payload['vocab_fingerprint']} != "
                         f"{vocab.fingerprint()}); rebuild the token cache.")
    return payload


def references(cfg: dict, split: str, table: pd.DataFrame | None = None) -> dict[str, list[str]]:
    """{image_id: reference captions} for scoring. Test references are the raw captions (never edited)."""
    table = table if table is not None else ensure_caption_table(cfg)
    return captions_by_image(table, split)


# ----------------------------------------------------------------------------- dataset
class CaptionDataset(Dataset):
    def __init__(self, features: dict | Path, tokens: dict | Path, mode: str = "all_pairs", seed: int = 42):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.features_payload = features if isinstance(features, dict) else load_features(Path(features))
        self.tokens_payload = tokens if isinstance(tokens, dict) else load_tokens(Path(tokens))
        if self.features_payload["image_ids"] != self.tokens_payload["image_ids"]:
            raise ValueError("Features and captions are not in the same image order "
                             f"(split {self.features_payload.get('split')} vs {self.tokens_payload.get('split')}).")
        self.features = self.features_payload["features"]
        self.captions = self.tokens_payload["captions"]
        self.num_captions = self.tokens_payload["num_captions"].long()
        self.image_ids = list(self.features_payload["image_ids"])
        self.mode = mode
        self.generator = torch.Generator().manual_seed(seed)
        if mode == "all_pairs":
            self.pairs = [(i, c) for i in range(len(self.image_ids)) for c in range(int(self.num_captions[i]))]

    def __len__(self) -> int:
        return len(self.pairs) if self.mode == "all_pairs" else len(self.image_ids)

    def __getitem__(self, index: int) -> dict:
        if self.mode == "all_pairs":
            image, caption = self.pairs[index]
        else:
            image = index
            caption = int(torch.randint(int(self.num_captions[image]), (1,), generator=self.generator))
        item = {"features": self.features[image].float(), "image_id": self.image_ids[image], "image_index": image}
        if self.mode != "images":
            item["caption"] = self.captions[image, caption].long()
        return item


def make_caption_loader(split: str, cfg: dict, features: dict | Path, tokens: dict | Path | None = None,
                        vocab: Vocabulary | None = None, batch_size: int = 64, mode: str = "all_pairs",
                        shuffle: bool | None = None, num_workers: int = 0) -> DataLoader:
    """DataLoader over one split. `tokens` defaults to the token cache of `vocab` (default: cfg's vocab.json)."""
    split = partition_name(split)
    if tokens is None:
        vocab = vocab or Vocabulary.load(cfg["vocab_file"])
        tokens = load_tokens(ensure_tokens(cfg, vocab, splits=(split,))[split], vocab)
    dataset = CaptionDataset(features, tokens, mode=mode, seed=cfg.get("seed", 42))
    shuffle = (split == "train" and mode != "images") if shuffle is None else shuffle
    generator = torch.Generator().manual_seed(cfg.get("seed", 42))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, generator=generator)
