"""Tokenizer and vocabulary for Task 2.2 (Member 3). No torch in this module.

    from src.data.caption_vocab import Vocabulary, tokenize
    vocab = Vocabulary.load("outputs/captioning/vocab.json")
    ids = vocab.encode("This bird has a red crown.")   # [1, 12, 7, ..., 2, 0, 0]  (len == vocab.max_len)
    vocab.decode(ids)                                  # "this bird has a red crown"

vocab.json (the agreed format, team plan section 3):
    {"itos": [...], "stoi": {...}, "pad": 0, "start": 1, "end": 2, "unk": 3, "max_len": ...,
     "min_freq": 5, "built_from": "train", ...}

Decisions (justified in docs/report/captioning_data.md):
  * tokenize = lowercase, keep words made of letters (with an inner apostrophe, e.g. "bird's"), drop
    punctuation and digits. The same regex Task 1.1's EDA used to count words, so the EDA numbers and
    the model see the same tokens. The SAME function is used by the metrics for our model and for BLIP.
  * built from the TRAIN captions only, so no validation/test word influences the model;
  * words seen fewer than `min_freq` (5) times map to <unk>;
  * `max_len` counts <start> and <end>: every encoded row has exactly max_len ids. Captions longer than
    max_len - 2 words are cut, and <end> is still the last real token.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

PAD, START, END, UNK = "<pad>", "<start>", "<end>", "<unk>"
SPECIALS = (PAD, START, END, UNK)                 # ids 0, 1, 2, 3, fixed by the contract
WORD_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")  # Task 1.1's word regex on lowercased text


def tokenize(text: str) -> list[str]:
    """'This bird's crown is RED, mostly.' -> ['this', "bird's", 'crown', 'is', 'red', 'mostly']"""
    return WORD_PATTERN.findall(str(text).lower())


class Vocabulary:
    def __init__(self, itos: Sequence[str], max_len: int, min_freq: int | None = None, meta: dict | None = None):
        if tuple(itos[:4]) != SPECIALS:
            raise ValueError(f"The first four tokens must be {SPECIALS}, got {tuple(itos[:4])}")
        if len(set(itos)) != len(itos):
            raise ValueError("Duplicate tokens in itos.")
        if max_len < 3:
            raise ValueError("max_len must leave room for <start>, one word and <end>.")
        self.itos = list(itos)
        self.stoi = {token: i for i, token in enumerate(self.itos)}
        self.max_len = int(max_len)
        self.min_freq = min_freq
        self.meta = dict(meta or {})
        self.pad, self.start, self.end, self.unk = (self.stoi[t] for t in SPECIALS)

    # ------------------------------------------------------------------ building
    @classmethod
    def build(cls, captions: Iterable[str], min_freq: int = 5, max_len_percentile: float = 95) -> "Vocabulary":
        """Vocabulary of the given (TRAIN) captions. Words are sorted by frequency, then alphabetically."""
        tokenized = [tokenize(c) for c in captions]
        if not tokenized:
            raise ValueError("No captions to build a vocabulary from.")
        counts = Counter(token for tokens in tokenized for token in tokens)
        kept = sorted((w for w, n in counts.items() if n >= min_freq), key=lambda w: (-counts[w], w))
        lengths = np.array([len(t) for t in tokenized])
        max_words = int(np.ceil(np.percentile(lengths, max_len_percentile)))
        total = int(sum(counts.values()))
        covered = int(sum(counts[w] for w in kept))
        meta = {"built_from": "train", "train_captions": len(tokenized), "train_word_types": len(counts),
                "train_tokens": total, "token_coverage": covered / total if total else 0.0,
                "max_len_percentile": max_len_percentile, "max_words": max_words,
                "captions_truncated": float(np.mean(lengths > max_words))}
        return cls(list(SPECIALS) + kept, max_len=max_words + 2, min_freq=min_freq, meta=meta)

    # ------------------------------------------------------------------ encoding
    def __len__(self) -> int:
        return len(self.itos)

    def ids(self, text: str) -> list[int]:
        """Word ids only: no <start>/<end>, no padding, no truncation."""
        return [self.stoi.get(token, self.unk) for token in tokenize(text)]

    def encode(self, text: str) -> list[int]:
        """<start> words <end> <pad>..., exactly max_len ids (words cut to max_len - 2)."""
        words = self.ids(text)[: self.max_len - 2]
        row = [self.start, *words, self.end]
        return row + [self.pad] * (self.max_len - len(row))

    def decode_tokens(self, ids: Iterable[int]) -> list[str]:
        """Ids -> words. Skips <start> and <pad>, stops at the first <end>. <unk> stays visible."""
        words = []
        for i in ids:
            i = int(i)
            if i == self.end:
                break
            if i in (self.start, self.pad):
                continue
            words.append(self.itos[i] if 0 <= i < len(self.itos) else UNK)
        return words

    def decode(self, ids: Iterable[int]) -> str:
        return " ".join(self.decode_tokens(ids))

    # ------------------------------------------------------------------ file
    def to_dict(self) -> dict:
        return {"itos": self.itos, "stoi": self.stoi, "pad": self.pad, "start": self.start, "end": self.end,
                "unk": self.unk, "max_len": self.max_len, "min_freq": self.min_freq, **self.meta}

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str) -> "Vocabulary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = cls(data["itos"], data["max_len"], data.get("min_freq"),
                    {k: v for k, v in data.items() if k not in {"itos", "stoi", "pad", "start", "end", "unk",
                                                                  "max_len", "min_freq"}})
        for name in ("pad", "start", "end", "unk"):
            if data[name] != getattr(vocab, name):
                raise ValueError(f"{path}: '{name}' is {data[name]}, expected {getattr(vocab, name)}")
        return vocab

    def fingerprint(self) -> str:
        """12-character hash of the tokens and max_len: names the token cache, so it never mixes vocabularies."""
        payload = json.dumps({"itos": self.itos, "max_len": self.max_len}, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


# ----------------------------------------------------------------------------- EDA helpers
def cutoff_table(captions: Iterable[str], cutoffs: Sequence[int] = tuple(range(1, 21))) -> list[dict]:
    """For each min_freq: vocabulary size, share of train tokens covered, share of captions with an <unk>."""
    tokenized = [tokenize(c) for c in captions]
    counts = Counter(t for tokens in tokenized for t in tokens)
    total = sum(counts.values())
    rows = []
    for cutoff in cutoffs:
        kept = {w for w, n in counts.items() if n >= cutoff}
        covered = sum(counts[w] for w in kept)
        with_unk = sum(any(t not in kept for t in tokens) for tokens in tokenized)
        rows.append({"min_freq": cutoff, "vocab_size": len(kept) + len(SPECIALS),
                     "token_coverage": covered / total, "captions_with_unk": with_unk / len(tokenized)})
    return rows
