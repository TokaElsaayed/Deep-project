"""Caption decoders for Task 2.2 (Member 4): projection layer, LSTM baseline, attention LSTM, greedy and beam search.

    from src.models.caption_decoder import build_decoder
    model = build_decoder({"type": "attention", "in_channels": 512}, vocab)
    logits = model(features, captions[:, :-1])                       # training (teacher forcing): [B, T, V]
    tokens = model.generate(features, method="beam", k=3)            # inference: list of token-id lists

Input: the frozen encoder's cached feature map [B, C, h, w] (Member 3: 512 x 8 x 8 for the scratch ResNet at 128).
Output of generate(): one list per image, the words followed by <end> (no <start>, no padding), which is the
team plan's interface and what src.evaluation.caption_evaluate expects.

The two decoders differ in the image context fed to the LSTM at every step:
    lstm       the mean of the projected regions (one fixed vector per image: "Show and Tell" style)
    attention  a weighted mean whose weights are recomputed at every word from the LSTM state
               (soft attention, "Show, Attend and Tell", Xu et al. 2015), with a gate on the context
Projection, embedding, LSTM size, output layer and decoding are shared. Two more things differ: the attention
decoder has 12% more parameters, and its training adds the attention regularizer (train.attention_reg = 1 against
0). A difference in their scores therefore measures attention WITH its regularizer, not attention alone.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

DECODER_TYPES = ("lstm", "attention")
DEFAULTS = {"type": "attention", "in_channels": 512, "proj_dim": 512, "embed_dim": 256, "hidden_dim": 512,
            "attention_dim": 256, "dropout": 0.5, "length_penalty": 0.0}


# ----------------------------------------------------------------------------- projection layer
class FeatureProjection(nn.Module):
    """[B, C, h, w] encoder map -> regions [B, h*w, d] and their mean [B, d].

    Each of the h*w positions is one "region" of the image. A linear layer maps the encoder's C channels
    (512 scratch ResNet, 2048 ResNet-50) to the decoder's width d, so the same decoder fits every encoder.
    LayerNorm puts the frozen features, whose scale the decoder cannot change, on a stable scale.
    """

    def __init__(self, in_channels: int, dim: int, dropout: float = 0.0):
        super().__init__()
        self.linear = nn.Linear(in_channels, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        regions = features.flatten(2).transpose(1, 2)                  # [B, h*w, C]
        regions = self.dropout(F.relu(self.norm(self.linear(regions))))
        return regions, regions.mean(dim=1)


class AdditiveAttention(nn.Module):
    """Bahdanau attention: score_i = w . tanh(W_r r_i + W_h h). Returns (context [B, d], weights [B, N])."""

    def __init__(self, region_dim: int, hidden_dim: int, attention_dim: int):
        super().__init__()
        self.region = nn.Linear(region_dim, attention_dim)
        self.hidden = nn.Linear(hidden_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1)

    def forward(self, regions: torch.Tensor, region_keys: torch.Tensor, h: torch.Tensor):
        scores = self.score(torch.tanh(region_keys + self.hidden(h).unsqueeze(1))).squeeze(2)   # [B, N]
        weights = scores.softmax(dim=1)
        return (weights.unsqueeze(2) * regions).sum(dim=1), weights


# ----------------------------------------------------------------------------- shared decoder
class CaptionDecoder(nn.Module):
    """Shared parts and decoding. A subclass defines how one step gets its image context (`_context`)."""

    uses_attention = False

    def __init__(self, vocab_size: int, pad: int, start: int, end: int, max_len: int, in_channels: int = 512,
                 proj_dim: int = 512, embed_dim: int = 256, hidden_dim: int = 512, dropout: float = 0.5,
                 length_penalty: float = 0.0, **_: Any):
        super().__init__()
        self.vocab_size, self.pad, self.start, self.end, self.max_len = vocab_size, pad, start, end, max_len
        self.length_penalty = float(length_penalty)
        self.project = FeatureProjection(in_channels, proj_dim, dropout=0.0)
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad)
        self.init_h = nn.Linear(proj_dim, hidden_dim)
        self.init_c = nn.Linear(proj_dim, hidden_dim)
        self.lstm = nn.LSTMCell(embed_dim + proj_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)

    # ------------------------------------------------------------------ one step
    def init_state(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """Everything a step needs, each with the batch as dimension 0 (so beam search can reorder it)."""
        regions, mean = self.project(features)
        return {"regions": regions, "mean": mean, "h": torch.tanh(self.init_h(mean)), "c": torch.tanh(self.init_c(mean))}

    def _context(self, state: dict) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError

    def step(self, tokens: torch.Tensor, state: dict) -> tuple[torch.Tensor, dict, torch.Tensor | None]:
        """One word: previous token ids [B] -> (logits [B, V], new state, attention weights [B, N] or None)."""
        context, weights = self._context(state)
        h, c = self.lstm(torch.cat([self.embed(tokens), context], dim=1), (state["h"], state["c"]))
        return self.out(self.dropout(h)), {**state, "h": h, "c": c}, weights

    # ------------------------------------------------------------------ training
    def forward(self, features: torch.Tensor, captions_in: torch.Tensor, return_attention: bool = False):
        """Teacher forcing: captions_in = caption[:, :-1] ([B, T], starts with <start>) -> logits [B, T, V].

        With return_attention=True also returns the weights [B, T, N] (None for the LSTM baseline).
        """
        state = self.init_state(features)
        logits, weights = [], []
        for t in range(captions_in.shape[1]):
            step_logits, state, alpha = self.step(captions_in[:, t], state)
            logits.append(step_logits)
            weights.append(alpha)
        logits = torch.stack(logits, dim=1)
        if not return_attention:
            return logits
        return logits, (torch.stack(weights, dim=1) if self.uses_attention else None)

    # ------------------------------------------------------------------ inference
    def _log_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """log-softmax with <pad> and <start> banned: they are never a valid next word."""
        logits = logits.float().clone()
        logits[:, self.pad] = -math.inf
        logits[:, self.start] = -math.inf
        return logits.log_softmax(dim=1)

    @torch.no_grad()
    def generate(self, features: torch.Tensor, method: str = "greedy", k: int = 3, max_len: int | None = None,
                 length_penalty: float | None = None) -> list[list[int]]:
        """The team plan's inference interface: one list of token ids per image (words, then <end>).

        max_len counts <start> and <end> like vocab.json's max_len (26), so at most max_len - 1 ids come out.
        length_penalty (beam only): the final beams are ranked by log-prob / length**length_penalty;
        0 = plain log-probability (the default, from the model config).
        """
        if method == "greedy":
            return self.greedy(features, max_len)[0]
        if method == "beam":
            return self.beam_search(features, k, max_len, length_penalty)
        raise ValueError(f"method must be 'greedy' or 'beam', got {method!r}")

    @torch.no_grad()
    def greedy(self, features: torch.Tensor, max_len: int | None = None):
        """The most likely word at every step. Returns (token lists, attention [B, T, N] or None)."""
        was_training = self.training
        self.eval()
        steps = (max_len or self.max_len) - 1
        batch = features.shape[0]
        state = self.init_state(features)
        tokens = torch.full((batch,), self.start, dtype=torch.long, device=features.device)
        done = torch.zeros(batch, dtype=torch.bool, device=features.device)
        out, weights = [], []
        for _ in range(steps):
            logits, state, alpha = self.step(tokens, state)
            tokens = self._log_probs(logits).argmax(dim=1)
            tokens = torch.where(done, torch.full_like(tokens, self.pad), tokens)
            out.append(tokens)
            weights.append(alpha)
            done |= tokens == self.end
            if bool(done.all()):
                break
        self.train(was_training)
        rows = torch.stack(out, dim=1).tolist()
        attention = torch.stack(weights, dim=1) if self.uses_attention else None
        return [self._trim(row) for row in rows], attention

    @torch.no_grad()
    def beam_search(self, features: torch.Tensor, k: int = 3, max_len: int | None = None,
                    length_penalty: float | None = None) -> list[list[int]]:
        """Keep the k most likely partial captions of every image; return the best finished one.

        Batched: B images x k beams are decoded together ([B*k] rows). A beam that has emitted <end> is
        finished: it can only be extended with <pad> at no cost, so it keeps its score and competes with the
        beams that are still running. Ranking: sum of log-probs / length**length_penalty.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        was_training = self.training
        self.eval()
        alpha = self.length_penalty if length_penalty is None else float(length_penalty)
        steps = (max_len or self.max_len) - 1
        batch, device = features.shape[0], features.device
        state = self.init_state(features)
        state = {key: value.repeat_interleave(k, dim=0) for key, value in state.items()}   # [B*k, ...]
        scores = torch.full((batch, k), -math.inf, device=device)
        scores[:, 0] = 0.0                       # all beams start identical: keep only one of them at first
        tokens = torch.full((batch * k, 1), self.start, dtype=torch.long, device=device)
        done = torch.zeros(batch * k, dtype=torch.bool, device=device)
        lengths = torch.zeros(batch * k, device=device)
        offsets = (torch.arange(batch, device=device) * k).unsqueeze(1)                     # [B, 1]
        for _ in range(steps):
            logits, state, _ = self.step(tokens[:, -1], state)
            log_probs = self._log_probs(logits)                                            # [B*k, V]
            finished = torch.full_like(log_probs[0], -math.inf)
            finished[self.pad] = 0.0
            log_probs = torch.where(done.unsqueeze(1), finished, log_probs)
            candidates = (scores.view(-1, 1) + log_probs).view(batch, -1)                    # [B, k*V]
            scores, index = candidates.topk(k, dim=1)
            beam, word = index // self.vocab_size, index % self.vocab_size
            rows = (offsets + beam).view(-1)                                                # parent of each new beam
            word = word.view(-1)
            state = {key: value[rows] for key, value in state.items()}
            tokens = torch.cat([tokens[rows], word.unsqueeze(1)], dim=1)
            lengths = lengths[rows] + (~done[rows]).float()
            done = done[rows] | (word == self.end)
            if bool(done.all()):
                break
        self.train(was_training)
        ranked = scores.view(-1) / lengths.clamp(min=1).pow(alpha)
        best = ranked.view(batch, k).argmax(dim=1) + offsets.view(-1)
        return [self._trim(row[1:]) for row in tokens[best].tolist()]

    def _trim(self, row: list[int]) -> list[int]:
        """Words up to and including the first <end>; <pad> dropped."""
        out = []
        for token in row:
            if token == self.pad:
                continue
            out.append(token)
            if token == self.end:
                break
        return out


class LSTMDecoder(CaptionDecoder):
    """Baseline: the same image vector (mean of the projected regions) is fed at every step."""

    def _context(self, state):
        return state["mean"], None


class AttentionLSTMDecoder(CaptionDecoder):
    """Soft attention over the h*w regions, recomputed at every word (Show, Attend and Tell).

    The gate beta = sigmoid(f(h)) lets the LSTM turn the image context down for words such as "this" or "has"
    that do not depend on the image (Xu et al. 2015, section 4.2.1).
    """

    uses_attention = True

    def __init__(self, *args, attention_dim: int = 256, **kwargs):
        super().__init__(*args, **kwargs)
        proj_dim, hidden_dim = self.init_h.in_features, self.init_h.out_features
        self.attention = AdditiveAttention(proj_dim, hidden_dim, attention_dim)
        self.gate = nn.Linear(hidden_dim, proj_dim)

    def init_state(self, features):
        state = super().init_state(features)
        state["keys"] = self.attention.region(state["regions"])        # computed once per image, not per word
        return state

    def _context(self, state):
        context, weights = self.attention(state["regions"], state["keys"], state["h"])
        return torch.sigmoid(self.gate(state["h"])) * context, weights


# ----------------------------------------------------------------------------- builder
def model_config(config: Mapping | None = None) -> dict:
    """The decoder settings with the defaults filled in (what is saved in the checkpoint)."""
    merged = {**DEFAULTS, **dict(config or {})}
    if merged["type"] not in DECODER_TYPES:
        raise ValueError(f"model.type must be one of {DECODER_TYPES}, got {merged['type']!r}")
    return merged


def build_decoder(config: Mapping, vocab) -> CaptionDecoder:
    """(model_config, vocab) -> decoder. Also the `builder` named in the checkpoint (save_decoder_checkpoint)."""
    config = model_config(config)
    cls = AttentionLSTMDecoder if config["type"] == "attention" else LSTMDecoder
    kwargs = {key: value for key, value in config.items() if key != "type"}
    if config["type"] != "attention":
        kwargs.pop("attention_dim", None)
    return cls(vocab_size=len(vocab), pad=vocab.pad, start=vocab.start, end=vocab.end, max_len=vocab.max_len, **kwargs)


BUILDER = "src.models.caption_decoder:build_decoder"
