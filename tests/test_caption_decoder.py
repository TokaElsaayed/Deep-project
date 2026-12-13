"""Tests for src/models/caption_decoder.py (Member 4): shapes, teacher forcing, greedy and beam search.

CPU only, no dataset: random features and a toy vocabulary.
    python -m unittest tests.test_caption_decoder -v
"""
import itertools
import math
import unittest

import torch

from src.data.caption_vocab import Vocabulary
from src.models.caption_decoder import AttentionLSTMDecoder, LSTMDecoder, build_decoder, model_config

WORDS = ["a", "bird", "red", "blue", "small", "wings"]


def toy_vocab(max_len: int = 8) -> Vocabulary:
    return Vocabulary(["<pad>", "<start>", "<end>", "<unk>", *WORDS], max_len=max_len)


def small_config(kind: str, channels: int = 16) -> dict:
    return {"type": kind, "in_channels": channels, "proj_dim": 24, "embed_dim": 12, "hidden_dim": 32,
            "attention_dim": 20, "dropout": 0.0}


class DecoderShapeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.vocab = toy_vocab()
        self.features = torch.randn(5, 16, 4, 4)
        self.captions = torch.tensor([self.vocab.encode("a red bird") for _ in range(5)])

    def test_builder_picks_the_class(self):
        self.assertIsInstance(build_decoder(small_config("lstm"), self.vocab), LSTMDecoder)
        self.assertIsInstance(build_decoder(small_config("attention"), self.vocab), AttentionLSTMDecoder)
        with self.assertRaises(ValueError):
            model_config({"type": "transformer"})

    def test_forward_gives_logits_for_every_input_token(self):
        for kind in ("lstm", "attention"):
            model = build_decoder(small_config(kind), self.vocab)
            logits = model(self.features, self.captions[:, :-1])
            self.assertEqual(tuple(logits.shape), (5, self.vocab.max_len - 1, len(self.vocab)))

    def test_attention_weights_are_a_distribution_over_the_grid(self):
        model = build_decoder(small_config("attention"), self.vocab)
        _, weights = model(self.features, self.captions[:, :-1], return_attention=True)
        self.assertEqual(tuple(weights.shape), (5, self.vocab.max_len - 1, 16))     # 4 x 4 = 16 regions
        torch.testing.assert_close(weights.sum(dim=2), torch.ones(5, self.vocab.max_len - 1))
        _, none = build_decoder(small_config("lstm"), self.vocab)(self.features, self.captions[:, :-1], True)
        self.assertIsNone(none)

    def test_any_encoder_width_and_grid(self):
        """The projection makes the decoder fit 512 x 8 x 8, 512 x 14 x 14 and ResNet-50's 2048 x 7 x 7."""
        for channels, side in ((512, 8), (512, 14), (2048, 7)):
            model = build_decoder({**small_config("attention", channels)}, self.vocab)
            out = model.generate(torch.randn(2, channels, side, side), method="beam", k=2)
            self.assertEqual(len(out), 2)

    def test_image_changes_the_attention_model_output(self):
        """The output must depend on the features (no hidden reliance on the caption only)."""
        model = build_decoder(small_config("attention"), self.vocab).eval()
        a = model(self.features[:1], self.captions[:1, :-1])
        b = model(self.features[1:2], self.captions[:1, :-1])
        self.assertFalse(torch.allclose(a, b))


class DecodingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.vocab = toy_vocab()
        self.features = torch.randn(6, 16, 3, 3)

    def check_rows(self, rows, max_len):
        self.assertEqual(len(rows), self.features.shape[0])
        for row in rows:
            self.assertLessEqual(len(row), max_len - 1)
            self.assertNotIn(self.vocab.start, row)
            self.assertNotIn(self.vocab.pad, row)
            if self.vocab.end in row:
                self.assertEqual(row.index(self.vocab.end), len(row) - 1)   # nothing after <end>

    def test_greedy_and_beam_follow_the_interface(self):
        for kind in ("lstm", "attention"):
            model = build_decoder(small_config(kind), self.vocab)
            self.check_rows(model.generate(self.features), self.vocab.max_len)
            self.check_rows(model.generate(self.features, method="beam", k=3), self.vocab.max_len)
            self.check_rows(model.generate(self.features, method="beam", k=3, max_len=4), 4)
            with self.assertRaises(ValueError):
                model.generate(self.features, method="sample")

    def test_beam_of_one_is_greedy(self):
        for kind in ("lstm", "attention"):
            model = build_decoder(small_config(kind), self.vocab)
            self.assertEqual(model.generate(self.features, method="beam", k=1),
                             model.generate(self.features, method="greedy"))

    def test_batched_beam_equals_one_image_at_a_time(self):
        """Catches beams of one image being mixed up with another image's in the [B*k] rows."""
        model = build_decoder(small_config("attention"), self.vocab)
        together = model.generate(self.features, method="beam", k=4)
        alone = [model.generate(self.features[i:i + 1], method="beam", k=4)[0] for i in range(len(self.features))]
        self.assertEqual(together, alone)

    def test_generation_keeps_training_mode(self):
        model = build_decoder(small_config("attention"), self.vocab).train()
        model.generate(self.features, method="beam", k=2)
        self.assertTrue(model.training)

    @torch.no_grad()
    def sequence_log_prob(self, model, features, row):
        state = model.init_state(features)
        token, total = torch.tensor([self.vocab.start]), 0.0
        for word in row:
            logits, state, _ = model.step(token, state)
            total += float(model._log_probs(logits)[0, word])
            token = torch.tensor([word])
        return total

    def test_wide_beam_finds_the_most_likely_caption(self):
        """With a beam as wide as the search space, beam search must be exact: compare with brute force."""
        vocab = Vocabulary(["<pad>", "<start>", "<end>", "<unk>", "red", "bird"], max_len=5)   # <= 4 ids out
        model = build_decoder(small_config("attention"), vocab).eval()
        allowed = [vocab.end, vocab.unk, vocab.stoi["red"], vocab.stoi["bird"]]
        features = torch.randn(1, 16, 3, 3)
        with torch.no_grad():
            candidates = []
            for length in range(1, 5):                     # every caption of 1-4 ids; only the last may be <end>
                for body in itertools.product([t for t in allowed if t != vocab.end], repeat=length - 1):
                    for last in allowed:
                        row = [*body, last]
                        if length == 4 or last == vocab.end:
                            candidates.append((self.sequence_log_prob(model, features, row), row))
            best_score, best_row = max(candidates)
            found = model.generate(features, method="beam", k=64, max_len=5, length_penalty=0.0)[0]
        self.assertEqual(found, best_row)
        self.assertTrue(math.isclose(self.sequence_log_prob(model, features, found), best_score, rel_tol=1e-5))

    def test_greedy_returns_attention_for_heatmaps(self):
        model = build_decoder(small_config("attention"), self.vocab)
        rows, weights = model.greedy(self.features)
        self.assertEqual(weights.shape[0], 6)
        self.assertEqual(weights.shape[2], 9)
        self.assertGreaterEqual(weights.shape[1], max(len(r) for r in rows))


if __name__ == "__main__":
    unittest.main()
