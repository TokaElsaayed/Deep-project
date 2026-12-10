"""Tests for src/evaluation/caption_evaluate.py: the checkpoint contract and the one evaluation command.

CPU only, no dataset download: a toy decoder, synthetic cached features and synthetic references.
    python -m unittest tests.test_caption_evaluate -v
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.data.caption_vocab import Vocabulary
from src.evaluation.caption_evaluate import (evaluate_checkpoint, features_folder, generate_captions, load_model,
                                             record_run, save_decoder_checkpoint)
from src.tracking import MemoryTracker

ENCODER_BYTES = b"stand-in for outputs/baseline/best.pth"
ENCODER_SHA = hashlib.sha256(ENCODER_BYTES).hexdigest()
WORDS = ["red", "blue", "bird", "a"]


class ToyDecoder(torch.nn.Module):
    """The team plan's interface: generate(features, method="greedy"|"beam", k=...) -> list of token lists."""

    def __init__(self, channels: int, vocab: Vocabulary):
        super().__init__()
        self.vocab = vocab
        self.colour = torch.nn.Linear(channels, 2)              # red or blue from the pooled features
        self.calls = []

    def generate(self, features, method="greedy", k=1):
        self.calls.append({"method": method, "k": k})
        colour = self.colour(features.mean(dim=(2, 3))).argmax(dim=1).tolist()
        v = self.vocab.stoi
        # <start> a red|blue bird <end> a : the leading <start> and the tokens after <end> must be ignored
        return [[self.vocab.start, v["a"], v["red"] if c == 0 else v["blue"], v["bird"], self.vocab.end, v["a"]]
                for c in colour]


class BeamSizeDecoder(ToyDecoder):
    """Another plausible signature: beam_size instead of k, a max_len, and a [B, T] tensor as output."""

    def generate(self, features, method="greedy", beam_size=1, max_len=20):
        self.calls.append({"method": method, "beam_size": beam_size, "max_len": max_len})
        return torch.tensor(super().generate(features, method))


def build_toy(model_config, vocab):
    return ToyDecoder(model_config["channels"], vocab)


def load_plain_state_dict(path, vocab, device):
    """A loader hook for a checkpoint format that is NOT ours: a bare state_dict, no metadata, model only."""
    model = BeamSizeDecoder(3, vocab)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model


class EvaluateCommandTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.vocab = Vocabulary(["<pad>", "<start>", "<end>", "<unk>", *WORDS], max_len=8)
        self.cfg = {"output_dir": self.tmp / "out", "features_dir": self.tmp / "features",
                    "vocab_file": self.vocab.save(self.tmp / "vocab.json"), "seed": 42, "smoke": False,
                    "evaluation": {"decode": "greedy", "k": 3, "batch_size": 2},
                    "encoder": {"checkpoint": self.tmp / "best.pth", "input_size": 128}}
        self.cfg["encoder"]["checkpoint"].write_bytes(ENCODER_BYTES)
        folder = self.cfg["features_dir"] / f"{ENCODER_SHA[:12]}_128"
        folder.mkdir(parents=True)
        features = torch.zeros(4, 3, 2, 2)
        features[:2, 0] = 1.0                                   # images 0-1 "red", 2-3 "blue"
        features[2:, 1] = 1.0
        self.ids = ["img_0", "img_1", "img_2", "img_3"]
        for split in ("train", "validation", "test"):
            torch.save({"features": features.half(), "image_ids": self.ids, "split": split,
                        "encoder": "scratch_resnet", "encoder_sha256": ENCODER_SHA, "input_size": 128},
                       folder / f"{split}.pt")
        self.payload = torch.load(folder / "validation.pt", weights_only=False)
        self.model = ToyDecoder(3, self.vocab)
        with torch.no_grad():
            self.model.colour.weight.copy_(torch.tensor([[1.0, 0, 0], [0, 1.0, 0]]))
            self.model.colour.bias.zero_()
        self.ckpt = save_decoder_checkpoint(self.tmp / "decoder.pt", self.model, "tests.test_caption_evaluate:build_toy",
                                            {"channels": 3}, self.vocab, self.payload, {"epoch": 7},
                                            vocab_path=self.cfg["vocab_file"])
        self.refs = {i: ["a red bird", "this bird is red"] if n < 2 else ["a blue bird", "this bird is blue"]
                     for n, i in enumerate(self.ids)}
        self.train = ["a red bird", "a blue bird"]

    def run_eval(self, **kwargs):
        tracker = MemoryTracker()
        result = evaluate_checkpoint(self.cfg, self.ckpt, kwargs.pop("split", "validation"), "caption/m4/toy",
                                     device="cpu", tracker=tracker, figures=False, meteor=False, refs=self.refs,
                                     train_captions=self.train, **kwargs)
        return result, tracker

    def test_round_trip_and_generation(self):
        model, info = load_model("src.evaluation.caption_evaluate:load_decoder", self.ckpt, self.vocab, "cpu")
        self.assertEqual(info["encoder_sha256"], ENCODER_SHA)
        self.assertEqual(info["epoch"], 7)
        predictions = generate_captions(model, self.payload, self.vocab, batch_size=3)   # uneven last batch
        self.assertEqual(predictions, {"img_0": "a red bird", "img_1": "a red bird",
                                       "img_2": "a blue bird", "img_3": "a blue bird"})

    def test_scores_runs_csv_and_tracker(self):
        result, tracker = self.run_eval()
        self.assertAlmostEqual(result["scores"]["bleu1"], 1.0, places=5)
        self.assertEqual(result["diagnostics"]["unique_captions"], 2)
        runs = (self.cfg["output_dir"] / "runs.csv").read_text(encoding="utf-8")
        self.assertIn("caption/m4/toy,validation", runs)
        run = tracker.runs[0]
        self.assertEqual(run["name"], "caption/m4/toy/validation")
        self.assertEqual(run["tags"], {"type": "experiment"})            # team plan section 6 tag set
        params = run["params"]
        self.assertEqual(params["vocab_fingerprint"], self.vocab.fingerprint())
        self.assertEqual(params["features_folder"], f"{ENCODER_SHA[:12]}_128")
        self.assertEqual(params["vocab_checked"], True)
        self.assertEqual((params["encoder_sha256"], params["input_size"]), (ENCODER_SHA, 128))
        self.assertEqual((params["member"], params["split"], params["final"]), ("m4", "validation", False))
        self.assertIn("git_commit", params)
        self.assertIn("splits_sha256", params)
        self.assertEqual(params["decode"], "greedy")
        self.assertEqual(params["model.channels"], 3)
        self.assertEqual(params["train.epoch"], 7)
        logged = {k for _, metrics in run["metrics"] for k in metrics}
        self.assertTrue({"validation_bleu4", "validation_cider", "validation_unique_ratio"} <= logged)
        self.assertEqual(len(run["artifacts"]), 3)              # predictions, scores, per-image table

    def test_plan_interface_k_only_for_beam(self):
        model, _ = load_model("src.evaluation.caption_evaluate:load_decoder", self.ckpt, self.vocab, "cpu")
        generate_captions(model, self.payload, self.vocab, "greedy", batch_size=4)
        generate_captions(model, self.payload, self.vocab, "beam", k=5, batch_size=4)
        self.assertEqual(model.calls, [{"method": "greedy", "k": 1}, {"method": "beam", "k": 5}])

    def test_beam_width_comes_from_config_or_flags(self):
        _, tracker = self.run_eval(method="beam")
        self.assertEqual(tracker.runs[0]["params"]["k"], 3)               # config evaluation.k
        _, tracker = self.run_eval(method="beam", k=5)
        self.assertEqual(tracker.runs[0]["params"]["k"], 5)

    def test_saved_checkpoint_carries_the_vocabulary(self):
        checkpoint = torch.load(self.ckpt, weights_only=False)
        self.assertEqual(checkpoint["vocab"]["itos"], self.vocab.itos)
        self.assertEqual(checkpoint["vocab_fingerprint"], self.vocab.fingerprint())
        self.assertEqual(checkpoint["vocab_path"], str(self.cfg["vocab_file"]))

    def test_other_checkpoint_format_through_a_loader_hook(self):
        plain = self.tmp / "member4_format.pth"
        torch.save(self.model.state_dict(), plain)
        tracker = MemoryTracker()
        result = evaluate_checkpoint(self.cfg, plain, "validation", "caption/m4/plain", method="beam", k=4,
                                     device="cpu", loader="tests.test_caption_evaluate:load_plain_state_dict",
                                     tracker=tracker, figures=False, meteor=False, refs=self.refs,
                                     train_captions=self.train)
        self.assertAlmostEqual(result["scores"]["bleu1"], 1.0, places=5)
        params = tracker.runs[0]["params"]
        self.assertEqual(params["vocab_checked"], False)                 # the hook gave no fingerprint
        self.assertEqual(params["features_folder"], f"{ENCODER_SHA[:12]}_128")  # from the config's encoder

    def test_beam_size_signature_tensor_output_and_max_len(self):
        model = BeamSizeDecoder(3, self.vocab)
        model.load_state_dict(self.model.state_dict())
        predictions = generate_captions(model, self.payload, self.vocab, "beam", k=2, batch_size=4)
        self.assertEqual(predictions["img_2"], "a blue bird")
        self.assertEqual(model.calls[0], {"method": "beam", "beam_size": 2, "max_len": self.vocab.max_len})

    def test_test_split_needs_final(self):
        with self.assertRaises(PermissionError):
            self.run_eval(split="test")
        result, tracker = self.run_eval(split="test", final=True)
        self.assertEqual(result["scores"]["n_images"], 4)
        self.assertEqual(tracker.runs[0]["tags"], {"type": "final"})

    def test_wrong_vocabulary_is_refused(self):
        other = Vocabulary(["<pad>", "<start>", "<end>", "<unk>", "green"], max_len=8)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            load_model("src.evaluation.caption_evaluate:load_decoder", self.ckpt, other, "cpu")

    def test_missing_features_folder_is_explained(self):
        self.assertEqual(features_folder(self.cfg).name, f"{ENCODER_SHA[:12]}_128")      # config's encoder
        with self.assertRaisesRegex(FileNotFoundError, "caption_prepare"):
            features_folder(self.cfg, "f" * 64, 128)

    def test_predictions_must_cover_the_split(self):
        predictions = {i: "a red bird" for i in self.ids[:3]}
        with self.assertRaisesRegex(ValueError, "1 images without a caption"):
            record_run(self.cfg, "caption/m4/partial", "validation", predictions, refs=self.refs,
                       train_captions=self.train, figures=False, meteor=False)

    def test_bad_builder_fails_when_saving(self):
        with self.assertRaises((ValueError, ModuleNotFoundError, AttributeError)):
            save_decoder_checkpoint(self.tmp / "x.pt", self.model, "no_colon_here", {}, self.vocab, self.payload)

    def test_predictions_file_command_logs_to_tracker(self):
        from unittest import mock

        from src.evaluation import caption_metrics
        path = self.tmp / "preds.json"
        path.write_text(json.dumps({i: "a red bird" for i in self.ids}), encoding="utf-8")
        tracker = MemoryTracker()
        with mock.patch("src.data.caption_source.load_config", return_value=self.cfg), \
                mock.patch("src.evaluation.caption_tracking.get_tracker", return_value=tracker), \
                mock.patch("src.data.caption_dataset.references", return_value=self.refs), \
                mock.patch("src.data.caption_source.ensure_caption_table", return_value=None), \
                mock.patch("src.data.caption_source.captions_by_image", return_value={"t": self.train}):
            caption_metrics.main(["score", "--predictions", str(path), "--split", "val", "--run", "caption/m4/file",
                                  "--no-meteor"])
        self.assertEqual(tracker.runs[0]["name"], "caption/m4/file/validation")
        self.assertEqual(tracker.runs[0]["params"]["source"], "predictions")
        self.assertEqual(tracker.runs[0]["tags"], {"type": "experiment"})


if __name__ == "__main__":
    unittest.main()
