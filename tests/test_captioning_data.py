"""Tests for the captioning data pipeline (Member 3): caption table, vocabulary, tokens, dataset, features.
CPU only, no download, a few seconds.

    python -m unittest tests.test_captioning_data -v
"""
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from src.data.caption_dataset import CaptionDataset, encode_split, make_caption_loader
from src.data.caption_features import (FrozenEncoder, check_reference_accuracy, freeze, get_encoder_transform,
                                       head_accuracy, load_scratch_encoder, weights_fingerprint)
from src.data.caption_source import build_caption_table, captions_by_image, clean_for_partition, image_id, table_summary
from src.data.caption_vocab import SPECIALS, Vocabulary, cutoff_table, tokenize
from src.models.scratch_resnet import ScratchResNet

DESCRIPTIONS = {
    "train": pd.DataFrame({"description": ["this bird is grey with a red crown.\nthe the bird has a whtie belly\n",
                                           "a small blue bird.\n\na blue bird with black wings"],
                           "file_name": ["A_0001_1.jpg", "B_0002_2.jpg"], "label": [0, 1]}),
    "test": pd.DataFrame({"description": ["a grey bird with a whtie belly.\nthis is a bird"],
                          "file_name": ["C_0003_3.jpg"], "label": [2]}),
}
SPLITS = pd.DataFrame({"partition": ["train", "validation", "test"], "split": ["train", "train", "test"],
                       "index": [0, 1, 0], "file_name": ["A_0001_1.jpg", "B_0002_2.jpg", "C_0003_3.jpg"],
                       "label": [0, 1, 2]})
SPLITS["image_id"] = SPLITS["file_name"].map(image_id)


class CaptionTableTest(unittest.TestCase):
    def setUp(self):
        self.table = build_caption_table(SPLITS, DESCRIPTIONS)

    def test_one_row_per_caption_blank_lines_dropped(self):
        self.assertEqual(table_summary(self.table)["captions"].to_dict(), {"train": 2, "validation": 2, "test": 2})
        # the blank line in B is skipped but numbering keeps the line position (Task 1.1's numbering)
        self.assertEqual(self.table[self.table["image_id"] == "B_0002_2"]["caption_number"].tolist(), [1, 3])

    def test_task1_cleaning_on_train_but_test_stays_raw(self):
        train = captions_by_image(self.table, "train")["A_0001_1"]
        self.assertEqual(train, ["this bird is gray with a red crown.", "the bird has a white belly"])
        test = captions_by_image(self.table, "test")["C_0003_3"]
        self.assertEqual(test[0], "a grey bird with a whtie belly.")
        self.assertEqual(clean_for_partition("grey", "test"), "grey")

    def test_label_mismatch_is_an_error(self):
        bad = SPLITS.copy()
        bad.loc[0, "label"] = 5
        with self.assertRaises(ValueError):
            build_caption_table(bad, DESCRIPTIONS)


class VocabularyTest(unittest.TestCase):
    CAPTIONS = ["This bird is red.", "this bird is blue", "a red bird", "a bird's crown", "rare words here"]

    def test_tokenize(self):
        self.assertEqual(tokenize("This bird's crown is RED, 2 wings!"), ["this", "bird's", "crown", "is", "red", "wings"])

    def test_build_specials_cutoff_and_roundtrip(self):
        vocab = Vocabulary.build(self.CAPTIONS, min_freq=2, max_len_percentile=100)
        self.assertEqual(tuple(vocab.itos[:4]), SPECIALS)
        self.assertEqual((vocab.pad, vocab.start, vocab.end, vocab.unk), (0, 1, 2, 3))
        self.assertIn("bird", vocab.stoi)
        self.assertNotIn("rare", vocab.stoi)              # seen once < min_freq 2
        self.assertEqual(vocab.max_len, 4 + 2)            # longest caption 4 words + <start> + <end>
        ids = vocab.encode("this bird is red")
        self.assertEqual(len(ids), vocab.max_len)
        self.assertEqual(ids[0], vocab.start)
        self.assertEqual(vocab.decode(ids), "this bird is red")
        self.assertEqual(vocab.decode(vocab.encode("this bird is red and blue")), "this bird is red")   # cut
        self.assertEqual(vocab.decode(vocab.encode("rare bird")), "<unk> bird")

    def test_truncated_caption_still_ends_with_end(self):
        vocab = Vocabulary(list(SPECIALS) + ["a"], max_len=4)
        self.assertEqual(vocab.encode("a a a a a"), [1, 4, 4, 2])
        self.assertEqual(vocab.encode("a"), [1, 4, 2, 0])

    def test_save_load_contract(self):
        vocab = Vocabulary.build(self.CAPTIONS, min_freq=1)
        folder = Path(tempfile.mkdtemp())
        try:
            path = vocab.save(folder / "vocab.json")
            import json
            data = json.loads(path.read_text(encoding="utf-8"))
            for key in ("itos", "stoi", "pad", "start", "end", "unk", "max_len"):
                self.assertIn(key, data)
            again = Vocabulary.load(path)
            self.assertEqual(again.itos, vocab.itos)
            self.assertEqual(again.fingerprint(), vocab.fingerprint())
        finally:
            shutil.rmtree(folder)

    def test_cutoff_table_monotonic(self):
        rows = cutoff_table(self.CAPTIONS, cutoffs=(1, 2, 3))
        sizes = [r["vocab_size"] for r in rows]
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        self.assertAlmostEqual(rows[0]["token_coverage"], 1.0)


def fake_payloads(n=3, channels=8, grid=2):
    table = build_caption_table(SPLITS.assign(partition="train"), DESCRIPTIONS)
    vocab = Vocabulary.build(table["cleaned_caption"], min_freq=1)
    ids = SPLITS["image_id"].tolist()[:n]
    tokens = encode_split(table, vocab, ids, "train")
    features = {"features": torch.randn(n, channels, grid, grid).half(), "image_ids": ids, "split": "train"}
    return vocab, tokens, features


class CaptionDatasetTest(unittest.TestCase):
    def test_token_payload_shapes(self):
        vocab, tokens, _ = fake_payloads()
        self.assertEqual(tuple(tokens["captions"].shape), (3, 10, vocab.max_len))
        self.assertEqual(tokens["num_captions"].tolist(), [2, 2, 2])
        self.assertTrue((tokens["captions"][:, 2:] == vocab.pad).all())   # missing captions are all <pad>
        self.assertTrue((tokens["captions"][:, :2, 0] == vocab.start).all())

    def test_modes(self):
        vocab, tokens, features = fake_payloads()
        pairs = CaptionDataset(features, tokens, "all_pairs")
        self.assertEqual(len(pairs), 6)
        item = pairs[1]
        self.assertEqual(item["features"].dtype, torch.float32)
        self.assertEqual(item["caption"].dtype, torch.long)
        self.assertEqual(vocab.decode(item["caption"]), "the bird has a white belly")
        self.assertEqual(len(CaptionDataset(features, tokens, "sample_one")), 3)
        self.assertNotIn("caption", CaptionDataset(features, tokens, "images")[0])

    def test_order_mismatch_is_an_error(self):
        _, tokens, features = fake_payloads()
        features["image_ids"] = features["image_ids"][::-1]
        with self.assertRaises(ValueError):
            CaptionDataset(features, tokens)

    def test_loader_batches(self):
        vocab, tokens, features = fake_payloads()
        loader = make_caption_loader("train", {"seed": 42}, features, tokens, batch_size=4)
        batch = next(iter(loader))
        self.assertEqual(tuple(batch["features"].shape), (4, 8, 2, 2))
        self.assertEqual(tuple(batch["caption"].shape), (4, vocab.max_len))


class FeatureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.folder = Path(tempfile.mkdtemp())
        cls.checkpoint = cls.folder / "encoder.pth"
        torch.save({"model_state_dict": ScratchResNet().state_dict(), "epoch": 0}, cls.checkpoint)
        cls.encoder = load_scratch_encoder(cls.checkpoint)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def test_spatial_shapes(self):
        self.assertEqual(tuple(self.encoder(torch.randn(2, 3, 128, 128)).shape), (2, 512, 8, 8))
        self.assertEqual(tuple(self.encoder(torch.randn(1, 3, 224, 224)).shape), (1, 512, 14, 14))

    def test_frozen_no_grad_bn_eval_and_unchanged_by_a_training_step(self):
        self.assertTrue(all(not p.requires_grad for p in self.encoder.parameters()))
        self.encoder.train()                                      # must stay in eval mode
        self.assertFalse(any(m.training for m in self.encoder.modules()))
        before = weights_fingerprint(self.encoder)
        projection = torch.nn.Linear(512, 4)                      # a decoder-side layer that DOES learn
        optimizer = torch.optim.SGD(list(projection.parameters()) + list(self.encoder.parameters()), lr=1.0)
        features = self.encoder(torch.randn(4, 3, 128, 128))
        loss = projection(features.mean(dim=(2, 3))).pow(2).mean()
        loss.backward()
        optimizer.step()
        self.assertEqual(weights_fingerprint(self.encoder), before)

    def test_head_accuracy_matches_full_classifier(self):
        """Pooling the cached features + fc must equal the full Task 1 classifier's prediction."""
        from src.training.train_scratch_resnet import load_checkpoint
        classifier, _ = load_checkpoint(self.checkpoint, torch.device("cpu"))
        images = torch.randn(6, 3, 128, 128)
        labels = classifier(images).argmax(1)
        payload = {"features": self.encoder(images), "labels": labels}
        self.assertEqual(head_accuracy(self.encoder, payload), 1.0)

    def test_transform_is_task1_pipeline_at_128(self):
        from PIL import Image
        from torchvision import transforms as T
        from src.training.train_scratch_resnet import make_transforms
        image = Image.fromarray((torch.rand(170, 230, 3) * 255).byte().numpy())
        task1 = make_transforms()[1](T.Compose([T.Resize(144), T.CenterCrop(144)])(image))
        self.assertTrue(torch.equal(get_encoder_transform(128)(image), task1))
        self.assertEqual(tuple(get_encoder_transform(224)(image).shape), (3, 224, 224))

    def test_freeze_helper(self):
        layer = freeze(torch.nn.BatchNorm2d(3).train())
        self.assertFalse(layer.training)
        self.assertTrue(isinstance(self.encoder, FrozenEncoder))


class ReferenceCheckTest(unittest.TestCase):
    """The 56.04% check: tolerance from the config, measured value always recorded."""
    CFG = {"encoder": {"expected_test_accuracy": 0.5604, "accuracy_tolerance": 0.001}, "smoke": False}

    def check(self, correct, encoder="scratch_resnet", size=128, n=5794):
        report = {"encoder": encoder, "splits": {"test": {"head_accuracy": correct / n}}}
        return check_reference_accuracy(self.CFG, report, size), report

    def test_one_image_off_passes_and_is_recorded(self):
        result, report = self.check(3246)                      # 56.02%: float32 vs AMP, 1 image
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(report["reference_check"]["measured"], 3246 / 5794)

    def test_boundary_and_beyond(self):
        self.assertTrue(self.check(5594, n=10000)[0]["passed"])     # exactly 0.1 points below
        self.assertFalse(self.check(5593, n=10000)[0]["passed"])    # 0.11 points below
        self.assertFalse(self.check(1311)[0]["passed"])             # the 22.6% stride bug

    def test_not_applied_to_other_sizes_or_encoders(self):
        self.assertIsNone(self.check(2063, size=224)[0])            # 35.61% at 224 is expected, only reported
        self.assertIsNone(self.check(100, encoder="resnet50")[0])


if __name__ == "__main__":
    unittest.main()
