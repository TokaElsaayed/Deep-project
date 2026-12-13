"""Tests for Member 4's caption training, checkpoints, attention figures and predictor.

CPU only, no dataset download: a synthetic data folder in Member 3's layout (cached features, token ids,
captions.csv, vocab.json) where each image's features encode which of three captions it has.
    python -m unittest tests.test_caption_training -v
"""
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
import yaml
from PIL import Image

from src.data.caption_features import file_sha256
from src.data.caption_vocab import Vocabulary
from src.evaluation.caption_evaluate import evaluate_checkpoint, load_decoder
from src.models.caption_decoder import build_decoder
from src.training.train_caption import run, tensor_sha256, training_split
from src.visualization.caption_attention import attention_entropy, plot_attention

REPO = Path(__file__).resolve().parents[1]
ENCODER = REPO / "outputs" / "baseline" / "best.pth"              # the real Task 1 encoder (committed)
CONCEPTS = ["a red bird", "a blue bird with small wings", "this small bird has a white belly"]
WORDS = sorted({w for c in CONCEPTS for w in c.split()})
CHANNELS, SIDE = 512, 8                                            # the main setting's 512 x 8 x 8


def make_payload(split: str, concepts: list[int], seed: int) -> dict:
    """Image i's features: a bright 'blob' in channel block concepts[i] (+ noise), so the caption is learnable."""
    generator = torch.Generator().manual_seed(seed)
    features = 0.1 * torch.randn(len(concepts), CHANNELS, SIDE, SIDE, generator=generator)
    for i, concept in enumerate(concepts):
        features[i, concept * 100:(concept + 1) * 100] += 1.0
    return {"features": features.half(), "image_ids": [f"{split}_{i}" for i in range(len(concepts))],
            "split": split, "encoder": "scratch_resnet", "encoder_sha256": file_sha256(ENCODER), "input_size": 128,
            "labels": torch.tensor(concepts)}


class SyntheticRoot:
    """Member 3's folder layout with synthetic content, and a training config pointing at it."""

    def __init__(self, tmp: Path, select_by: str = "val_loss", epochs: int = 40, kind: str = "attention"):
        self.tmp = tmp
        self.vocab = Vocabulary(["<pad>", "<start>", "<end>", "<unk>", *WORDS], max_len=10)
        self.root = tmp / "root"
        concepts = {"train": [0, 1, 2] * 4, "validation": [0, 1, 2], "test": [2, 1, 0]}
        rows = []
        folder = self.root / "features" / f"{file_sha256(ENCODER)[:12]}_128"
        folder.mkdir(parents=True)
        tokens = self.root / "tokens" / self.vocab.fingerprint()
        tokens.mkdir(parents=True)
        for n, (split, labels) in enumerate(concepts.items()):
            payload = make_payload(split, labels, seed=n)
            torch.save(payload, folder / f"{split}.pt")
            captions = torch.full((len(labels), 10, self.vocab.max_len), self.vocab.pad, dtype=torch.int32)
            for i, concept in enumerate(labels):
                captions[i] = torch.tensor(self.vocab.encode(CONCEPTS[concept]))
                for c in range(10):
                    rows.append({"image_id": payload["image_ids"][i], "partition": split, "caption_number": c,
                                 "cleaned_caption": CONCEPTS[concept], "original_caption": CONCEPTS[concept]})
            torch.save({"captions": captions, "num_captions": torch.full((len(labels),), 10, dtype=torch.int16),
                        "image_ids": payload["image_ids"], "split": split,
                        "vocab_fingerprint": self.vocab.fingerprint(), "max_len": self.vocab.max_len},
                       tokens / f"{split}.pt")
        pd.DataFrame(rows).to_csv(self.root / "captions.csv", index=False)
        self.data_config = tmp / "caption_data.yaml"
        self.data_config.write_text(yaml.safe_dump({
            "eda_config": str(REPO / "configs" / "eda.yaml"), "splits": str(REPO / "outputs" / "eda" / "splits.csv"),
            "output_dir": str(tmp / "out"), "vocab_file": str(self.vocab.save(tmp / "vocab.json")),
            "root": str(self.root), "hf_cache": None, "captions_table": "captions.csv", "features_dir": "features",
            "tokens_dir": "tokens", "vocab": {"min_freq": 1, "max_len_percentile": 95},
            "encoder": {"name": "scratch_resnet", "checkpoint": str(ENCODER), "input_size": 128},
            "evaluation": {"decode": "greedy", "k": 3, "batch_size": 8, "loader": None},
            "tracking": {"backend": "none", "experiment": "test-captioning", "root": "tracking"},
            "figures": {"n_random": 2, "n_best_worst": 1}, "seed": 42}), encoding="utf-8")
        self.config = tmp / "caption_test.yaml"
        self.config.write_text(yaml.safe_dump({
            "task": "caption", "run_name": "caption/m4/unit-test", "run_type": "experiment", "seed": 42,
            "data": {"config": str(self.data_config), "features": None, "mode": "all_pairs"},
            "model": {"type": kind, "proj_dim": 32, "embed_dim": 16, "hidden_dim": 48, "attention_dim": 16,
                      "dropout": 0.0, "length_penalty": 0.0},
            "train": {"epochs": epochs, "batch_size": 16, "optimizer": "adam", "lr": 0.01, "weight_decay": 0.0,
                      "scheduler": "none", "early_stopping": None, "grad_clip": 5.0, "label_smoothing": 0.0,
                      "attention_reg": 1.0 if kind == "attention" else 0.0, "amp": True, "select_by": select_by,
                      "decode_batch_size": 8},
            "smoke": {"epochs": 1, "max_batches": 1, "val_images": 2},
            "output": {"checkpoint_root": str(tmp / "checkpoints")}}), encoding="utf-8")
        self.run_dir = self.root / "checkpoints" / "caption" / "m4" / "unit-test"

    def data_cfg(self):
        from src.data.caption_source import load_config
        return load_config(self.data_config)


class TrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.data = SyntheticRoot(cls.tmp)
        cls.best = run(cls.data.config, root=str(cls.data.root), device="cpu")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_run_folder_follows_the_drive_layout(self):
        for name in ("best.pt", "last.pt", "history.csv", "curves.png", "config.yaml"):
            self.assertTrue((self.data.run_dir / name).is_file(), name)
        epochs = list(pd.read_csv(self.data.run_dir / "history.csv")["epoch"])
        self.assertEqual(epochs[:40], list(range(1, 41)))      # 42 if the resume test already ran

    def test_learns_to_caption_from_the_features(self):
        """Overfitting 3 concepts proves the teacher-forcing shift, the loss mask and greedy decoding agree."""
        model, info = load_decoder(self.data.run_dir / "best.pt", self.data.vocab)
        payload = torch.load(self.data.root / "features" / f"{file_sha256(ENCODER)[:12]}_128" / "validation.pt",
                             weights_only=False)
        for method in ("greedy", "beam"):
            rows = model.eval().generate(payload["features"].float(), method=method, k=3)
            self.assertEqual([self.data.vocab.decode(r) for r in rows], CONCEPTS, method)
        self.assertEqual(info["vocab_fingerprint"], self.data.vocab.fingerprint())   # vocab saved with the model
        self.assertEqual(info["input_size"], 128)
        self.assertEqual(info["run_name"], "caption/m4/unit-test")

    def test_best_checkpoint_goes_through_member3_evaluation(self):
        cfg = self.data.data_cfg()
        refs = {f"validation_{i}": [CONCEPTS[i]] * 10 for i in range(3)}
        result = evaluate_checkpoint(cfg, self.data.run_dir / "best.pt", "validation", "caption/m4/unit-test",
                                     method="beam", k=2, device="cpu", refs=refs, train_captions=CONCEPTS,
                                     figures=False, meteor=False)
        self.assertGreater(result["scores"]["bleu4"], 0.9)
        with self.assertRaises(PermissionError):           # the test split needs --final
            evaluate_checkpoint(cfg, self.data.run_dir / "best.pt", "test", "caption/m4/unit-test", device="cpu",
                                figures=False, meteor=False)

    def test_resume_continues_and_a_finished_run_is_never_overwritten(self):
        with self.assertRaises(FileExistsError):
            run(self.data.config, root=str(self.data.root), device="cpu")
        run(self.data.config, root=str(self.data.root), device="cpu", resume=True, epochs=42)
        history = pd.read_csv(self.data.run_dir / "history.csv")
        self.assertEqual(list(history["epoch"]), list(range(1, 43)))

    def test_attention_entropy_and_figure(self):
        model, _ = load_decoder(self.data.run_dir / "best.pt", self.data.vocab)
        payload = torch.load(self.data.root / "features" / f"{file_sha256(ENCODER)[:12]}_128" / "validation.pt",
                             weights_only=False)
        entropy = attention_entropy(model.eval(), payload, self.data.vocab)
        self.assertTrue(0.0 < entropy <= 1.0)
        from src.visualization.caption_attention import attend
        captions = attend(model, payload["features"][:2].float(), self.data.vocab)
        self.assertEqual(captions[0][1].shape[1:], (SIDE, SIDE))
        path = plot_attention([Image.new("RGB", (128, 128), "white")] * 2, captions, self.tmp / "att.png", "test")
        self.assertTrue(path.is_file())

    def test_predictor_runs_the_real_encoder_on_a_photo(self):
        """One photo -> the real Task 1 encoder (hash-checked) -> the trained decoder -> words + heatmaps."""
        from src.tasks.caption import CaptionPredictor
        predictor = CaptionPredictor.from_checkpoint(self.data.run_dir / "best.pt", ENCODER, "cpu")
        photo = self.tmp / "bird.png"
        Image.new("RGB", (200, 160), (120, 90, 60)).save(photo)
        result = predictor.caption_file(photo, self.tmp / "pred", method="beam", k=2)
        self.assertIsInstance(result["caption"], str)
        self.assertTrue(Path(result["attention_figure"]).is_file())
        fake = self.tmp / "other_encoder.pth"
        fake.write_bytes(b"not the encoder")
        with self.assertRaises(ValueError):
            CaptionPredictor.from_checkpoint(self.data.run_dir / "best.pt", fake, "cpu")


class SmallRunsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_lstm_baseline_selected_by_cider_and_smoke_folder(self):
        data = SyntheticRoot(self.tmp, select_by="val_cider", epochs=3, kind="lstm")
        best = run(data.config, root=str(data.root), device="cpu")
        self.assertIn("val_cider", best["metrics"])
        self.assertIn("val_unique_ratio", best["metrics"])
        run(data.config, root=str(data.root), device="cpu", smoke=True)   # smoke runs go to a separate folder
        smoke = self.tmp / "out" / "smoke" / "checkpoints" / "m4" / "unit-test"
        self.assertTrue((smoke / "best.pt").is_file())

    def test_training_never_touches_the_test_split(self):
        for split in ("train", "validation", "val"):
            training_split(split)
        with self.assertRaises(ValueError):
            training_split("test")

    def test_features_fingerprint_detects_a_change(self):
        tensor = torch.zeros(2, 3)
        before = tensor_sha256(tensor)
        tensor[0, 0] = 1
        self.assertNotEqual(before, tensor_sha256(tensor))

    def test_decoder_has_no_encoder_weights(self):
        """The encoder is frozen by construction: the decoder never holds it, only its cached output."""
        vocab = Vocabulary(["<pad>", "<start>", "<end>", "<unk>", "a"], max_len=5)
        model = build_decoder({"type": "attention", "in_channels": 512}, vocab)
        names = [name for name, _ in model.named_parameters()]
        self.assertFalse(any(name.startswith(("encoder", "body", "stem", "layers")) for name in names))


if __name__ == "__main__":
    unittest.main()
