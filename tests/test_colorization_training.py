"""Tests for src/training/colorization_losses.py and src/training/train_colorization.py.
CPU only, small fake images (Member 1's fixture), well under a minute.

    python -m unittest discover -s tests -p test_colorization_training.py -v
"""
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from src.data.colorization_dataset import make_loader
from src.models.colorization_unet import build_colorization_model
from src.tracking import MemoryTracker, NoOpTracker
from src.training.colorization_losses import L1ColorLoss, build_loss
from src.training.train_colorization import (
    ColorizationTrainer,
    build_optimizer,
    build_scheduler,
    training_loader,
)
from test_colorization_dataset import make_fixture

TRAIN_CFG = {"optimizer": "adam", "lr": 1e-3, "encoder_lr": 1e-4, "weight_decay": 0.0, "scheduler": "cosine"}


class LossTest(unittest.TestCase):
    def test_l1_value(self):
        pred, true = torch.zeros(1, 2, 4, 4), torch.full((1, 2, 4, 4), 0.5)
        self.assertAlmostEqual(build_loss({"name": "l1"})(pred, true, None).item(), 0.5, places=6)

    def test_perfect_prediction_has_zero_loss(self):
        ab = torch.rand(2, 2, 8, 8) * 2 - 1
        self.assertEqual(L1ColorLoss()(ab, ab).item(), 0.0)

    def test_unknown_loss_is_rejected(self):
        with self.assertRaises(ValueError):
            build_loss({"name": "does_not_exist"})


class PerceptualLossTest(unittest.TestCase):
    """L1 + VGG perceptual loss (random VGG weights here: no 528 MB download in tests)."""

    def setUp(self):
        torch.manual_seed(0)
        self.loss = build_loss({"name": "l1_perceptual", "perceptual_weight": 0.3, "pretrained": False})
        self.L = torch.rand(2, 1, 32, 32) * 2 - 1
        self.ab = (torch.rand(2, 2, 32, 32) * 2 - 1) * 0.5

    def test_perfect_prediction_has_zero_loss(self):
        self.assertAlmostEqual(self.loss(self.ab, self.ab, self.L).item(), 0.0, places=5)

    def test_it_is_l1_plus_the_weighted_perceptual_term(self):
        pred = torch.zeros_like(self.ab)
        l1 = (pred - self.ab).abs().mean()
        expected = l1 + 0.3 * self.loss.perceptual(pred, self.ab, self.L)
        self.assertAlmostEqual(self.loss(pred, self.ab, self.L).item(), expected.item(), places=5)
        self.assertGreater(self.loss.perceptual(pred, self.ab, self.L).item(), 0.0)

    def test_gradients_reach_the_prediction_but_not_vgg(self):
        pred = torch.zeros_like(self.ab, requires_grad=True)
        self.loss(pred, self.ab, self.L).backward()
        self.assertGreater(pred.grad.abs().sum().item(), 0.0)
        self.assertFalse(any(p.requires_grad for p in self.loss.parameters()))
        self.loss.train()
        self.assertFalse(self.loss.features.vgg.training)   # VGG stays in eval mode

    def test_needs_L(self):
        with self.assertRaises(ValueError):
            self.loss(self.ab, self.ab, None)


class TrainerTest(unittest.TestCase):
    """A real (tiny) training run on the fake images: 5 train, 3 validation images of 32x32."""

    def setUp(self):
        torch.manual_seed(0)
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg, self.sources = make_fixture(self.tmp)
        self.train_loader = make_loader("train", self.cfg, sources=self.sources)
        self.val_loader = make_loader("validation", self.cfg, sources=self.sources)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def trainer(self, freeze=True, tracker=None):
        model = build_colorization_model(freeze_encoder=freeze)
        optimizer = build_optimizer(model, TRAIN_CFG)
        return ColorizationTrainer(model, build_loss({"name": "l1"}), optimizer, build_scheduler(optimizer, TRAIN_CFG, 2),
                                   torch.device("cpu"), self.tmp / "run", tracker or NoOpTracker(),
                                   config={"model": {"freeze": freeze}, "loss": {"name": "l1"}, "train": TRAIN_CFG})

    def test_fit_logs_validates_and_saves_checkpoints(self):
        tracker = MemoryTracker()
        trainer = self.trainer(tracker=tracker)
        tracker.start_run("test")
        best = trainer.fit(self.train_loader, self.val_loader, epochs=2)
        tracker.end_run()

        self.assertEqual([row["epoch"] for row in trainer.history], [1, 2])
        for name in ("last.pt", "best.pt", "history.csv"):
            self.assertTrue((self.tmp / "run" / name).is_file(), name)
        self.assertIn(best["epoch"], (1, 2))
        steps = [step for step, _ in tracker.runs[0]["metrics"]]
        self.assertEqual(steps, [1, 2])
        logged = tracker.runs[0]["metrics"][0][1]
        for key in ("train_loss", "val_loss", "val_psnr", "val_ssim", "val_mae", "val_colorfulness_pred"):
            self.assertIn(key, logged)
        self.assertEqual(logged["val_n_images"], 3)   # all validation images were scored

    def test_resume_continues_at_the_next_epoch(self):
        first = self.trainer()
        first.fit(self.train_loader, self.val_loader, epochs=1)
        weights_after_epoch_1 = {k: v.clone() for k, v in first.model.state_dict().items()}

        second = self.trainer()
        second.resume(self.tmp / "run" / "last.pt")
        self.assertEqual(second.start_epoch, 2)
        for name, value in second.model.state_dict().items():
            self.assertTrue(torch.equal(value, weights_after_epoch_1[name]), name)
        second.fit(self.train_loader, self.val_loader, epochs=2)
        self.assertEqual([row["epoch"] for row in second.history], [1, 2])

    def test_frozen_encoder_gets_no_optimizer_group(self):
        self.assertEqual(len(self.trainer(freeze=True).optimizer.param_groups), 1)    # decoder only
        self.assertEqual(len(self.trainer(freeze=False).optimizer.param_groups), 2)   # decoder + encoder

    def test_test_split_is_refused(self):
        with self.assertRaises(ValueError):
            training_loader("test", self.cfg)


if __name__ == "__main__":
    unittest.main()
