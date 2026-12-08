"""Tests for src/models/colorization_unet.py. CPU only, a few seconds.

    python -m unittest discover -s tests -p test_colorization_unet.py -v
"""
import unittest
from pathlib import Path

import torch
from torch import nn

from src.models.colorization_unet import (
    ColorizationUNet,
    ScratchResNetEncoder,
    UNetDecoder,
    build_colorization_model,
)
from src.models.scratch_resnet import ScratchResNet

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "outputs" / "baseline" / "best.pth"


def fake_L(batch=2, size=128, seed=0):
    """Random L in [-1, 1], shape [B,1,size,size]."""
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(batch, 1, size, size, generator=generator) * 2 - 1


def train_one_step(model, L):
    """One optimizer step with a simple L1 loss against a random target."""
    model.train()
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    target = torch.rand(L.shape[0], 2, *L.shape[2:]) * 2 - 1
    loss = (model(L) - target).abs().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def snapshot(module):
    """A copy of every weight AND buffer (BatchNorm running mean/var are buffers)."""
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


class EncoderTest(unittest.TestCase):
    def test_feature_shapes_match_handoff_table(self):
        encoder = ScratchResNetEncoder(ScratchResNet()).eval()
        shapes = [tuple(f.shape[1:]) for f in encoder(fake_L())]
        self.assertEqual(shapes, [(64, 64, 64), (128, 32, 32), (256, 16, 16), (512, 8, 8)])

    def test_head_is_dropped(self):
        encoder = ScratchResNetEncoder(ScratchResNet())
        names = {name.split(".")[0] for name, _ in encoder.named_parameters()}
        self.assertEqual(names, {"stem", "layers"})  # no fc

    def test_wrong_stem_stride_is_rejected(self):
        # The Milestone 1 bug: stride 1 loads without error but is wrong.
        with self.assertRaises(ValueError):
            ScratchResNetEncoder(ScratchResNet(stem_stride=1))

    def test_preprocess_gives_gray_normalized_rgb(self):
        encoder = ScratchResNetEncoder(ScratchResNet())
        L = torch.full((1, 1, 16, 16), 1.0)  # L = 1 is white: RGB (1, 1, 1)
        x = encoder.preprocess(L)
        expected = (1.0 - encoder.mean) / encoder.std
        self.assertTrue(torch.allclose(x, expected.expand_as(x), atol=1e-3))


class ModelTest(unittest.TestCase):
    def test_output_shape_and_range(self):
        model = build_colorization_model().eval()
        with torch.no_grad():
            ab = model(fake_L())
        self.assertEqual(tuple(ab.shape), (2, 2, 128, 128))
        self.assertLessEqual(ab.abs().max().item(), 1.0)

    def test_rejects_bad_input(self):
        model = build_colorization_model().eval()
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 3, 128, 128))   # RGB instead of L
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 1, 100, 100))   # not a multiple of 16

    def test_decoder_is_swappable(self):
        # Any encoder that returns 4 maps with these channel counts works with the decoder.
        decoder = UNetDecoder(encoder_channels=(8, 16, 32, 64), last_channels=4)
        features = [torch.zeros(1, c, 32 // 2 ** i, 32 // 2 ** i) for i, c in enumerate((8, 16, 32, 64))]
        self.assertEqual(tuple(decoder(features, torch.zeros(1, 1, 64, 64)).shape), (1, 2, 64, 64))


class FreezeTest(unittest.TestCase):
    def test_frozen_encoder_does_not_change_after_a_training_step(self):
        torch.manual_seed(0)
        model = build_colorization_model(freeze_encoder=True)
        encoder_before = snapshot(model.encoder)
        decoder_before = snapshot(model.decoder)
        train_one_step(model, fake_L())
        for name, value in snapshot(model.encoder).items():   # weights AND BatchNorm statistics
            self.assertTrue(torch.equal(value, encoder_before[name]), f"encoder.{name} changed")
        changed = [n for n, v in snapshot(model.decoder).items() if not torch.equal(v, decoder_before[n])]
        self.assertTrue(changed, "the decoder should still learn")

    def test_frozen_encoder_stays_in_eval_mode(self):
        model = build_colorization_model(freeze_encoder=True)
        model.train()
        self.assertTrue(model.decoder.training)
        self.assertFalse(any(m.training for m in model.encoder.modules()))
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))

    def test_fine_tuned_encoder_does_change(self):
        torch.manual_seed(0)
        model = build_colorization_model(freeze_encoder=False)
        before = snapshot(model.encoder)
        train_one_step(model, fake_L())
        changed = [n for n, v in snapshot(model.encoder).items() if not torch.equal(v, before[n])]
        self.assertTrue(changed)


class ResNet50EncoderTest(unittest.TestCase):
    """The pretrained-comparison encoder (random weights here: no download in tests)."""

    def setUp(self):
        torch.manual_seed(0)
        self.model = build_colorization_model("resnet50", freeze_encoder=True, pretrained=False)

    def test_feature_shapes_and_output(self):
        shapes = [tuple(f.shape[1:]) for f in self.model.encoder.eval()(fake_L())]
        self.assertEqual(shapes, [(64, 64, 64), (256, 32, 32), (512, 16, 16), (1024, 8, 8)])
        with torch.no_grad():
            self.assertEqual(tuple(self.model.eval()(fake_L()).shape), (2, 2, 128, 128))

    def test_layer4_and_head_are_dropped(self):
        names = {name.split(".")[0] for name, _ in self.model.encoder.named_parameters()}
        self.assertEqual(names, {"stem", "layers"})
        self.assertEqual(len(self.model.encoder.layers), 3)   # layer1..layer3, no layer4

    def test_same_decoder_widths_as_the_scratch_model(self):
        scratch = build_colorization_model()
        for name in ("up1", "up2", "up3", "up4"):
            self.assertEqual(getattr(self.model.decoder, name).up.out_channels,
                             getattr(scratch.decoder, name).up.out_channels, name)

    def test_frozen_resnet50_does_not_change(self):
        before = snapshot(self.model.encoder)
        train_one_step(self.model, fake_L())
        for name, value in snapshot(self.model.encoder).items():
            self.assertTrue(torch.equal(value, before[name]), f"encoder.{name} changed")

    def test_checkpoint_file_is_rejected(self):
        with self.assertRaises(ValueError):
            build_colorization_model("resnet50", checkpoint="outputs/baseline/best.pth", pretrained=False)

    def test_unknown_encoder_is_rejected(self):
        with self.assertRaises(ValueError):
            build_colorization_model("vgg")


@unittest.skipUnless(CHECKPOINT.is_file(), "outputs/baseline/best.pth not found")
class CheckpointTest(unittest.TestCase):
    def test_encoder_weights_come_from_the_checkpoint(self):
        model = build_colorization_model(checkpoint=CHECKPOINT)
        saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["model_state_dict"]
        self.assertTrue(torch.equal(model.encoder.stem[0].weight, saved["stem.0.weight"]))
        self.assertTrue(torch.equal(model.encoder.layers[3][1].bn2.running_var, saved["layers.3.1.bn2.running_var"]))


if __name__ == "__main__":
    unittest.main()
