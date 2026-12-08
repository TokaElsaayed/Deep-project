"""Tests for the Predictor in src/tasks/colorization.py. CPU only, a few seconds.

    python -m unittest discover -s tests -p test_colorization_predict.py -v
"""
import shutil
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.models.colorization_unet import build_colorization_model
from src.tasks.colorization import ColorizationPredictor


class PredictorTest(unittest.TestCase):
    def test_colorize_any_photo_size(self):
        predictor = ColorizationPredictor(build_colorization_model())
        photo = Image.fromarray((torch.rand(150, 220, 3) * 255).byte().numpy(), "RGB")
        gray, colorized = predictor.colorize(photo)
        self.assertEqual(tuple(gray.shape), (3, 128, 128))
        self.assertEqual(tuple(colorized.shape), (3, 128, 128))
        # The input really is gray: R == G == B up to float rounding in the Lab -> RGB math
        # (measured: at most 4e-5, i.e. 0.01 of one 0-255 level).
        self.assertTrue(torch.allclose(gray[0], gray[1], atol=1e-4))
        self.assertTrue(torch.allclose(gray[1], gray[2], atol=1e-4))
        self.assertTrue(0.0 <= colorized.min() and colorized.max() <= 1.0)

    def test_from_checkpoint_restores_the_weights(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            model = build_colorization_model(freeze_encoder=True)
            config = {"model": {"encoder": "scratch_resnet", "freeze_encoder": True, "decoder_last_channels": 32}}
            torch.save({"model_state_dict": model.state_dict(), "config": config}, tmp / "best.pt")
            restored = ColorizationPredictor.from_checkpoint(tmp / "best.pt").model
            self.assertTrue(torch.equal(restored.decoder.head.weight, model.decoder.head.weight))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
