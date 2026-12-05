"""Tests for src/evaluation/colorization_metrics.py and the grayscale stub. CPU only, a few seconds.

    python -m unittest discover -s tests -p test_colorization_metrics.py -v
"""
import importlib.util
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from src.data.colorization_dataset import ColorizationDataset, make_loader
from src.evaluation.colorization_metrics import (
    ALL_KEYS, METRIC_KEYS, MetricAccumulator, evaluate, evaluate_model, grayscale_baseline, update_runs_table,
)
from src.models.colorization_stub import GrayscaleStub
from test_colorization_dataset import make_fixture

HAS_SKIMAGE = importlib.util.find_spec("skimage") is not None


def images(batch=3, size=32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(batch, 3, size, size, generator=generator)


class EvaluateTest(unittest.TestCase):
    def test_identical_images(self):
        x = images()
        scores = evaluate(x, x.clone())
        for key in METRIC_KEYS:
            self.assertIn(key, scores)
        self.assertEqual(scores["mae"], 0.0)
        self.assertAlmostEqual(scores["psnr"], 100.0, places=4)   # MSE floor 1e-10 -> 100 dB
        self.assertAlmostEqual(scores["ssim"], 1.0, places=4)
        self.assertEqual(scores["n_images"], 3)
        self.assertEqual(set(scores["per_image"]), {"id", *ALL_KEYS})
        self.assertEqual(len(scores["per_image"]["psnr"]), 3)

    def test_constant_offset_has_exact_psnr_and_mae(self):
        target = torch.full((2, 3, 16, 16), 0.5)
        scores = evaluate(target + 0.1, target)        # MSE = 0.01 -> PSNR = 20 dB exactly
        self.assertAlmostEqual(scores["psnr"], 20.0, places=4)
        self.assertAlmostEqual(scores["mae"], 0.1, places=5)
        self.assertAlmostEqual(scores["mae_255"], 25.5, places=3)

    def test_gaussian_noise_gives_expected_psnr(self):
        target = torch.full((4, 3, 64, 64), 0.5)
        noise = torch.randn(target.shape, generator=torch.Generator().manual_seed(1)) * 0.05
        scores = evaluate((target + noise).clamp(0, 1), target)
        self.assertAlmostEqual(scores["psnr"], 10 * math.log10(1 / 0.05 ** 2), delta=0.1)   # 26.02 dB

    def test_average_per_image_then_over_dataset(self):
        target = torch.full((2, 3, 8, 8), 0.5)
        pred = target.clone()
        pred[1] += 0.1                                   # image 0: 100 dB, image 1: 20 dB
        self.assertAlmostEqual(evaluate(pred, target)["psnr"], 60.0, places=3)

    def test_accumulator_equals_one_shot(self):
        pred, target = images(6, seed=1), images(6, seed=2)
        accumulator = MetricAccumulator()
        accumulator.update(pred[:4], target[:4], [f"i{k}" for k in range(4)])
        accumulator.update(pred[4:], target[4:], ["i4", "i5"])
        a, b = accumulator.result(), evaluate(pred, target)
        for key in ALL_KEYS:
            self.assertAlmostEqual(a[key], b[key], places=5)
        self.assertEqual(list(accumulator.frame()["id"]), [f"i{k}" for k in range(6)])

    def test_gray_prediction_has_zero_colorfulness(self):
        gray = torch.full((2, 3, 8, 8), 0.4)
        scores = evaluate(gray, images(2, size=8))
        self.assertAlmostEqual(scores["colorfulness_pred"], 0.0, places=3)
        self.assertGreater(scores["colorfulness_gt"], 10)

    def test_blur_lowers_ssim(self):
        x = images(2, 64)
        blurred = torch.nn.functional.avg_pool2d(x, 5, stride=1, padding=2)
        self.assertLess(evaluate(blurred, x)["ssim"], 0.9)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            evaluate(images(2), images(3))
        with self.assertRaises(ValueError):
            evaluate(images(2) * 255, images(2) * 255)     # not in [0, 1]

    @unittest.skipUnless(HAS_SKIMAGE, "scikit-image not installed")
    def test_ssim_agrees_with_scikit_image(self):
        from skimage.metrics import structural_similarity

        x = images(2, 64, seed=3)
        y = (x + 0.1 * images(2, 64, seed=4)).clamp(0, 1)
        ours = evaluate(y, x)["per_image"]["ssim"]
        for i in range(2):
            ref = structural_similarity(y[i].permute(1, 2, 0).numpy(), x[i].permute(1, 2, 0).numpy(), channel_axis=-1,
                                        data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
            self.assertAlmostEqual(ours[i], ref, delta=0.02)   # border handling differs slightly


class StubTest(unittest.TestCase):
    def test_stub_follows_the_model_interface(self):
        L = torch.rand(2, 1, 16, 16) * 2 - 1
        ab = GrayscaleStub()(L)
        self.assertEqual(tuple(ab.shape), (2, 2, 16, 16))
        self.assertEqual(ab.abs().max().item(), 0.0)
        with self.assertRaises(ValueError):
            GrayscaleStub()(torch.rand(2, 3, 16, 16))


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg, self.sources = make_fixture(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_perfect_model_scores_perfectly(self):
        dataset = ColorizationDataset("validation", self.cfg, self.sources, verbose=False)
        answers = {item["id"]: item["ab"] for item in (dataset[i] for i in range(len(dataset)))}
        loader = make_loader("validation", self.cfg, dataset=dataset, shuffle=False)
        order = iter(dataset.ids)

        def oracle(L):   # returns the true ab, in loader order
            return torch.stack([answers[next(order)] for _ in range(L.shape[0])])

        summary, frame = evaluate_model(oracle, loader)
        self.assertAlmostEqual(summary["psnr"], 100.0, places=3)
        self.assertEqual(list(frame["id"]), dataset.ids)

    def test_grayscale_baseline_and_runs_table(self):
        summary, frame = grayscale_baseline("validation", self.cfg, sources=self.sources)
        self.assertEqual(summary["n_images"], 3)
        self.assertTrue(10 < summary["psnr"] < 100)
        self.assertAlmostEqual(summary["colorfulness_pred"], 0.0, places=2)
        self.assertEqual(len(frame), 3)
        path = self.tmp / "runs.csv"
        update_runs_table(path, "grayscale_baseline", "validation", summary)
        update_runs_table(path, "grayscale_baseline", "validation", summary)       # replaced, not duplicated
        update_runs_table(path, "unet_l1", "validation", {**summary, "psnr": 25.0}, notes="example")
        table = pd.read_csv(path)
        self.assertEqual(len(table), 2)
        self.assertEqual(set(table["run"]), {"grayscale_baseline", "unet_l1"})
        json.dumps({k: v for k, v in summary.items()})                            # JSON-serializable


if __name__ == "__main__":
    unittest.main()
