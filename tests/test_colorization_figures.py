"""Tests for src/visualization/colorization_figures.py with the grayscale STUB. CPU only; fake images.

    python -m unittest discover -s tests -p test_colorization_figures.py -v
"""
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from src.data.color import rgb_to_lab
from src.evaluation.colorization_metrics import update_runs_table
from src.models.colorization_stub import GrayscaleStub
from src.visualization.colorization_figures import (
    best_worst_ids, plot_best_worst, plot_metric_comparison, plot_triplets, run_figures, select_indices,
)
from test_colorization_dataset import make_fixture


def fake_batch(n=10, size=16):
    rgb = torch.rand(n, 3, size, size, generator=torch.Generator().manual_seed(0))
    L, ab = rgb_to_lab(rgb)
    return L, rgb, [f"Some_Bird_{i:04d}_{i}" for i in range(n)]


class FigureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_selection_is_reproducible(self):
        self.assertEqual(select_indices(100, 8, seed=42), select_indices(100, 8, seed=42))
        self.assertNotEqual(select_indices(100, 8, seed=42), select_indices(100, 8, seed=7))
        self.assertEqual(select_indices(3, 8), [0, 1, 2])

    def test_plot_triplets(self):
        L, rgb, ids = fake_batch()
        shown = plot_triplets(L, torch.full_like(rgb, 0.5), rgb, ids, self.tmp / "t.png", n=4, seed=1)
        self.assertEqual(len(shown), 4)
        self.assertEqual(shown, plot_triplets(L, rgb, rgb, ids, self.tmp / "t2.png", n=4, seed=1))
        self.assertTrue((self.tmp / "t.png").stat().st_size > 1000)

    def test_best_worst_selection_and_plot(self):
        results = pd.DataFrame({"id": [f"Bird_{i}_x_1" for i in range(10)], "psnr": [float(i) for i in range(10)],
                                "mae": [float(10 - i) for i in range(10)]})
        best, worst = best_worst_ids(results, k=3)
        self.assertEqual(best, ["Bird_9_x_1", "Bird_8_x_1", "Bird_7_x_1"])
        self.assertEqual(worst, ["Bird_0_x_1", "Bird_1_x_1", "Bird_2_x_1"])
        self.assertEqual(best_worst_ids(results, k=1, metric="mae")[0], ["Bird_9_x_1"])  # lower MAE is better

        def fetch(ids):
            L, rgb, _ = fake_batch(len(ids))
            return L, torch.full_like(rgb, 0.5), rgb

        plot_best_worst(results, fetch, self.tmp / "bw.png", k=3)
        self.assertTrue((self.tmp / "bw.png").is_file())

    def test_metric_comparison_from_csv_and_frame(self):
        path = self.tmp / "runs.csv"
        base = {"psnr": 22.0, "ssim": 0.9, "mae": 0.05, "mae_255": 12.7, "colorfulness_pred": 0.0,
                "colorfulness_gt": 35.0, "n_images": 899}
        update_runs_table(path, "grayscale_baseline", "validation", base)
        update_runs_table(path, "unet_l1", "validation", {**base, "psnr": 23.5, "colorfulness_pred": 12.0})
        update_runs_table(path, "grayscale_baseline", "test", base)
        plot_metric_comparison(path, self.tmp / "cmp.png", split="validation")
        plot_metric_comparison(pd.read_csv(path), self.tmp / "cmp2.png", split="test")
        self.assertTrue((self.tmp / "cmp.png").is_file() and (self.tmp / "cmp2.png").is_file())
        with self.assertRaises(ValueError):
            plot_metric_comparison(pd.DataFrame({"run": ["x"]}), self.tmp / "bad.png")


class RunFiguresTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg, self.sources = make_fixture(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_stub_end_to_end(self):
        result = run_figures(self.cfg, "validation", GrayscaleStub(), "grayscale_stub", n=2, k=2, sources=self.sources)
        out = Path(result["out_dir"])
        for name in ("triplets_validation.png", "best_worst_validation.png", "per_image_validation.csv"):
            self.assertTrue((out / name).is_file(), name)
        self.assertEqual(len(result["shown"]), 2)
        self.assertAlmostEqual(result["summary"]["colorfulness_pred"], 0.0, places=2)


if __name__ == "__main__":
    unittest.main()
