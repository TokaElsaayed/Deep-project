"""Tests for src/visualization/colorization_eda.py. CPU only, a few seconds; fake images.

    python -m unittest discover -s tests -p test_colorization_eda.py -v
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from src.data.color import rgb_to_lab
from src.data.colorization_dataset import ColorizationDataset
from src.visualization.colorization_eda import AB_LIMIT, ColorStats, colorfulness, run
from test_colorization_dataset import make_fixture


class ColorfulnessTest(unittest.TestCase):
    def test_gray_is_zero(self):
        gray = torch.full((2, 3, 8, 8), 0.4)
        self.assertTrue(torch.allclose(colorfulness(gray), torch.zeros(2), atol=1e-4))

    def test_known_value_for_uniform_red(self):
        # Uniform (255, 0, 0): rg = 255, yb = 127.5, no spread -> M = 0.3 * sqrt(255^2 + 127.5^2).
        red = torch.zeros(1, 3, 4, 4)
        red[:, 0] = 1.0
        expected = 0.3 * (255 ** 2 + 127.5 ** 2) ** 0.5
        self.assertAlmostEqual(colorfulness(red).item(), expected, places=2)

    def test_more_color_scores_higher(self):
        pale = torch.tensor([0.6, 0.5, 0.5]).view(1, 3, 1, 1).expand(1, 3, 4, 4)
        strong = torch.tensor([0.9, 0.2, 0.2]).view(1, 3, 1, 1).expand(1, 3, 4, 4)
        self.assertGreater(colorfulness(strong).item(), colorfulness(pale).item())


class ColorStatsTest(unittest.TestCase):
    def test_gray_pixels_land_in_the_center_bin(self):
        L, ab = rgb_to_lab(torch.full((3, 3, 8, 8), 0.5))
        stats = ColorStats()
        stats.update(L, ab, ["x", "y", "z"])
        grid = stats.ab_grid()
        self.assertEqual(grid.sum(), 3 * 64)
        self.assertEqual(grid[AB_LIMIT, AB_LIMIT], 3 * 64)
        summary = stats.summary()
        self.assertEqual(summary["pixels_chroma_below_pct"]["5"], 100.0)
        self.assertEqual(summary["images"], 3)

    def test_red_has_positive_a(self):
        red = torch.zeros(1, 3, 4, 4)
        red[:, 0] = 1.0
        stats = ColorStats()
        stats.update(*rgb_to_lab(red), ["red"])
        self.assertGreater(stats.rows[0]["mean_a"], 70)   # sRGB red: a ~ +80
        self.assertGreater(stats.rows[0]["mean_chroma"], 90)


class RunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg, self.sources = make_fixture(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_run_writes_every_output_from_train_only(self):
        import src.visualization.colorization_eda as eda

        seen = []
        original = eda.ColorizationDataset

        def spy(split, cfg, **kwargs):
            seen.append(split)
            return original(split, cfg, sources=self.sources, verbose=False, **kwargs)

        eda.ColorizationDataset = spy
        try:
            out = self.tmp / "eda"
            summary = run(self.cfg, out, batch_size=2, workers=0, n_examples=3)
        finally:
            eda.ColorizationDataset = original
        self.assertEqual(seen, ["train"])                    # validation/test never read
        for name in ("ab_histogram.png", "colorfulness.png", "lab_examples.png", "augmentation_examples.png",
                     "per_image_color_stats.csv", "summary.json", "findings.md"):
            self.assertTrue((out / name).is_file(), name)
        train_size = len(ColorizationDataset("train", self.cfg, self.sources, verbose=False))
        self.assertEqual(summary["images"], train_size)
        self.assertEqual(json.loads((out / "summary.json").read_text())["images"], train_size)
        self.assertEqual(len(summary["example_ids"]), 3)


if __name__ == "__main__":
    unittest.main()
