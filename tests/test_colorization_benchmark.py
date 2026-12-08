"""Tests for src/evaluation/colorization_benchmark.py and src/visualization/colorization_curves.py.
CPU only, no downloads, a few seconds.

    python -m unittest discover -s tests -p test_colorization_benchmark.py -v
"""
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch import nn

from src.evaluation.colorization_benchmark import MARKER, ZhangColorizer, check_not_evaluated
from src.visualization.colorization_curves import (
    best_row,
    comparison_table,
    find_runs,
    markdown_table,
    plot_training_curves,
)


class FakeZhangNet(nn.Module):
    """Stands in for Zhang's network: records its input, returns a constant raw ab of 55 (= 0.5 scaled)."""

    def forward(self, L_raw):
        self.seen = L_raw
        return torch.full((L_raw.shape[0], 2, *L_raw.shape[2:]), 55.0)


class ZhangWrapperTest(unittest.TestCase):
    def test_scaling_and_sizes(self):
        net = FakeZhangNet()
        wrapper = ZhangColorizer(net)
        L = torch.linspace(-1, 1, 128).view(1, 1, 1, 128).expand(1, 1, 128, 128).contiguous()   # black..white
        ab = wrapper(L)
        self.assertEqual(tuple(net.seen.shape), (1, 1, 256, 256))          # their input size
        self.assertGreaterEqual(net.seen.min().item(), 0.0)                # raw L in 0..100
        self.assertLessEqual(net.seen.max().item(), 100.0)
        self.assertEqual(tuple(ab.shape), (1, 2, 128, 128))                # back to our size
        self.assertTrue(torch.allclose(ab, torch.full_like(ab, 0.5)))      # 55 / 110

    def test_chunks_give_the_same_result(self):
        class PixelNet(nn.Module):   # output depends on each image's own pixels only
            def forward(self, L_raw):
                return torch.cat([L_raw - 50, 50 - L_raw], dim=1)
        L = torch.rand(5, 1, 128, 128) * 2 - 1
        whole = ZhangColorizer(PixelNet(), chunk_size=64)(L)
        chunked = ZhangColorizer(PixelNet(), chunk_size=2)(L)    # 2 + 2 + 1 images
        self.assertTrue(torch.allclose(whole, chunked, atol=1e-6))

    def test_L_conversion(self):
        net = FakeZhangNet()
        ZhangColorizer(net, input_size=128)(torch.zeros(1, 1, 128, 128))   # L = 0 is mid gray
        self.assertTrue(torch.allclose(net.seen, torch.full_like(net.seen, 50.0)))


class TestOnceTest(unittest.TestCase):
    def test_second_evaluation_is_refused(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            checkpoint = tmp / "best.pt"
            check_not_evaluated(checkpoint)                 # first time: fine
            (tmp / MARKER).write_text("{}", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                check_not_evaluated(checkpoint)
            check_not_evaluated(checkpoint, again=True)     # only on purpose
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def fake_run(root: Path, name: str, select_by: str = "val_loss") -> Path:
    """A run folder like the trainer writes: config.yaml + history.csv with 3 epochs."""
    run_dir = root / name
    run_dir.mkdir(parents=True)
    config = {"run_name": name, "run_type": "experiment", "train": {"select_by": select_by},
              "model": {"encoder": "scratch_resnet", "freeze_encoder": True}, "loss": {"name": "l1"}}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [0.3, 0.2, 0.1], "val_loss": [0.30, 0.10, 0.20],
                  "val_psnr": [20.0, 23.0, 22.0], "val_ssim": [0.9, 0.92, 0.91], "val_mae": [0.07, 0.05, 0.06],
                  "val_mae_255": [17.0, 12.0, 15.0], "val_colorfulness_pred": [10.0, 15.0, 20.0],
                  "val_colorfulness_gt": [38.0] * 3, "val_n_images": [899] * 3, "lr": [1e-3] * 3,
                  "epoch_seconds": [20.0] * 3}).to_csv(run_dir / "history.csv", index=False)
    return run_dir


class CurvesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_best_row_uses_the_runs_own_rule(self):
        self.assertEqual(int(best_row(fake_run(self.tmp, "a"))["epoch"]), 2)                      # lowest val_loss
        self.assertEqual(int(best_row(fake_run(self.tmp, "b", "val_psnr"))["epoch"]), 2)          # highest PSNR

    def test_smoke_runs_are_skipped_and_table_has_one_row_per_run(self):
        fake_run(self.tmp, "m2/unet-a")
        fake_run(self.tmp, "m2/unet-a-smoke")
        runs = find_runs(self.tmp)
        self.assertEqual(list(runs), ["m2/unet-a"])
        table = comparison_table(runs)
        row = table[table["run"] == "m2/unet-a"].iloc[0]
        self.assertAlmostEqual(row["psnr"], 23.0)
        self.assertIn("best epoch 2 of 3", row["notes"])
        self.assertIn("| run |", markdown_table(table))

    def test_training_curves_figure_is_written(self):
        run_dir = fake_run(self.tmp, "c")
        path = plot_training_curves(run_dir / "history.csv", self.tmp / "curves.png", title="c")
        self.assertTrue(path.is_file() and path.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
