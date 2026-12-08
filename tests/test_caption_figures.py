"""Tests for the captioning runs table and comparison chart (no images, no download).

    python -m unittest tests.test_caption_figures -v
"""
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.evaluation.caption_metrics import METRIC_KEYS, RUNS_COLUMNS, update_runs_table
from src.visualization.caption_figures import plot_comparison


class RunsTableTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.csv = self.folder / "runs.csv"

    def tearDown(self):
        shutil.rmtree(self.folder)

    def scores(self, value):
        return {**{k: value for k in METRIC_KEYS}, "cider": value * 3, "n_images": 10}

    def test_insert_then_replace_same_run_and_split(self):
        update_runs_table(self.csv, "a", "validation", self.scores(0.1), {"unique_ratio": 0.5, "avg_length": 9})
        update_runs_table(self.csv, "b", "validation", self.scores(0.2))
        table = update_runs_table(self.csv, "a", "validation", self.scores(0.3))
        self.assertEqual(list(table.columns), RUNS_COLUMNS)
        self.assertEqual(len(table), 2)
        self.assertAlmostEqual(table.set_index("run").loc["a", "bleu4"], 0.3)

    def test_comparison_chart(self):
        for k, run in enumerate(["baseline/constant", "baseline/human", "caption/m4/lstm"]):
            update_runs_table(self.csv, run, "validation", self.scores(0.1 * (k + 1)))
        path = plot_comparison(self.csv, "validation", self.folder / "comparison.png")
        self.assertTrue(path.is_file() and path.stat().st_size > 1000)
        with self.assertRaises(ValueError):
            plot_comparison(self.csv, "test", self.folder / "none.png")


if __name__ == "__main__":
    unittest.main()
