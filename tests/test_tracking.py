"""Tests for src/tracking (no torch needed).

    python -m unittest discover -s tests -p "test_tracking.py" -v
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from src.tracking import MemoryTracker, NoOpTracker, flatten, get_tracker, numeric_metrics
from src.tracking.backfill import collect_runs, log_runs

ROOT = Path(__file__).resolve().parents[1]


class HelperTests(unittest.TestCase):
    def test_flatten_nests_and_stringifies(self):
        flat = flatten({"train": {"lr": 0.1, "stages": ["a", "b"]}, "seed": 42, "path": Path("x")})
        self.assertEqual(flat, {"train.lr": 0.1, "train.stages": "['a', 'b']", "seed": 42, "path": "x"})

    def test_numeric_metrics_drops_non_numbers(self):
        clean = numeric_metrics({"acc": 0.5, "n": 3, "note": "x", "flag": True, "nan": float("nan"), "none": None})
        self.assertEqual(clean, {"acc": 0.5, "n": 3.0})


class TrackerTests(unittest.TestCase):
    def test_memory_tracker_records_a_run(self):
        tracker = MemoryTracker()
        with tracker.run("r1", {"origin": "live"}):
            tracker.log_params({"a": {"b": 1}})
            tracker.log_metrics({"loss": 1.0}, step=1)
            tracker.log_artifact(Path("f.png"))
        run = tracker.runs[0]
        self.assertEqual((run["name"], run["status"], run["params"]), ("r1", "FINISHED", {"a.b": 1}))
        self.assertEqual(run["metrics"], [(1, {"loss": 1.0})])

    def test_failed_run_is_marked_and_error_propagates(self):
        tracker = MemoryTracker()
        with self.assertRaises(ZeroDivisionError):
            with tracker.run("r"):
                1 / 0
        self.assertEqual(tracker.runs[0]["status"], "FAILED")

    def test_factory(self):
        self.assertIsInstance(get_tracker("none"), NoOpTracker)
        with self.assertRaises(ValueError):
            get_tracker("tensorboard")

    @unittest.skipUnless(importlib.util.find_spec("mlflow"), "mlflow not installed")
    def test_mlflow_backend_round_trip(self):
        import shutil
        import mlflow
        folder = Path(tempfile.mkdtemp())
        try:
            artifact = folder / "curve.txt"
            artifact.write_text("x")
            tracker = get_tracker("mlflow", "unit-test", root=folder)      # default store: <root>/mlflow.db
            with tracker.run("r", {"origin": "test"}):
                tracker.log_params({"lr": 0.1})
                tracker.log_metrics({"acc": 0.5}, step=1)
                tracker.log_metrics({"acc": 0.7}, step=2)
                tracker.log_artifact(artifact)
            self.assertTrue((folder / "mlflow.db").is_file())
            runs = mlflow.search_runs(experiment_names=["unit-test"])
            self.assertEqual(len(runs), 1)
            self.assertAlmostEqual(float(runs["metrics.acc"].iloc[0]), 0.7)
            self.assertEqual(runs["params.lr"].iloc[0], "0.1")
            self.assertTrue(list((folder / "mlartifacts").rglob("curve.txt")))
        finally:
            shutil.rmtree(folder, ignore_errors=True)   # Windows may still hold the SQLite file


class BackfillTests(unittest.TestCase):
    """Backfilled numbers must equal the reported ones (they are read from the committed files)."""

    @classmethod
    def setUpClass(cls):
        cls.runs = {run.name: run for run in collect_runs(ROOT)}

    def test_reported_numbers(self):
        expected = {
            "basic_cnn": (0.1001, 0.1001),
            "scratch_resnet_experiment9": (0.5339, 0.5604),
            "efficientnet_b3_feature_extraction": (0.6930, 0.7031),
            "resnet50_fine_tuning": (0.6429, 0.6629),
            "tuning_final_optuna": (0.5395, 0.5770),
        }
        for name, (val, test) in expected.items():
            self.assertAlmostEqual(self.runs[name].final["best_val_accuracy"], val, places=4, msg=name)
            self.assertAlmostEqual(self.runs[name].final["test_accuracy"], test, places=4, msg=name)

    def test_only_selected_transfer_stages_have_test_metrics(self):
        self.assertNotIn("test_accuracy", self.runs["efficientnet_b3_fine_tuning"].final)
        self.assertNotIn("test_accuracy", self.runs["resnet50_feature_extraction"].final)

    def test_every_run_is_tagged_backfilled_with_a_source(self):
        for run in self.runs.values():
            self.assertEqual(run.tags["origin"], "backfilled")
            self.assertTrue(run.tags["source"])

    def test_histories_and_logging(self):
        self.assertEqual(len(self.runs["scratch_resnet_experiment9"].history), 100)
        tracker = MemoryTracker()
        log_runs(tracker, list(self.runs.values()))
        self.assertEqual(len(tracker.runs), len(self.runs))
        self.assertTrue(all(run["status"] == "FINISHED" for run in tracker.runs))


if __name__ == "__main__":
    unittest.main()
