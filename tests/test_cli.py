"""Tests for src/cli.py, the classification task and prediction. CPU, no dataset download.

    python -m unittest discover -s tests -p "test_cli.py" -v
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.cli import build_parser, load_config, main
from src.data.smoke import make_smoke_splits
from src.evaluation.predict import Predictor
from src.models.registry import class_names, load_classifier
from src.tasks import get_task
from src.tasks.classification import Settings

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [ROOT / f"configs/cls_{m}.yaml" for m in ("scratch_resnet", "efficientnet_b3", "resnet50")]


class ParserAndConfigTests(unittest.TestCase):
    def test_all_commands_parse(self):
        parser = build_parser()
        args = parser.parse_args(["train", "--config", "c.yaml", "--epochs", "3", "--smoke", "--tracker", "mlflow"])
        self.assertEqual((args.command, args.epochs, args.smoke, args.tracker), ("train", 3, True, "mlflow"))
        args = parser.parse_args(["predict", "--config", "c.yaml", "--image", "b.jpg", "--top-k", "3"])
        self.assertEqual((args.image, args.top_k), (Path("b.jpg"), 3))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parser.parse_args(["evaluate", "--config", "c.yaml", "--tracker", "tensorboard"])

    def test_configs_point_to_committed_checkpoints_and_safe_output_dirs(self):
        for path in CONFIGS:
            config = load_config(path)
            self.assertEqual(config["task"], "classification")
            self.assertTrue((ROOT / config["checkpoint"]).is_file(), config["checkpoint"])
            self.assertTrue(config["output_dir"].startswith("outputs/cli_runs/"), path.name)

    def test_unknown_task_is_rejected(self):
        with self.assertRaises(ValueError):
            get_task("captioning")

    def test_settings_resolve_paths_and_smoke_folder(self):
        config = load_config(CONFIGS[1])
        options = build_parser().parse_args(["evaluate", "--config", str(CONFIGS[1]), "--smoke",
                                             "--root", "/drive/project"])
        settings = Settings.from_config(config, options)
        self.assertEqual(settings.checkpoint, Path("/drive/project") / config["checkpoint"])
        self.assertEqual(settings.output_dir, Path("/drive/project/outputs/cli_runs/efficientnet_b3/smoke"))
        self.assertEqual(settings.tracker_backend, "none")


class SmokeSplitTests(unittest.TestCase):
    def test_subset_keeps_columns_and_partitions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = make_smoke_splits(ROOT / "outputs/eda/splits.csv", Path(folder) / "s.csv")
            subset, full = pd.read_csv(path), pd.read_csv(ROOT / "outputs/eda/splits.csv")
        self.assertEqual(list(subset.columns), list(full.columns))
        self.assertEqual(subset["partition"].value_counts().to_dict(), {"train": 64, "validation": 32, "test": 32})
        self.assertTrue(set(subset["id"]) <= set(full["id"]))


class PredictTests(unittest.TestCase):
    image = Image.fromarray(np.random.default_rng(1).integers(0, 256, (200, 260, 3), dtype=np.uint8))

    def test_class_names(self):
        names = class_names()
        self.assertEqual((len(names), names[0]), (200, "Black footed Albatross"))

    def test_predictor_returns_sorted_top_k(self):
        classifier = load_classifier("scratch_resnet", None, torch.device("cpu"), random_weights=True)
        predictions = Predictor(classifier, class_names()).predict(self.image, top_k=5)
        self.assertEqual([p.rank for p in predictions], [1, 2, 3, 4, 5])
        probabilities = [p.probability for p in predictions]
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))
        with torch.no_grad():
            expected = int(classifier.model(classifier.preprocess(self.image)[None]).argmax())
        self.assertEqual(predictions[0].class_index, expected)

    def test_cli_predict_smoke_prints_json(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(["predict", "--config", str(CONFIGS[0]), "--smoke", "--json", "--top-k", "3", "--device", "cpu"])
        result = json.loads(output.getvalue())
        self.assertTrue(result["smoke"])
        self.assertEqual(len(result["predictions"]), 3)

    def test_real_checkpoint_predict(self):
        classifier = load_classifier("scratch_resnet", ROOT / "outputs/baseline/best.pth", torch.device("cpu"))
        predictions = Predictor(classifier, class_names()).predict(self.image, top_k=1)
        self.assertEqual(len(predictions), 1)
        self.assertGreater(predictions[0].probability, 0.0)


if __name__ == "__main__":
    unittest.main()
