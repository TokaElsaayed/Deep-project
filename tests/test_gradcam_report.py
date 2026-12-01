"""Tests for the Grad-CAM adapters, example selection and report pipeline. CPU, no dataset or checkpoints.

    python -m unittest discover -s tests -p "test_gradcam_report.py" -v
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T

from src.visualization.gradcam import GradCAM
from src.visualization.gradcam_report import (
    finalize_selection,
    load_predictions,
    main,
    merge_predictions,
    select_examples,
)
from src.visualization.gradcam_targets import load_target


def frame(ids, truth, predicted):
    return pd.DataFrame({"sample_id": ids, "true_label": truth, "predicted_label": predicted})


class PredictionTests(unittest.TestCase):
    def test_scratch_csv_column_names_are_normalized(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "p.csv"
            pd.DataFrame({"image_id": [0, 1], "true_label": [3, 4], "true_class": ["a", "b"],
                          "predicted_label": [3, 5], "confidence": [0.9, 0.2]}).to_csv(path, index=False)
            loaded = load_predictions(path)
        self.assertEqual(list(loaded.columns), ["sample_id", "true_label", "predicted_label"])

    def test_merge_requires_same_images_and_labels(self):
        a = frame([0, 1, 2], [5, 6, 7], [5, 6, 0])
        merged = merge_predictions({"m1": a, "m2": frame([2, 1, 0], [7, 6, 5], [7, 1, 5])})
        self.assertEqual(list(merged["pred_m2"]), [5, 1, 7])
        with self.assertRaises(ValueError):
            merge_predictions({"m1": a, "m2": frame([0, 1, 3], [5, 6, 7], [5, 6, 7])})
        with self.assertRaises(ValueError):
            merge_predictions({"m1": a, "m2": frame([0, 1, 2], [5, 6, 8], [5, 6, 7])})


class SelectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        truth = rng.integers(0, 10, 400)
        self.merged = pd.DataFrame({
            "sample_id": np.arange(400),
            "true_label": truth,
            "pred_a": np.where(rng.random(400) < 0.5, truth, (truth + 1) % 10),
            "pred_b": np.where(rng.random(400) < 0.7, truth, (truth + 2) % 10),
        })
        # make 3 -> 8 the clear top confusion of model b
        self.merged.loc[:29, "true_label"] = 3
        self.merged.loc[:29, "pred_b"] = 8

    def select(self, seed=1):
        return select_examples(self.merged, ["a", "b"], ["a", "b"], "b", per_model=4, side_by_side=2,
                               confused_pairs=2, oversample=3, seed=seed)

    def test_selection_is_reproducible(self):
        pd.testing.assert_frame_equal(self.select(1), self.select(1))
        self.assertFalse(self.select(1).equals(self.select(2)))

    def test_groups_contain_what_they_claim(self):
        rows = self.select().merge(self.merged, on="sample_id")
        for model in ("a", "b"):
            grid = rows[rows["figure"] == f"grid_{model}"]
            ok = grid[f"pred_{model}"] == grid["true_label"]
            self.assertTrue(ok[grid["group"] == "correct"].all())
            self.assertFalse(ok[grid["group"] == "wrong"].any())
            self.assertEqual(len(grid[grid["group"] == "correct"]), 4 * 3)
        side = rows[rows["figure"] == "side_by_side"]
        a_ok, b_ok = side["pred_a"] == side["true_label"], side["pred_b"] == side["true_label"]
        self.assertTrue((~a_ok & b_ok)[side["group"] == "only_second_correct"].all())
        self.assertTrue((a_ok & ~b_ok)[side["group"] == "only_first_correct"].all())

    def test_most_confused_pair_is_found(self):
        pairs = self.select().merge(self.merged, on="sample_id")
        pairs = pairs[pairs["figure"] == "confused_pairs"]
        first = pairs[pairs["group"] == "pair1"]
        self.assertEqual((int(first["pair_true"].iloc[0]), int(first["pair_pred"].iloc[0])), (3, 8))
        confused, reference = first[first["role"] == "confused"], first[first["role"] == "reference"]
        self.assertTrue(((confused["true_label"] == 3) & (confused["pred_b"] == 8)).all())
        self.assertTrue(((reference["true_label"] == 8) & (reference["pred_b"] == 8)).all())

    def test_mismatching_candidates_are_skipped(self):
        selection = self.select()
        slot = selection[(selection["figure"] == "grid_a") & (selection["group"] == "correct")].sort_values("rank")
        bad = int(slot.iloc[0]["sample_id"])
        live_ok = {(m, int(i)): not (m == "a" and i == bad) for m in ("a", "b") for i in selection["sample_id"]}
        final = finalize_selection(selection, live_ok, ["a", "b"], "b")
        slot = final[(final["figure"] == "grid_a") & (final["group"] == "correct")].sort_values("rank")
        self.assertFalse(slot.iloc[0]["used"])
        self.assertTrue(slot.iloc[0]["status"].startswith("skipped"))
        self.assertEqual(int(slot["used"].sum()), 4)
        self.assertTrue(final[(final["figure"] == "side_by_side") & (final["sample_id"] == bad)]["used"].eq(False).all())


class TargetTests(unittest.TestCase):
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (210, 330, 3), dtype=np.uint8))

    def check(self, name, input_size, map_size, layer_name):
        target = load_target(name, None, torch.device("cpu"), random_weights=True)
        self.assertEqual(target.layer_name, layer_name)
        tensor = target.preprocess(self.image)
        self.assertEqual(tuple(tensor.shape), (3, input_size, input_size))
        with GradCAM(target.model, target.target_layer) as cam:
            result = cam(tensor)
        self.assertEqual(result.raw_map_size, map_size)
        self.assertEqual(result.heatmap.shape, (input_size, input_size))
        return target, tensor

    def test_scratch_resnet(self):
        target, tensor = self.check("scratch_resnet", 128, (8, 8), "layers[-1]")
        expected = np.asarray(T.CenterCrop(128)(T.CenterCrop(144)(T.Resize(144)(self.image)))) / 255
        np.testing.assert_allclose(target.display(tensor), expected, atol=1e-5)   # display == what the model saw

    def test_efficientnet_b3(self):
        self.check("efficientnet_b3", 300, (10, 10), "features[-1]")

    def test_resnet50(self):
        self.check("resnet50", 224, (7, 7), "layer4")

    def test_missing_checkpoint_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            load_target("resnet50", Path("does/not/exist.pth"), torch.device("cpu"))

    def test_lfs_pointer_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            pointer = Path(folder) / "best_checkpoint.pth"
            pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 44566819\n")
            with self.assertRaisesRegex(FileNotFoundError, "git lfs pull"):
                load_target("efficientnet_b3", pointer, torch.device("cpu"))


class SmokeRunTests(unittest.TestCase):
    def test_smoke_run_writes_report(self):
        with tempfile.TemporaryDirectory() as folder:
            main(["--smoke", "--models", "scratch_resnet", "--output-dir", folder, "--device", "cpu"])
            out = Path(folder) / "smoke"
            self.assertTrue((out / "gradcam_scratch_resnet.png").is_file())
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["models"]["scratch_resnet"]["feature_map_size"], [8, 8])
            self.assertEqual(summary["models"]["scratch_resnet"]["live_check"]["mismatched"], 0)
            self.assertTrue(pd.read_csv(out / "selection.csv")["used"].any())


if __name__ == "__main__":
    unittest.main()
