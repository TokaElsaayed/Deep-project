"""Guards against the 22.6% vs 56.04% evaluation bug (docs/PROJECT_NOTES.md, section 3).

Fast tests run on CPU in seconds. The slow test downloads CUB_test and evaluates the
Experiment 9 checkpoint on the full test split. Enable it with RUN_SLOW=1 (GPU recommended):

    RUN_SLOW=1 python -m unittest tests.test_eval_consistency -v
"""
import os
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from src.models.scratch_resnet import ScratchResNet
from src.training.train_scratch_resnet import (
    DEFAULT_CHECKPOINT,
    DEFAULT_SPLITS,
    IMAGE_SIZE,
    build_test_loader,
    evaluate,
    load_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTED_TEST_ACCURACY = 0.5604              # outputs/baseline/README.md
STORED_VALIDATION_ACCURACY = 0.5339265850945495  # inside best.pth, = history.csv epoch 91
TOLERANCE = 0.002                             # 0.2 percentage points


def last_stage_size(model: torch.nn.Module, size: int = IMAGE_SIZE) -> tuple[int, int]:
    shapes = []
    hook = model.layers[-1].register_forward_hook(lambda _m, _i, out: shapes.append(tuple(out.shape[-2:])))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    hook.remove()
    return shapes[0]


class ScratchArchitectureTests(unittest.TestCase):
    def test_default_stem_stride_is_experiment_9(self):
        self.assertEqual(ScratchResNet().stem[0].stride, (2, 2))

    def test_stem_stride_sets_last_stage_resolution(self):
        # 128 / 2 (stem) / 2 / 2 / 2 (stages 2-4) = 8. Stride 1 doubles it: the bug.
        self.assertEqual(last_stage_size(ScratchResNet(stem_stride=2)), (8, 8))
        self.assertEqual(last_stage_size(ScratchResNet(stem_stride=1)), (16, 16))

    def test_invalid_stem_stride_is_rejected(self):
        with self.assertRaises(ValueError):
            ScratchResNet(stem_stride=3)

    def test_tuning_config_keeps_stride_of_recorded_runs(self):
        config = yaml.safe_load((ROOT / "configs/hyperparameter_tuning.yaml").read_text(encoding="utf-8"))
        self.assertEqual(config["fixed"]["stem_stride"], 1)


@unittest.skipUnless(DEFAULT_CHECKPOINT.is_file(), "outputs/baseline/best.pth not present")
class CheckpointLoadingTests(unittest.TestCase):
    def test_experiment_9_checkpoint_loads_with_stride_2(self):
        model, checkpoint = load_checkpoint(DEFAULT_CHECKPOINT, torch.device("cpu"))
        self.assertEqual(model.stem[0].stride, (2, 2))
        self.assertEqual(checkpoint["epoch"], 91)
        self.assertAlmostEqual(float(checkpoint["best_val_accuracy"]), STORED_VALIDATION_ACCURACY, places=12)

    def test_stride_recorded_in_checkpoint_wins(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stride1.pth"
            torch.save(
                {"model_state_dict": ScratchResNet(stem_stride=1).state_dict(), "config": {"stem_stride": 1}},
                path,
            )
            model, _ = load_checkpoint(path, torch.device("cpu"), stem_stride=2)
        self.assertEqual(model.stem[0].stride, (1, 1))


@unittest.skipUnless(os.environ.get("RUN_SLOW") == "1", "slow: set RUN_SLOW=1 (downloads CUB_test)")
@unittest.skipUnless(DEFAULT_CHECKPOINT.is_file(), "outputs/baseline/best.pth not present")
class ReportedAccuracyTests(unittest.TestCase):
    def test_checkpoint_reproduces_reported_test_accuracy(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = load_checkpoint(DEFAULT_CHECKPOINT, device)
        loader, count = build_test_loader(DEFAULT_SPLITS, 128, device)
        _, accuracy = evaluate(model, loader, device, tta=False)
        self.assertEqual(count, 5794)
        self.assertLessEqual(abs(accuracy - REPORTED_TEST_ACCURACY), TOLERANCE,
                             f"test accuracy {accuracy:.4f} vs reported {REPORTED_TEST_ACCURACY}")


if __name__ == "__main__":
    unittest.main()
