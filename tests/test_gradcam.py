"""Tests for src/visualization/gradcam.py. CPU only, a few seconds, no dataset needed.

    python -m unittest discover -s tests -p "test_gradcam.py" -v
"""
import copy
import unittest

import numpy as np
import torch
from torch import nn

from src.models.scratch_resnet import ResidualBlockV3, ScratchResNet
from src.visualization.gradcam import GradCAM


class PatchDetector(nn.Module):
    """Class 0 = 'bright patch present'. Its conv/ReLU features fire only where the input is bright,
    so a correct Grad-CAM must highlight the patch and nothing else."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 2)
        with torch.no_grad():
            self.features[0].weight.fill_(0.1)
            self.fc.weight.copy_(torch.tensor([[1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]]))
            self.fc.bias.zero_()

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))


class TinyResidual(nn.Module):
    """Small model built from the scratch ResNet's own block, which ends in an in-place ReLU."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8), nn.ReLU(inplace=True))
        self.block = ResidualBlockV3(8, 16, stride=2)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(16, 5)

    def forward(self, x):
        x = self.block(self.stem(x))
        return self.fc(self.dropout(x.mean(dim=(2, 3))))


def patch_image(row: slice, col: slice, size: int = 32) -> torch.Tensor:
    image = torch.zeros(3, size, size)
    image[:, row, col] = 1.0
    return image


class GradCAMOutputTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_heatmap_matches_input_size_and_range(self):
        model = TinyResidual()
        with GradCAM(model, model.block) as cam:
            result = cam(torch.randn(3, 40, 40))
        self.assertEqual(result.heatmap.shape, (40, 40))
        self.assertEqual(result.heatmap.dtype, np.float32)
        self.assertGreaterEqual(result.heatmap.min(), 0.0)
        self.assertLessEqual(result.heatmap.max(), 1.0)
        self.assertEqual(result.raw_map_size, (20, 20))

    def test_default_class_is_the_prediction(self):
        model = TinyResidual()
        image = torch.randn(3, 32, 32)
        with GradCAM(model, model.block) as cam:
            result = cam(image)
            other = cam(image, class_index=(result.predicted_index + 1) % 5)
        model.eval()
        with torch.no_grad():
            expected = int(model(image[None]).argmax())
        self.assertEqual(result.class_index, expected)
        self.assertEqual(result.predicted_index, expected)
        self.assertEqual(other.predicted_index, expected)
        self.assertNotEqual(other.class_index, expected)
        self.assertLessEqual(other.class_probability, result.predicted_probability)

    def test_invalid_inputs_are_rejected(self):
        model = TinyResidual()
        with GradCAM(model, model.block) as cam:
            with self.assertRaises(ValueError):
                cam(torch.randn(2, 3, 16, 16))
            with self.assertRaises(ValueError):
                cam(torch.randn(3, 16, 16), class_index=5)


class GradCAMCorrectnessTests(unittest.TestCase):
    def test_highlights_the_evidence_location(self):
        # Guards against transposed/flipped maps and wrong upsampling.
        model = PatchDetector()
        for row, col in [(slice(0, 8), slice(0, 8)), (slice(20, 30), slice(22, 32))]:
            with GradCAM(model, model.features) as cam:
                result = cam(patch_image(row, col), class_index=0)
            inside = result.heatmap[row, col].mean()
            outside_mask = np.ones_like(result.heatmap, dtype=bool)
            outside_mask[row, col] = False
            peak = np.unravel_index(result.heatmap.argmax(), result.heatmap.shape)
            self.assertGreater(inside, 5 * result.heatmap[outside_mask].mean())
            self.assertTrue(row.start - 1 <= peak[0] < row.stop + 1 and col.start - 1 <= peak[1] < col.stop + 1)

    def test_class_with_negative_evidence_gives_empty_map(self):
        # Class 1 has only negative weights: no region raises its score, so ReLU leaves nothing.
        model = PatchDetector()
        with GradCAM(model, model.features) as cam:
            result = cam(patch_image(slice(0, 8), slice(0, 8)), class_index=1)
        self.assertEqual(float(result.heatmap.max()), 0.0)

    def test_matches_direct_autograd_computation(self):
        torch.manual_seed(1)
        model = TinyResidual().eval()
        image = torch.randn(1, 3, 24, 24)
        with GradCAM(model, model.block) as cam:
            results = [cam(image, class_index=c) for c in range(5)]

        for target, result in enumerate(results):
            stored = {}
            handle = model.block.register_forward_hook(lambda _m, _i, out: stored.setdefault("a", out))
            logits = model(image.clone().requires_grad_(True))
            handle.remove()
            grad = torch.autograd.grad(logits[0, target], stored["a"])[0][0]
            reference = torch.relu((grad.mean(dim=(1, 2))[:, None, None] * stored["a"][0]).sum(0)).detach()
            reference = nn.functional.interpolate(reference[None, None], size=(24, 24), mode="bilinear", align_corners=False)[0, 0]
            reference = (reference / reference.max() if reference.max() > 0 else reference).numpy()
            np.testing.assert_allclose(result.heatmap, reference, atol=1e-5, err_msg=f"class {target}")

    def test_in_place_relu_does_not_change_the_map(self):
        torch.manual_seed(2)
        model = TinyResidual()
        no_inplace = copy.deepcopy(model)
        for module in no_inplace.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False
        image = torch.randn(3, 32, 32)
        with GradCAM(model, model.block) as a, GradCAM(no_inplace, no_inplace.block) as b:
            np.testing.assert_allclose(a(image, 2).heatmap, b(image, 2).heatmap, atol=1e-6)

    def test_frozen_weights_still_produce_a_map(self):
        # Like EfficientNet-B3 after feature extraction: every weight has requires_grad=False.
        model = PatchDetector()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        with GradCAM(model, model.features) as cam:
            result = cam(patch_image(slice(0, 8), slice(0, 8)), class_index=0)
        self.assertEqual(float(result.heatmap.max()), 1.0)


class GradCAMSideEffectTests(unittest.TestCase):
    def test_eval_mode_during_call_and_mode_restored(self):
        torch.manual_seed(4)
        model = TinyResidual().train()
        image = torch.randn(3, 32, 32)
        with GradCAM(model, model.block) as cam:
            first, second = cam(image), cam(image)   # dropout/BatchNorm off -> deterministic
        np.testing.assert_array_equal(first.heatmap, second.heatmap)
        self.assertTrue(model.training)

    def test_hooks_removed_and_no_gradients_left(self):
        model = TinyResidual()
        cam = GradCAM(model, model.block)
        cam(torch.randn(3, 16, 16))
        cam.close()
        self.assertEqual(len(model.block._forward_hooks), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        with self.assertRaises(RuntimeError):
            cam(torch.randn(3, 16, 16))

    def test_unused_target_layer_is_reported(self):
        model = TinyResidual()
        with GradCAM(model, nn.Conv2d(1, 1, 1)) as cam:
            with self.assertRaises(RuntimeError):
                cam(torch.randn(3, 16, 16))


class ScratchResNetGradCAMTests(unittest.TestCase):
    def test_scratch_resnet_last_stage_is_8x8_at_128px(self):
        torch.manual_seed(5)
        model = ScratchResNet()   # random weights; checks wiring only
        with GradCAM(model, model.layers[-1]) as cam:
            result = cam(torch.randn(3, 128, 128))
        self.assertEqual(result.raw_map_size, (8, 8))
        self.assertEqual(result.heatmap.shape, (128, 128))


if __name__ == "__main__":
    unittest.main()
