"""Tests for src/data/color.py. CPU only, a few seconds, no dataset needed.

    python -m unittest discover -s tests -p test_color.py -v
"""
import importlib.util
import unittest

import torch

from src.data import color
from src.data.color import AB_SCALE, BACKEND, L_CENTER, L_HALF_RANGE, l_to_gray_rgb, lab_to_rgb, rgb_to_lab

HAS_KORNIA = importlib.util.find_spec("kornia") is not None
HAS_SKIMAGE = importlib.util.find_spec("skimage") is not None
BACKENDS = [name for name, ok in (("kornia", HAS_KORNIA), ("skimage", HAS_SKIMAGE)) if ok]


def random_images(batch=4, size=32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(batch, 3, size, size, generator=generator)


class ConstantsTest(unittest.TestCase):
    def test_scaling_constants(self):
        self.assertEqual((L_CENTER, L_HALF_RANGE, AB_SCALE), (50.0, 50.0, 110.0))
        self.assertIn(BACKEND, ("kornia", "skimage"))


class ConversionTest(unittest.TestCase):
    def test_round_trip_error_below_1e_2(self):
        rgb = random_images()
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                L, ab = rgb_to_lab(rgb, backend=backend)
                back = lab_to_rgb(L, ab, backend=backend)
                self.assertLess((back - rgb).abs().max().item(), 1e-2)

    def test_round_trip_on_saturated_corners(self):
        # The 8 corners of the RGB cube are the hardest colors (largest |a|, |b|).
        corners = torch.tensor([[r, g, b] for r in (0, 1) for g in (0, 1) for b in (0, 1)], dtype=torch.float32)
        rgb = corners.view(8, 3, 1, 1).expand(8, 3, 4, 4).contiguous()
        L, ab = rgb_to_lab(rgb)
        self.assertLessEqual(ab.abs().max().item(), 1.0)
        self.assertGreater(ab.abs().max().item(), 0.9)  # blue reaches b = -108 -> -0.98
        self.assertLess((lab_to_rgb(L, ab) - rgb).abs().max().item(), 1e-2)

    def test_shapes_and_ranges(self):
        rgb = random_images(batch=2, size=16)
        L, ab = rgb_to_lab(rgb)
        self.assertEqual(tuple(L.shape), (2, 1, 16, 16))
        self.assertEqual(tuple(ab.shape), (2, 2, 16, 16))
        for tensor in (L, ab):
            self.assertGreaterEqual(tensor.min().item(), -1.0)
            self.assertLessEqual(tensor.max().item(), 1.0)
            self.assertEqual(tensor.dtype, torch.float32)

    def test_unbatched_input(self):
        L, ab = rgb_to_lab(random_images(batch=1)[0])
        self.assertEqual(tuple(L.shape), (1, 32, 32))
        self.assertEqual(tuple(ab.shape), (2, 32, 32))
        self.assertEqual(tuple(lab_to_rgb(L, ab).shape), (3, 32, 32))

    def test_known_values(self):
        black, white = torch.zeros(3, 2, 2), torch.ones(3, 2, 2)
        L, ab = rgb_to_lab(black)
        self.assertAlmostEqual(L.mean().item(), -1.0, places=3)   # L = 0
        L, ab = rgb_to_lab(white)
        self.assertAlmostEqual(L.mean().item(), 1.0, places=3)    # L = 100
        self.assertLess(ab.abs().max().item(), 1e-3)              # neutral: a = b = 0
        gray = torch.full((3, 2, 2), 0.5)
        self.assertLess(rgb_to_lab(gray)[1].abs().max().item(), 1e-3)

    def test_lab_to_rgb_clips_out_of_range_input(self):
        L = torch.full((1, 1, 4, 4), 1.5)
        ab = torch.full((1, 2, 4, 4), 3.0)
        rgb = lab_to_rgb(L, ab)
        self.assertGreaterEqual(rgb.min().item(), 0.0)
        self.assertLessEqual(rgb.max().item(), 1.0)
        self.assertFalse(torch.isnan(rgb).any())

    def test_half_precision_input(self):
        rgb = random_images(batch=2, size=8)
        L, ab = rgb_to_lab(rgb.half())
        self.assertEqual(L.dtype, torch.float32)
        self.assertLess((lab_to_rgb(L.half(), ab.half()) - rgb).abs().max().item(), 2e-2)

    def test_gray_rgb_has_equal_channels_and_same_lightness(self):
        L, _ = rgb_to_lab(random_images(batch=2, size=8))
        gray = l_to_gray_rgb(L)
        self.assertEqual(tuple(gray.shape), (2, 3, 8, 8))
        self.assertLess((gray[:, 0] - gray[:, 1]).abs().max().item(), 1e-4)
        self.assertLess((gray[:, 1] - gray[:, 2]).abs().max().item(), 1e-4)
        self.assertLess((rgb_to_lab(gray)[0] - L).abs().max().item(), 1e-2)
        self.assertEqual(tuple(l_to_gray_rgb(L[0]).shape), (3, 8, 8))

    def test_shape_errors(self):
        with self.assertRaises(ValueError):
            rgb_to_lab(torch.rand(1, 32, 32))
        with self.assertRaises(ValueError):
            lab_to_rgb(torch.rand(1, 1, 8, 8), torch.rand(1, 2, 4, 4))

    @unittest.skipUnless(HAS_KORNIA, "kornia not installed")
    def test_gradients_flow_through_lab_to_rgb(self):
        # Lets Member 2 put a loss on RGB if wanted.
        L, ab = rgb_to_lab(random_images(batch=1, size=8))
        ab = (ab * 0.5).requires_grad_(True)
        lab_to_rgb(L, ab, backend="kornia").sum().backward()
        self.assertTrue(torch.isfinite(ab.grad).all())


@unittest.skipUnless(HAS_KORNIA and HAS_SKIMAGE, "needs both kornia and scikit-image")
class BackendAgreementTest(unittest.TestCase):
    def test_kornia_and_skimage_agree(self):
        rgb = random_images()
        Lk, abk = rgb_to_lab(rgb, backend="kornia")
        Ls, abs_ = rgb_to_lab(rgb, backend="skimage")
        # 1e-2 in scaled units = 0.5 L units / 1.1 ab units, far below a visible difference.
        self.assertLess((Lk - Ls).abs().max().item(), 1e-2)
        self.assertLess((abk - abs_).abs().max().item(), 1e-2)
        self.assertLess((lab_to_rgb(Lk, abk, "kornia") - lab_to_rgb(Lk, abk, "skimage")).abs().max().item(), 1e-2)


class BackendSelectionTest(unittest.TestCase):
    def test_unknown_backend(self):
        with self.assertRaises(ValueError):
            rgb_to_lab(random_images(batch=1, size=4), backend="opencv")

    @unittest.skipIf(HAS_KORNIA, "only meaningful without kornia")
    def test_kornia_missing_message(self):
        with self.assertRaises(ImportError):
            color._resolve("kornia")


if __name__ == "__main__":
    unittest.main()
