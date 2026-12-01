"""Tests for the benchmark's scoring and linear-probe logic (no torch / CLIP download needed).

    python -m unittest discover -s tests -p "test_benchmark.py" -v
"""
import unittest

import numpy as np

from src.evaluation.benchmark import l2_normalize, linear_probe, scores, zero_shot_predict


class ZeroShotTests(unittest.TestCase):
    def test_picks_the_most_similar_class_text(self):
        texts = np.eye(3) * 5.0                      # scale must not matter (cosine similarity)
        images = np.array([[0.9, 0.1, 0.0], [0.0, 0.2, 2.0], [0.1, 3.0, 0.1]])
        np.testing.assert_array_equal(zero_shot_predict(images, texts), [0, 2, 1])

    def test_l2_normalize(self):
        np.testing.assert_allclose(np.linalg.norm(l2_normalize(np.array([[3.0, 4.0], [0.0, 2.0]])), axis=1), [1, 1])


class LinearProbeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        centers = rng.normal(size=(4, 16)) * 3
        def sample(n):
            y = rng.integers(0, 4, n)
            return centers[y] + rng.normal(size=(n, 16)), y
        self.train, self.val, self.test = sample(200), sample(80), sample(80)

    def test_probe_learns_separable_classes_and_selects_c_on_validation(self):
        model, best_c, validation = linear_probe(*self.train, *self.val, c_grid=(0.01, 1.0, 10.0))
        self.assertEqual(set(validation), {0.01, 1.0, 10.0})
        self.assertEqual(validation[best_c], max(validation.values()))
        accuracy = scores(self.test[1], model.predict(l2_normalize(self.test[0])))["accuracy"]
        self.assertGreater(accuracy, 0.9)

    def test_scores(self):
        result = scores(np.array([0, 1, 1, 2]), np.array([0, 1, 0, 2]))
        self.assertAlmostEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["macro_f1"], (1 + 2 / 3 + 2 / 3) / 3)


if __name__ == "__main__":
    unittest.main()
