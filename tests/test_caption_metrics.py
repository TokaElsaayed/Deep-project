"""Tests for src/evaluation/caption_metrics.py. CPU only; METEOR only when Java is installed.

    python -m unittest tests.test_caption_metrics -v
"""
import math
import unittest

from src.evaluation.caption_metrics import (METRIC_KEYS, constant_baseline, diagnostics, evaluate, human_baseline,
                                            java_available, normalize)

REFS = {"a": ["a small bird with a red head and black wings", "this bird has a red crown and black wings",
              "the bird is red and black"],
        "b": ["a blue bird with a long tail", "this bird is blue with a white belly", "a small blue bird"]}


class NormalizeTest(unittest.TestCase):
    def test_same_normalization_both_sides(self):
        self.assertEqual(normalize("This bird is GREY, with a red-crown."), "this bird is gray with a red crown")


class EvaluateTest(unittest.TestCase):
    def test_keys_and_perfect_match(self):
        predictions = {i: refs[0] for i, refs in REFS.items()}
        scores = evaluate(predictions, REFS, meteor=False)
        self.assertEqual(set(METRIC_KEYS) | {"n_images"}, set(scores))
        for key in ("bleu1", "bleu4", "rouge_l"):
            self.assertAlmostEqual(scores[key], 1.0, places=5)
        self.assertGreater(scores["cider"], 1.0)
        self.assertTrue(math.isnan(scores["meteor"]))
        self.assertEqual(scores["n_images"], 2)

    def test_better_caption_scores_higher(self):
        good = evaluate({"a": "a bird with a red head and black wings", "b": "a small blue bird with a long tail"},
                        REFS, meteor=False)
        bad = evaluate({"a": "a blue bird", "b": "a red bird"}, REFS, meteor=False)
        for key in ("bleu1", "bleu4", "rouge_l", "cider"):
            self.assertGreater(good[key], bad[key], key)

    def test_grey_and_gray_score_the_same(self):
        refs = {"x": ["a grey bird with a white belly"]}
        self.assertEqual(evaluate({"x": "a gray bird with a white belly"}, refs, meteor=False)["bleu4"],
                         evaluate({"x": "a grey bird with a white belly"}, refs, meteor=False)["bleu4"])

    def test_empty_prediction_scores_zero(self):
        scores, table = evaluate({"a": "", "b": "a small blue bird"}, REFS, meteor=False, per_image=True)
        self.assertAlmostEqual(table.loc[table["image_id"] == "a", "bleu1"].item(), 0.0, places=9)
        self.assertEqual(len(table), 2)

    def test_missing_references_is_an_error(self):
        with self.assertRaises(KeyError):
            evaluate({"zzz": "a bird"}, REFS, meteor=False)

    @unittest.skipUnless(java_available(), "METEOR needs Java")
    def test_meteor(self):
        scores = evaluate({"a": REFS["a"][0], "b": "a red bird"}, REFS, meteor=True)
        self.assertGreater(scores["meteor"], 0.0)
        self.assertLessEqual(scores["meteor"], 1.0)


class DiagnosticsAndBaselinesTest(unittest.TestCase):
    def test_diagnostics_detect_repetition(self):
        diag = diagnostics({"a": "a bird", "b": "A bird.", "c": "a red bird"}, train_captions=["a bird"])
        self.assertEqual(diag["unique_captions"], 2)
        self.assertAlmostEqual(diag["unique_ratio"], 2 / 3)
        self.assertAlmostEqual(diag["copied_from_train"], 2 / 3)
        self.assertEqual(diag["vocab_used"], 3)

    def test_baselines(self):
        predictions, refs = human_baseline(REFS)
        self.assertEqual(predictions["a"], REFS["a"][0])
        self.assertEqual(refs["a"], REFS["a"][1:])
        constant, sentence = constant_baseline(["a bird", "A bird.", "a red bird"], ["a", "b"])
        self.assertEqual(sentence, "a bird")
        self.assertEqual(set(constant), {"a", "b"})


if __name__ == "__main__":
    unittest.main()
