"""Tests for src/evaluation/caption_metrics.py. CPU only; METEOR only when Java is installed.

    python -m unittest tests.test_caption_metrics -v
"""
import math
import os
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

from src.evaluation import caption_metrics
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


JVM_WARNING = "[warning][os,container] Cgroup cpu controller path at '/sys/fs/cgroup' seems to have moved"


def fake_meteor(script: str):
    """A pycocoevalcap Meteor whose Java process is replaced by a small Python script (no Java needed)."""
    from pycocoevalcap.meteor.meteor import Meteor

    class FakeMeteor(Meteor):
        def __init__(self):
            self.meteor_p = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.lock = threading.Lock()
    return FakeMeteor


class MeteorGuardTest(unittest.TestCase):
    """The Colab bug: a JVM warning on stdout made pycocoevalcap's METEOR fail and the caller hang."""
    PREDICTIONS = {"a": "a red bird"}

    def setUp(self):
        patcher = mock.patch.object(caption_metrics, "_silence_jvm_logging")
        patcher.start()
        self.addCleanup(patcher.stop)

    def score(self, script, timeout=60):
        start = time.monotonic()
        with mock.patch("pycocoevalcap.meteor.meteor.Meteor", fake_meteor(script)),                 mock.patch.object(caption_metrics, "java_available", return_value=True):
            with self.assertRaises(RuntimeError) as caught:
                evaluate(self.PREDICTIONS, REFS, meteor=True, meteor_timeout=timeout)
        return str(caught.exception), time.monotonic() - start

    def test_warning_on_stdout_raises_instead_of_hanging(self):
        script = f"import sys\nfor line in sys.stdin:\n    print({JVM_WARNING!r}, flush=True)\n"
        message, seconds = self.score(script)
        self.assertIn("METEOR failed", message)
        self.assertLess(seconds, 30)               # no deadlock on pycocoevalcap's lock

    def test_silent_process_times_out(self):
        message, seconds = self.score("import time\ntime.sleep(120)\n", timeout=2)
        self.assertIn("did not finish within 2 s", message)
        self.assertLess(seconds, 30)

    def test_interpreter_exits_after_a_failure(self):
        """pycocoevalcap's Meteor.__del__ waits on a lock a failed run still holds: Python must still exit."""
        code = ("import gc, sys\n"
                "from unittest import mock\n"
                "sys.path.insert(0, '.')\n"
                "from tests.test_caption_metrics import JVM_WARNING, REFS, fake_meteor\n"
                "from src.evaluation import caption_metrics as m\n"
                "script = f'import sys\\nfor line in sys.stdin:\\n    print({JVM_WARNING!r}, flush=True)\\n'\n"
                "with mock.patch('pycocoevalcap.meteor.meteor.Meteor', fake_meteor(script)), "
                "mock.patch.object(m, 'java_available', return_value=True), "
                "mock.patch.object(m, '_silence_jvm_logging'):\n"
                "    try:\n"
                "        m.evaluate({'a': 'a red bird'}, REFS, meteor=True)\n"
                "    except RuntimeError:\n"
                "        print('raised')\n"
                "gc.collect()\n")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("raised", done.stdout)


class JvmLoggingTest(unittest.TestCase):
    def run_with(self, version, options):
        env = {} if options is None else {"JAVA_TOOL_OPTIONS": options}
        with mock.patch.dict(os.environ, env, clear=False),                 mock.patch.object(caption_metrics, "_java_major_version", return_value=version):
            if options is None:
                os.environ.pop("JAVA_TOOL_OPTIONS", None)
            caption_metrics._silence_jvm_logging()
            return os.environ.get("JAVA_TOOL_OPTIONS")

    def test_appends_and_keeps_user_options(self):
        self.assertEqual(self.run_with(21, None), "-Xlog:disable")
        self.assertEqual(self.run_with(21, "-Xmx4g"), "-Xmx4g -Xlog:disable")
        self.assertEqual(self.run_with(21, "-Xmx4g -Xlog:disable"), "-Xmx4g -Xlog:disable")   # not added twice

    def test_not_added_for_java_8_or_unknown(self):
        self.assertEqual(self.run_with(8, "-Xmx4g"), "-Xmx4g")    # Java 8 would refuse to start with -Xlog
        self.assertIsNone(self.run_with(None, None))

    def test_version_parsing(self):
        for text, major in (('openjdk version "21.0.4" 2024-07-16', 21), ('java version "1.8.0_402"', 8),
                            ('java version "24.0.2" 2025-07-15', 24)):
            caption_metrics._java_major_version.cache_clear()
            result = subprocess.CompletedProcess([], 0, stdout="", stderr=text)
            with mock.patch.object(caption_metrics.subprocess, "run", return_value=result):
                self.assertEqual(caption_metrics._java_major_version(), major)
        caption_metrics._java_major_version.cache_clear()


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
