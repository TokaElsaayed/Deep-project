"""Tests for src/evaluation/caption_tracking.py: what every captioning run logs (team plan section 6).

    python -m unittest tests.test_caption_tracking -v
"""
import hashlib
import re
import unittest
from pathlib import Path
from unittest import mock

from src.data.caption_source import load_config
from src.evaluation import caption_tracking
from src.evaluation.caption_tracking import RUN_TYPES, member_of, run_context, run_tags


class TagsTest(unittest.TestCase):
    def test_plan_tag_set(self):
        self.assertEqual(RUN_TYPES, ("baseline", "experiment", "final", "failed", "smoke-test"))
        self.assertEqual(run_tags({"smoke": False}, "baseline"), {"type": "baseline"})
        self.assertEqual(run_tags({"smoke": True}, "final"), {"type": "smoke-test"})     # a smoke run is never final
        with self.assertRaises(ValueError):
            run_tags({}, "benchmark")                                                   # not in the plan's set

    def test_member_from_run_name(self):
        self.assertEqual(member_of("caption/m4/lstm-beam3"), "m4")
        self.assertEqual(member_of("caption/m3/baseline/constant"), "m3")
        self.assertIsNone(member_of("baseline/constant"))


class ContextTest(unittest.TestCase):
    def test_every_field_of_the_plan_is_logged(self):
        cfg = load_config()
        context = run_context(cfg, features_folder="c9f97ff032a5_128")
        self.assertEqual(set(context), {"config_file", "git_commit", "encoder_sha256", "splits_sha256",
                                        "vocab_fingerprint", "input_size", "seed", "features_folder", "smoke"})
        self.assertTrue(context["config_file"].endswith("caption_data.yaml"))
        self.assertRegex(context["git_commit"], r"^([0-9a-f]{40}(-dirty)?|unknown)$")
        splits = Path(cfg["splits"]).read_bytes()
        self.assertEqual(context["splits_sha256"], hashlib.sha256(splits).hexdigest())
        if Path(cfg["encoder"]["checkpoint"]).is_file():
            self.assertTrue(context["encoder_sha256"].startswith("c9f97ff032a5"))
        self.assertEqual(context["vocab_fingerprint"], "b8c7177984ad")
        self.assertEqual((context["input_size"], context["seed"]), (128, 42))

    def test_overrides_for_blip(self):
        context = run_context(load_config(), encoder_sha256=None, input_size=384)
        self.assertIsNone(context["encoder_sha256"])
        self.assertEqual(context["input_size"], 384)

    def test_store_is_root_tracking(self):
        cfg = load_config(root="/content/drive/MyDrive/dl_project")
        with mock.patch.object(caption_tracking, "get_tracker") as get_tracker:
            caption_tracking.caption_tracker(cfg, "mlflow")
        args, kwargs = get_tracker.call_args
        self.assertEqual(args[0], "mlflow")
        self.assertEqual(kwargs["experiment"], "cub200-captioning")
        self.assertEqual(Path(kwargs["root"]).as_posix().split("/")[-2:], ["dl_project", "tracking"])

    def test_backend_comes_from_config_unless_overridden(self):
        cfg = load_config()
        with mock.patch.object(caption_tracking, "get_tracker") as get_tracker:
            caption_tracking.caption_tracker(cfg)
        self.assertEqual(get_tracker.call_args[0][0], cfg["tracking"]["backend"])


if __name__ == "__main__":
    unittest.main()
