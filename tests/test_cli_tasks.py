"""Tests for the Milestone 2 tasks in src/cli.py: registration, options, guards and decoding defaults. CPU, no data.

    python -m unittest discover -s tests -p "test_cli_tasks.py" -v
"""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.cli import build_parser, load_config, main
from src.tasks import TASK_NAMES

ROOT = Path(__file__).resolve().parents[1]
COLORIZATION = ROOT / "configs/colorization_l1_finetuned.yaml"
CAPTION = ROOT / "configs/caption_lstm.yaml"
ATTENTION = ROOT / "configs/caption_attention.yaml"
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_CAPTION_METRICS = HAS_TORCH and importlib.util.find_spec("pycocoevalcap") is not None


def options(command, config, *extra):
    return build_parser().parse_args([command, "--config", str(config), *extra])


class OptionTests(unittest.TestCase):
    def test_every_config_names_a_registered_task(self):
        for pattern in ("cls_*.yaml", "colorization*.yaml", "caption_*.yaml"):
            for path in (ROOT / "configs").glob(pattern):
                if path.name.endswith("_data.yaml"):      # data configs have no model
                    continue
                self.assertIn(load_config(path)["task"], TASK_NAMES, path.name)

    def test_cli_reaches_the_task_of_the_config(self):
        for config, name in ((COLORIZATION, "colorization"), (CAPTION, "caption")):
            with mock.patch("src.cli.get_task") as get_task:
                main(["predict", "--config", str(config), "--image", "b.jpg"])
            get_task.assert_called_once_with(name)
            get_task.return_value.predict.assert_called_once()

    def test_classification_refuses_milestone_2_options(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as error:
            main(["evaluate", "--config", str(ROOT / "configs/cls_resnet50.yaml"), "--final", "--data-root", "x"])
        self.assertIn("--data-root", error.getvalue())


@unittest.skipUnless(HAS_TORCH, "needs torch")
class ColorizationTaskTests(unittest.TestCase):
    def test_test_split_needs_final(self):
        from src.tasks import get_task
        with mock.patch("src.evaluation.colorization_benchmark.run_test_evaluation") as evaluate:
            with self.assertRaises(PermissionError):
                get_task("colorization").evaluate({}, options("evaluate", COLORIZATION))
            with self.assertRaises(ValueError):
                get_task("colorization").evaluate({}, options("evaluate", COLORIZATION, "--final", "--split", "validation"))
            evaluate.assert_not_called()
            get_task("colorization").evaluate({}, options("evaluate", COLORIZATION, "--final"))
            evaluate.assert_called_once()
            self.assertFalse(evaluate.call_args.kwargs["again"])


@unittest.skipUnless(HAS_CAPTION_METRICS, "needs torch and pycocoevalcap")
class CaptionTaskTests(unittest.TestCase):
    def evaluate(self, *extra, output_dir="unused"):
        from src.tasks import get_task
        with mock.patch("src.data.caption_source.load_config", return_value={"output_dir": output_dir}), \
                mock.patch("src.evaluation.caption_tracking.caption_tracker"), \
                mock.patch("src.evaluation.caption_evaluate.evaluate_checkpoint") as evaluate:
            get_task("caption").evaluate(load_config(CAPTION),
                                         options("evaluate", CAPTION, "--checkpoint", "best.pt", *extra))
        return evaluate.call_args.args[2:6]                # split, run, method, k

    def test_decoding_order(self):
        from src.tasks.caption import FINAL_DECODE, decoding
        final, attention = load_config(CAPTION), load_config(ATTENTION)
        self.assertEqual(final["decode"], FINAL_DECODE)
        self.assertEqual(decoding(final, options("predict", CAPTION)), ("beam", 3))
        self.assertEqual(decoding(final, options("predict", CAPTION, "--k", "5")), ("beam", 5))
        self.assertEqual(decoding(final, options("predict", CAPTION, "--beam-size", "5")), ("beam", 5))
        self.assertEqual(decoding(final, options("predict", CAPTION, "--decode", "greedy")), ("greedy", None))
        self.assertEqual(decoding(attention, options("predict", ATTENTION)), ("greedy", None))

    def test_evaluate_defaults_to_validation_and_the_launchers_run_names(self):
        self.assertEqual(self.evaluate(), ("validation", "caption/m4/lstm-baseline-beam3", "beam", 3))
        self.assertEqual(self.evaluate("--decode", "greedy"),
                         ("validation", "caption/m4/lstm-baseline-greedy", "greedy", None))

    def test_second_test_evaluation_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            test = ("--split", "test", "--final")
            self.assertEqual(self.evaluate(*test, output_dir=folder), ("test", "caption/m4/final", "beam", 3))
            done = Path(folder) / "scores/caption__m4__final/test_scores.json"
            done.parent.mkdir(parents=True)
            done.write_text(json.dumps({}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                self.evaluate(*test, output_dir=folder)
            self.assertEqual(self.evaluate(*test, "--again", output_dir=folder)[1], "caption/m4/final")


if __name__ == "__main__":
    unittest.main()
