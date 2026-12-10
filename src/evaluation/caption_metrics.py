"""Captioning metrics (Task 2.2, Member 3), diagnostics and reference baselines.

    from src.evaluation.caption_metrics import evaluate, diagnostics
    scores = evaluate(predictions, references)   # {image_id: "caption"}, {image_id: ["ref 1", ..., "ref 10"]}
    scores["bleu4"], scores["cider"], ...        # the fixed keys METRIC_KEYS
    scores, per_image = evaluate(predictions, references, per_image=True)   # + a DataFrame, one row per image

    python -m src.evaluation.caption_metrics baselines --splits validation test   # reference points, no model
    python -m src.evaluation.caption_metrics score --predictions preds.json --split test --run caption/m4/lstm

Every generated caption is scored against ALL the reference captions of its image (10 in CUB).
Predictions and references go through the SAME text normalization (`normalize`), for our models and
for BLIP alike: lowercase, the vocabulary's word tokenizer (punctuation and digits dropped), and the
spelling variant grey -> gray (training captions were normalized to "gray" in Task 1.1, test references
were left raw; without this a correct "gray" would be scored as wrong against a reference's "grey").
Scores are computed with pycocoevalcap (the COCO caption evaluation code). METEOR needs Java; without
Java its value is NaN and a warning is printed (Colab and Kaggle have Java).

The metrics (all higher is better)
----------------------------------
BLEU-n (Papineni et al. 2002), 0..1
    Modified n-gram PRECISION of the caption against the references (clipped by the most times an
    n-gram appears in one reference), geometric mean over 1..n-grams, times a brevity penalty for
    captions shorter than the references. Corpus-level (counts summed over all images, as in COCO).
    BLEU-1 ~ "right words", BLEU-4 ~ "right 4-word phrases". Rewards fluent, common phrasing.
ROUGE-L (Lin 2004), 0..1
    Longest Common Subsequence (LCS) between the caption and each reference: precision = LCS / caption
    length, recall = LCS / reference length, each taken as its maximum over the references, combined
    into an F-score with beta = 1.2 (recall weighted more). Per image, then averaged. Rewards the
    reference's word order, gaps allowed.
METEOR (Banerjee & Lavie 2005), 0..1
    Aligns words with the references using exact, stem, synonym and paraphrase matches, combines
    precision and recall (recall-weighted) and penalizes fragmented matches. Correlates with human
    judgement better than BLEU at the sentence level.
CIDEr (Vedantam et al. 2015), 0..10 in practice; the pycocoevalcap version is CIDEr-D
    TF-IDF weighted n-gram (1..4) cosine similarity with each reference, averaged over references and
    n, x10. CIDEr-D adds clipping (an n-gram is not rewarded more often than the reference has it) and
    a Gaussian penalty (sigma 6) on the length difference. N-grams that most images' references use
    ("this bird has") get a low IDF weight, so CIDEr rewards the DISTINCTIVE words of an image (colors,
    parts). IDF is computed from the references of the evaluated split (the standard COCO practice).
Diagnostics (not similarity): unique captions / share, average length, words used, share of captions
that copy a training caption verbatim. A model that says the same sentence for every bird can still
get a fair BLEU; the unique share exposes it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import threading
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src.data.caption_vocab import tokenize

METRIC_KEYS = ("bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "meteor", "cider")   # the agreed, fixed keys
DIAGNOSTIC_KEYS = ("unique_captions", "unique_ratio", "avg_length", "vocab_used", "copied_from_train")
SPELLING = {"grey": "gray", "greyish": "grayish"}   # tokens, after tokenize()
EMPTY = "unk"            # stands in for an empty prediction (pycocoevalcap cannot score "")
RUNS_COLUMNS = ["run", "split", *METRIC_KEYS, "n_images", "unique_ratio", "avg_length", "notes"]
METEOR_TIMEOUT = 900     # seconds; all metrics on the full test split (5,794 images) take ~90 s, so this only catches hangs


def normalize(text: str) -> str:
    """The one text normalization used for every prediction and every reference."""
    return " ".join(SPELLING.get(token, token) for token in tokenize(text))


def java_available() -> bool:
    return shutil.which("java") is not None


@lru_cache(maxsize=1)
def _java_major_version() -> int | None:
    """Major version of the `java` on PATH (8 for "1.8.0_x", 21 for "21.0.1"), None if it cannot be read."""
    try:
        out = subprocess.run(["java", "-version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r'version "(\d+)(?:\.(\d+))?', out.stderr + out.stdout)
    if not match:
        return None
    major = int(match.group(1))
    return int(match.group(2) or 0) if major == 1 else major


def _silence_jvm_logging() -> None:
    """Turn off JVM unified logging for the METEOR subprocess, keeping any JAVA_TOOL_OPTIONS the user set.

    pycocoevalcap talks to METEOR line by line over stdout and parses each line as a number. On Colab, OpenJDK 21
    prints "[warning][os,container] Cgroup cpu controller path ... seems to have moved" to STDOUT, so the wrapper
    reads that warning instead of a score (ValueError, then a hang). -Xlog:disable stops such JVM log lines. It
    only exists from Java 9 on (Java 8 refuses to start with an unknown option), so it is added only there.
    "Picked up JAVA_TOOL_OPTIONS" goes to stderr, which the wrapper does not parse.
    """
    major = _java_major_version()
    if major is None or major < 9:
        return
    options = os.environ.get("JAVA_TOOL_OPTIONS", "")
    if "-Xlog:disable" not in options.split():
        os.environ["JAVA_TOOL_OPTIONS"] = f"{options} -Xlog:disable".strip()


def _close_meteor(scorer) -> None:
    """Stop METEOR's Java subprocess and close its pipes (pycocoevalcap only does part of this in __del__).

    Does not wait for scorer.lock: pycocoevalcap does not release it when compute_score raises, so waiting
    for it there would deadlock. Killing the process first also unblocks a thread stuck reading its stdout.
    """
    process = scorer.meteor_p
    process.kill()
    for pipe in (process.stdin, process.stdout, process.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except OSError:
                pass
    process.wait()
    # pycocoevalcap's __del__ acquires scorer.lock, which a failed compute_score still holds: without a fresh lock
    # the interpreter would hang at exit. The stand-in process gives __del__ nothing left to close.
    scorer.lock = threading.Lock()
    scorer.meteor_p = _ClosedProcess()


class _ClosedProcess:
    """Stands in for the killed METEOR process so pycocoevalcap's __del__ has nothing left to do."""
    class _Pipe:
        def close(self):
            pass
    stdin = stdout = stderr = _Pipe()

    def kill(self):
        pass

    def wait(self):
        return 0


def _meteor_score(gts: dict, res: dict, timeout: float = METEOR_TIMEOUT) -> tuple[float, list[float]]:
    """METEOR via pycocoevalcap, with a timeout: a broken Java subprocess raises a clear error instead of hanging."""
    from pycocoevalcap.meteor.meteor import Meteor

    _silence_jvm_logging()
    scorer = Meteor()
    result: dict = {}

    def run():
        try:
            result["value"] = scorer.compute_score(gts, res)
        except BaseException as error:          # noqa: BLE001 - re-raised in the caller's thread below
            result["error"] = error

    worker = threading.Thread(target=run, name="meteor", daemon=True)
    worker.start()
    worker.join(timeout)
    hung = worker.is_alive()
    _close_meteor(scorer)                       # also unblocks the worker if it is stuck on stdout
    worker.join(5)
    hint = (" Check that `java -jar` runs METEOR and prints nothing but scores on stdout "
                   "(JVM warnings break pycocoevalcap's parser); or pass --no-meteor to skip it.")
    if hung:
        raise RuntimeError(f"METEOR did not finish within {timeout:.0f} s for {len(res)} captions." + hint)
    if "error" in result:
        raise RuntimeError(f"METEOR failed: {result['error']!r}." + hint) from result["error"]
    value, per_image = result["value"]
    return float(value), list(per_image)


# ----------------------------------------------------------------------------- scores
def _prepare(predictions: Mapping[str, str], references: Mapping[str, Sequence[str]]):
    ids = [str(i) for i in predictions]
    missing = [i for i in ids if i not in references]
    if missing:
        raise KeyError(f"{len(missing)} predictions have no references, e.g. {missing[:3]}")
    if not ids:
        raise ValueError("No predictions to score.")
    res = {i: [normalize(predictions[i]) or EMPTY] for i in ids}
    gts = {}
    for i in ids:
        refs = [normalize(r) for r in references[i]]
        refs = [r for r in refs if r]
        if not refs:
            raise ValueError(f"Image {i} has no non-empty reference caption.")
        gts[i] = refs
    return ids, gts, res


def evaluate(predictions: Mapping[str, str], references: Mapping[str, Sequence[str]], meteor: bool = True,
             per_image: bool = False, meteor_timeout: float = METEOR_TIMEOUT):
    """Score one caption per image against all of its references. Returns {key: float} (+ per-image table)."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    ids, gts, res = _prepare(predictions, references)
    bleu, bleu_per_image = Bleu(4).compute_score(gts, res, verbose=0)
    rouge, rouge_per_image = Rouge().compute_score(gts, res)
    cider, cider_per_image = Cider().compute_score(gts, res)
    scores = {f"bleu{n + 1}": float(bleu[n]) for n in range(4)}
    scores.update(rouge_l=float(rouge), cider=float(cider), meteor=float("nan"))
    meteor_per_image = [float("nan")] * len(ids)
    if meteor and java_available():
        scores["meteor"], meteor_per_image = _meteor_score(gts, res, meteor_timeout)
    elif meteor:
        warnings.warn("Java was not found: METEOR is reported as NaN. Install Java (Colab has it) to compute it.")
    scores = {key: scores[key] for key in METRIC_KEYS}
    scores["n_images"] = len(ids)
    if not per_image:
        return scores
    table = pd.DataFrame({"image_id": ids, "prediction": [res[i][0] for i in ids],
                          **{f"bleu{n + 1}": np.asarray(bleu_per_image[n], dtype=float) for n in range(4)},
                          "rouge_l": np.asarray(rouge_per_image, dtype=float),
                          "meteor": np.asarray(meteor_per_image, dtype=float),
                          "cider": np.asarray(cider_per_image, dtype=float)})
    return scores, table


def diagnostics(predictions: Mapping[str, str], train_captions: Sequence[str] | None = None) -> dict:
    """Is the model saying different things for different birds? (requirements, Evaluation)"""
    texts = [normalize(t) for t in predictions.values()]
    if not texts:
        raise ValueError("No predictions.")
    lengths = [len(t.split()) for t in texts]
    result = {"n_captions": len(texts), "unique_captions": len(set(texts)), "unique_ratio": len(set(texts)) / len(texts),
              "avg_length": float(np.mean(lengths)), "vocab_used": len({w for t in texts for w in t.split()}),
              "most_common": Counter(texts).most_common(1)[0][0],
              "most_common_share": Counter(texts).most_common(1)[0][1] / len(texts)}
    if train_captions is not None:
        train = {normalize(c) for c in train_captions}
        result["copied_from_train"] = float(np.mean([t in train for t in texts]))
    return result


# ----------------------------------------------------------------------------- baselines (no model)
def human_baseline(references: Mapping[str, Sequence[str]]) -> tuple[dict, dict]:
    """Caption 1 of each image scored against its other 9 captions: how much humans agree.

    An approximate UPPER reference point (it has 9 references instead of 10, so it is slightly
    pessimistic). Returns (predictions, references) to pass to `evaluate`.
    """
    usable = {i: list(r) for i, r in references.items() if len(r) >= 2}
    return {i: r[0] for i, r in usable.items()}, {i: r[1:] for i, r in usable.items()}


def constant_baseline(train_captions: Sequence[str], image_ids: Sequence[str]) -> tuple[dict, str]:
    """The most frequent (normalized) training caption, predicted for every image: a LOWER reference point.

    It knows the dataset's style but nothing about the image; a model must clearly beat it, above all
    on CIDEr, which rewards image-specific words.
    """
    caption = Counter(normalize(c) for c in train_captions).most_common(1)[0][0]
    return {i: caption for i in image_ids}, caption


def retrieval_baseline(train_features, train_ids: Sequence[str], train_captions: Mapping[str, Sequence[str]],
                       query_features, query_ids: Sequence[str]) -> dict:
    """Nearest neighbour: copy caption 1 of the training image whose pooled encoder feature is closest
    (cosine). Uses the same frozen features as the decoder, so it shows what the encoder alone can do."""
    import torch
    train = torch.nn.functional.normalize(torch.as_tensor(train_features).float().mean(dim=(2, 3)), dim=1)
    query = torch.nn.functional.normalize(torch.as_tensor(query_features).float().mean(dim=(2, 3)), dim=1)
    nearest = []
    for start in range(0, len(query), 1024):
        nearest.extend((query[start:start + 1024] @ train.T).argmax(1).tolist())
    return {q: train_captions[train_ids[n]][0] for q, n in zip(query_ids, nearest)}


# ----------------------------------------------------------------------------- tables
def update_runs_table(path: Path, run: str, split: str, scores: Mapping, diag: Mapping | None = None,
                      notes: str = "") -> pd.DataFrame:
    """Insert or replace the (run, split) row of outputs/captioning/runs.csv."""
    path = Path(path)
    table = pd.read_csv(path) if path.is_file() else pd.DataFrame(columns=RUNS_COLUMNS)
    table = table[~((table["run"] == run) & (table["split"] == split))]
    diag = diag or {}
    row = {"run": run, "split": split, **{k: scores.get(k) for k in METRIC_KEYS}, "n_images": scores.get("n_images"),
           "unique_ratio": diag.get("unique_ratio"), "avg_length": diag.get("avg_length"), "notes": notes}
    new = pd.DataFrame([row], columns=RUNS_COLUMNS)
    table = new if table.empty else pd.concat([table, new], ignore_index=True)[RUNS_COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.4f")
    return table


def format_scores(scores: Mapping) -> str:
    return "  ".join(f"{k} {scores[k]:.4f}" if not math.isnan(scores[k]) else f"{k} nan" for k in METRIC_KEYS)


def score_and_record(cfg: dict, run: str, split: str, predictions: Mapping[str, str], refs: Mapping[str, Sequence[str]],
                     train_captions: Sequence[str], notes: str = "", tracker=None, meteor: bool = True) -> dict:
    """evaluate + diagnostics, saved to runs.csv, <run>/<split>_per_image.csv and the tracker."""
    scores, per_image = evaluate(predictions, refs, meteor=meteor, per_image=True)
    diag = diagnostics(predictions, train_captions)
    out = Path(cfg["output_dir"])
    run_dir = out / "scores" / run.replace("/", "__")
    run_dir.mkdir(parents=True, exist_ok=True)
    per_image.round(5).to_csv(run_dir / f"{split}_per_image.csv", index=False)
    (run_dir / f"{split}_predictions.json").write_text(json.dumps(dict(predictions), indent=0) + "\n",
                                                       encoding="utf-8")
    (run_dir / f"{split}_scores.json").write_text(json.dumps({"scores": scores, "diagnostics": diag}, indent=2) + "\n",
                                                  encoding="utf-8")
    update_runs_table(out / "runs.csv", run, split, scores, diag, notes)
    if tracker is not None:
        tracker.log_metrics({f"{split}_{k}": v for k, v in {**scores, **diag}.items()})
    print(f"{run:<32s} {split:<10s} {format_scores(scores)}  unique {diag['unique_ratio']:.3f}  "
          f"len {diag['avg_length']:.1f}  (n = {scores['n_images']})")
    return {"scores": scores, "diagnostics": diag}


# ----------------------------------------------------------------------------- CLI
def run_baselines(cfg: dict, splits: Sequence[str], tracker_backend: str | None = None, meteor: bool = True) -> dict:
    from src.data.caption_dataset import references
    from src.data.caption_source import captions_by_image, ensure_caption_table
    from src.evaluation.caption_tracking import caption_tracker, log_config, run_context, run_tags

    table = ensure_caption_table(cfg)
    train_by_image = captions_by_image(table, "train")
    train_captions = [c for caps in train_by_image.values() for c in caps]
    report = {"note": "Reference points without a captioning model. Same normalization and metrics as the models.",
              "splits": {}}
    tracker = caption_tracker(cfg, tracker_backend)
    features = _retrieval_inputs(cfg)
    for split in splits:
        refs = references(cfg, split, table)
        entries = {}
        constant, sentence = constant_baseline(train_captions, list(refs))
        runs = {"baseline/constant": (constant, refs, f"most frequent train caption: '{sentence}'"),
                "baseline/human": (*human_baseline(refs), "caption 1 vs the other 9 (human agreement)")}
        if features is not None and split in features["queries"]:
            query = features["queries"][split]
            nn_preds = retrieval_baseline(features["train"]["features"], features["train"]["image_ids"],
                                          train_by_image, query["features"], query["image_ids"])
            runs["baseline/nearest-train-image"] = (nn_preds, refs, "caption 1 of the nearest train image "
                                                                     "(cosine, pooled frozen encoder features)")
        for run, (predictions, run_refs, notes) in runs.items():
            uses_features = run == "baseline/nearest-train-image"
            context = run_context(cfg, features_folder=features["folder"] if uses_features else None,
                                  input_size=cfg["encoder"]["input_size"] if uses_features else None)
            with tracker.run(f"caption/m3/{run}/{split}", tags=run_tags(cfg, "baseline")):
                tracker.log_params({"run": run, "split": split, "task": "caption", "member": "m3", "notes": notes,
                                    **context})
                log_config(tracker, cfg)
                entries[run] = score_and_record(cfg, run, split, predictions, run_refs, train_captions, notes,
                                                tracker, meteor)
                _log_scores_files(tracker, cfg, run, split)
        report["splits"][split] = entries
    out = Path(cfg["output_dir"]) / "baselines.json"
    if out.is_file():   # keep the splits that were not re-run
        report["splits"] = {**json.loads(out.read_text(encoding="utf-8")).get("splits", {}), **report["splits"]}
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out} and {Path(cfg['output_dir']) / 'runs.csv'}")
    return report


def _retrieval_inputs(cfg: dict):
    """Cached features of the config's encoder, if they were extracted (else the NN baseline is skipped)."""
    from src.data.caption_features import load_features
    candidates = sorted(Path(cfg["features_dir"]).glob(f"*_{cfg['encoder']['input_size']}/train.pt"))
    if cfg["encoder"]["name"] == "scratch_resnet":
        from src.data.caption_features import file_sha256
        if not Path(cfg["encoder"]["checkpoint"]).is_file():
            return None
        prefix = file_sha256(cfg["encoder"]["checkpoint"])[:12]
        candidates = [c for c in candidates if c.parent.name.startswith(prefix)]
    if not candidates:
        print("No cached features found: skipping the nearest-train-image baseline.")
        return None
    folder = candidates[0].parent
    queries = {s: load_features(folder / f"{s}.pt") for s in ("validation", "test") if (folder / f"{s}.pt").is_file()}
    return {"train": load_features(folder / "train.pt"), "queries": queries, "folder": folder.name}


def _log_scores_files(tracker, cfg: dict, run: str, split: str) -> None:
    """The files score_and_record wrote for this run, as tracker artifacts."""
    run_dir = Path(cfg["output_dir"]) / "scores" / run.replace("/", "__")
    for name in ("predictions.json", "scores.json", "per_image.csv"):
        tracker.log_artifact(run_dir / f"{split}_{name}")


def main(argv=None) -> None:
    from src.data.caption_source import DEFAULT_CONFIG, load_config

    parser = argparse.ArgumentParser(description="Captioning metrics: baselines, or score a predictions file.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("baselines", "score"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        sub.add_argument("--root", default=None)
        sub.add_argument("--tracker", default=None, help="none | mlflow | wandb (default: tracking.backend)")
        sub.add_argument("--no-meteor", action="store_true", help="skip METEOR (no Java)")
        sub.add_argument("--smoke", action="store_true")
    commands.choices["baselines"].add_argument("--splits", nargs="+", default=["validation", "test"])
    score = commands.choices["score"]
    score.add_argument("--predictions", type=Path, required=True, help='JSON {"image_id": "caption", ...}')
    score.add_argument("--split", required=True)
    score.add_argument("--run", required=True, help="e.g. caption/m4/lstm-greedy")
    score.add_argument("--notes", default="")
    score.add_argument("--final", action="store_true", help="allow the test split: the one final evaluation")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, root=args.root, smoke=args.smoke)
    if args.command == "baselines":
        run_baselines(cfg, args.splits, args.tracker, meteor=not args.no_meteor)
        return
    from src.evaluation.caption_evaluate import record_run   # same path as a checkpoint: tracker, test guard
    from src.evaluation.caption_tracking import caption_tracker
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    tracker = caption_tracker(cfg, args.tracker)
    record_run(cfg, args.run, args.split, predictions, tracker, params={"predictions": str(args.predictions)},
               extra_params={"source": "predictions"}, notes=args.notes, figures=False, meteor=not args.no_meteor,
               final=args.final)


if __name__ == "__main__":
    main()
