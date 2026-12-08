"""Caption EDA for Task 2.2 (Member 3): the numbers behind the tokenizer and vocabulary choices.

Vocabulary statistics use the TRAIN captions only (the vocabulary is built from them); validation and
test are only checked for how many of their words the train vocabulary covers.

    python -m src.visualization.caption_eda                 # after src.data.caption_prepare
    python -m src.visualization.caption_eda --smoke

Writes to outputs/captioning/eda/:
    caption_lengths.png     train caption lengths (words) with the chosen max length
    vocab_coverage.png      vocabulary size and token coverage for every min_freq cutoff
    top_words.png           the 30 most frequent train words
    cutoff_table.csv        the numbers behind vocab_coverage.png
    summary.json, findings.md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.caption_source import DEFAULT_CONFIG, PARTITIONS, ensure_caption_table, load_config, table_summary  # noqa: E402
from src.data.caption_vocab import Vocabulary, cutoff_table, tokenize  # noqa: E402

# Reference palette (light): one series = blue; the chosen setting = orange; inks and grid recessive.
SERIES, ACCENT = "#257de0", "#f47230"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def plot_lengths(lengths: np.ndarray, max_words: int, percentile: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bins = np.arange(0, lengths.max() + 2) - 0.5
    ax.hist(lengths, bins=bins, color=SERIES, edgecolor="white", linewidth=0.6)
    ax.axvline(max_words + 0.5, color=ACCENT, linewidth=2)
    cut = float(np.mean(lengths > max_words))
    ax.annotate(f"max length {max_words} words ({percentile:g}th percentile)\n{cut:.1%} of captions are cut",
                xy=(max_words + 0.5, ax.get_ylim()[1] * 0.85), xytext=(8, 0), textcoords="offset points",
                color=INK, fontsize=9, va="top")
    _style(ax, f"Train caption length (n = {len(lengths):,} captions)", "Words per caption", "Captions")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_coverage(table: pd.DataFrame, chosen: int, path: Path) -> None:
    """Two panels, one measure each (never two y-scales on one axis)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    pick = table[table["min_freq"] == chosen].iloc[0]
    panels = [("vocab_size", "Vocabulary size (incl. 4 special tokens)", "Tokens", "{:,.0f}"),
              ("token_coverage", "Train word occurrences covered", "Coverage (%)", "{:.2%}")]
    for ax, (column, title, ylabel, fmt) in zip(axes, panels):
        values = table[column] * (100 if column == "token_coverage" else 1)
        ax.plot(table["min_freq"], values, color=SERIES, linewidth=2, marker="o", markersize=4)
        y = pick[column] * (100 if column == "token_coverage" else 1)
        ax.plot([chosen], [y], marker="o", markersize=9, color=ACCENT, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"min_freq = {chosen}: {fmt.format(pick[column])}", xy=(chosen, y), xytext=(10, 10),
                    textcoords="offset points", color=INK, fontsize=9)
        _style(ax, title, "min_freq (minimum count in train captions)", ylabel)
        ax.set_xticks(table["min_freq"][::2])
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_top_words(counts: Counter, path: Path, n: int = 30) -> None:
    words, values = zip(*counts.most_common(n))
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(range(n)[::-1], values, color=SERIES, height=0.7)
    ax.set_yticks(range(n)[::-1], words)
    _style(ax, f"The {n} most frequent train words", "Occurrences", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def coverage_of(vocab: Vocabulary, captions) -> dict:
    tokens = [tokenize(c) for c in captions]
    flat = [t for ts in tokens for t in ts]
    unknown = Counter(t for t in flat if t not in vocab.stoi)
    return {"captions": len(tokens), "tokens": len(flat), "token_coverage": 1 - sum(unknown.values()) / max(len(flat), 1),
            "captions_with_unk": float(np.mean([any(t not in vocab.stoi for t in ts) for ts in tokens])),
            "captions_longer_than_max": float(np.mean([len(ts) > vocab.max_len - 2 for ts in tokens])),
            "top_unknown": unknown.most_common(10)}


def run_eda(cfg: dict, vocab: Vocabulary | None = None) -> dict:
    out = Path(cfg["output_dir"]) / "eda"
    out.mkdir(parents=True, exist_ok=True)
    table = ensure_caption_table(cfg)
    vocab = vocab or Vocabulary.load(cfg["vocab_file"])
    train = table[table["partition"] == "train"]["cleaned_caption"].tolist()
    lengths = np.array([len(tokenize(c)) for c in train])
    counts = Counter(t for c in train for t in tokenize(c))

    cutoffs = cutoff_table(train)
    cutoffs_df = pd.DataFrame(cutoffs)
    cutoffs_df.to_csv(out / "cutoff_table.csv", index=False, float_format="%.5f")
    plot_lengths(lengths, vocab.max_len - 2, cfg["vocab"]["max_len_percentile"], out / "caption_lengths.png")
    plot_coverage(cutoffs_df, vocab.min_freq, out / "vocab_coverage.png")
    plot_top_words(counts, out / "top_words.png")

    per_partition = {p: coverage_of(vocab, table[table["partition"] == p]["cleaned_caption"])
                     for p in PARTITIONS if (table["partition"] == p).any()}
    test_raw = table[table["partition"] == "test"]["cleaned_caption"]
    if len(test_raw):   # what the metrics see: grey -> gray applied to the raw test references
        from src.evaluation.caption_metrics import normalize
        per_partition["test (after metric normalization)"] = coverage_of(vocab, test_raw.map(normalize))
    summary = {
        "table": table_summary(table).reset_index().to_dict(orient="records"),
        "train_length_words": {"mean": float(lengths.mean()), "median": float(np.median(lengths)),
                               "min": int(lengths.min()), "max": int(lengths.max()),
                               **{f"p{q}": float(np.percentile(lengths, q)) for q in (90, 95, 99)}},
        "train_word_types": len(counts), "singletons": sum(1 for n in counts.values() if n == 1),
        "vocab": {"size": len(vocab), "min_freq": vocab.min_freq, "max_len": vocab.max_len,
                  "fingerprint": vocab.fingerprint()},
        "coverage": per_partition,
        "test_references_with_grey": int(test_raw.str.contains(r"\bgrey\b", case=False, regex=True).sum()),
        "captions_with_replacement_character": {p: int(table[table["partition"] == p]["encoding_flag"].astype(str)
                                                       .str.lower().eq("true").sum()) for p in per_partition},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "findings.md").write_text(findings(summary, cutoffs_df), encoding="utf-8")
    print(f"Saved caption EDA to {out}")
    return summary


def findings(s: dict, cutoffs: pd.DataFrame) -> str:
    v, L = s["vocab"], s["train_length_words"]
    pick = cutoffs[cutoffs["min_freq"] == v["min_freq"]].iloc[0]
    one = cutoffs[cutoffs["min_freq"] == 1].iloc[0]
    lines = ["# Caption EDA findings (Task 2.2, train captions; generated by src/visualization/caption_eda.py)", "",
             "| Partition | Images | Captions | Captions per image (min-max) | Changed by Task 1.1 cleaning |",
             "|---|---:|---:|---|---:|"]
    for row in s["table"]:
        lines.append(f"| {row['partition']} | {row['images']:,} | {row['captions']:,} | "
                     f"{row['min_per_image']}-{row['max_per_image']} | {row['changed_by_cleaning']:,} |")
    lines += ["", f"- **Length:** mean {L['mean']:.1f} words, median {L['median']:.0f}, range {L['min']}-{L['max']}; "
              f"90th/95th/99th percentiles {L['p90']:.0f}/{L['p95']:.0f}/{L['p99']:.0f}. "
              f"`max_len` = {v['max_len']} tokens ({v['max_len'] - 2} words + `<start>` + `<end>`); "
              f"{s['coverage']['train']['captions_longer_than_max']:.1%} of train captions are cut.",
              f"- **Vocabulary:** {s['train_word_types']:,} word types in train, {s['singletons']:,} of them seen once. "
              f"With `min_freq` = {v['min_freq']} the vocabulary has {v['size']:,} tokens and covers "
              f"{pick['token_coverage']:.2%} of train word occurrences ({pick['captions_with_unk']:.1%} of train captions "
              f"contain an `<unk>`). Keeping every word (min_freq 1) needs {int(one['vocab_size']):,} tokens for the last "
              f"{1 - pick['token_coverage']:.2%}: mostly typos and one-off words the decoder could never learn.",
              "", "| Partition | Token coverage by the train vocabulary | Captions with `<unk>` | Most common unknown words |",
              "|---|---:|---:|---|"]
    for p, c in s["coverage"].items():
        top = ", ".join(f"{w} ({n})" for w, n in c["top_unknown"][:6])
        lines.append(f"| {p} | {c['token_coverage']:.2%} | {c['captions_with_unk']:.1%} | {top} |")
    lines += ["", f"- **Test references** are raw (Task 1.1 policy); {s['test_references_with_grey']:,} of them spell "
              "`grey`. The metrics normalize grey -> gray on both sides (`src/evaluation/caption_metrics.py`).",
              f"- Captions with the replacement character `\\ufffd`: {s['captions_with_replacement_character']}. "
              "The tokenizer drops it (letters only), so it never becomes a token.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Caption EDA plots and findings.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_eda(load_config(args.config, root=args.root, smoke=args.smoke))


if __name__ == "__main__":
    main()
