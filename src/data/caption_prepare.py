"""Prepare all captioning data in one command (Task 2.2, Member 3).

    python -m src.data.caption_prepare                                   # everything, local cache
    python -m src.data.caption_prepare --root /content/drive/MyDrive/dl_project   # Colab + Drive
    python -m src.data.caption_prepare --smoke                           # a few images, CPU, a minute
    python -m src.data.caption_prepare --no-features                     # text only (no encoder)

Steps (each is skipped when its output already exists; --force redoes it):
  1. caption table   <root>/captions.csv                     src.data.caption_source
  2. vocabulary      outputs/captioning/vocab.json (TRAIN only)  src.data.caption_vocab
  3. token IDs       <root>/tokens/<vocab_hash>/{split}.pt       src.data.caption_dataset
  4. features        <root>/features/<encoder_hash>_<size>/{split}.pt + the 56.04% check
  5. caption EDA     outputs/captioning/eda/                      src.visualization.caption_eda
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.data.caption_dataset import ensure_tokens
from src.data.caption_source import DEFAULT_CONFIG, PARTITIONS, ensure_caption_table, load_config, table_summary
from src.data.caption_vocab import Vocabulary


def ensure_vocab(cfg: dict, table, force: bool = False) -> Vocabulary:
    path = Path(cfg["vocab_file"])
    if path.is_file() and not force:
        vocab = Vocabulary.load(path)
        print(f"Loaded {path}: {len(vocab)} tokens, max_len {vocab.max_len}, fingerprint {vocab.fingerprint()}")
        return vocab
    train = table[table["partition"] == "train"]["cleaned_caption"].tolist()
    vocab = Vocabulary.build(train, cfg["vocab"]["min_freq"], cfg["vocab"]["max_len_percentile"])
    vocab.save(path)
    print(f"Built {path} from {len(train):,} train captions: {len(vocab)} tokens, max_len {vocab.max_len}, "
          f"coverage {vocab.meta['token_coverage']:.2%}, fingerprint {vocab.fingerprint()}")
    return vocab


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", default=None, help="folder for the big files (default: from the config)")
    parser.add_argument("--encoder", default=None, help="scratch_resnet (default) | resnet50 (comparison only)")
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no-features", action="store_true")
    parser.add_argument("--force", action="store_true", help="rebuild every step")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    from src.training.train_scratch_resnet import seed_everything
    cfg = load_config(args.config, root=args.root, smoke=args.smoke)
    seed_everything(cfg["seed"])
    sources = None
    if args.force or not Path(cfg["captions_table"]).is_file() or not args.no_features:
        from src.data.caption_source import load_sources
        sources = load_sources(cfg)
    table = ensure_caption_table(cfg, sources, rebuild=args.force)
    print(table_summary(table).to_string(), "\n")
    vocab = ensure_vocab(cfg, table, force=args.force)
    for split, path in ensure_tokens(cfg, vocab, table, force=args.force).items():
        print(f"tokens {split:<10s} -> {path}")
    if not args.no_features:
        from src.data.caption_features import ensure_features
        ensure_features(cfg, PARTITIONS, args.encoder, args.input_size, args.device, sources, force=args.force,
                        num_workers=args.workers)
    from src.visualization.caption_eda import run_eda
    run_eda(cfg, vocab)


if __name__ == "__main__":
    main()
