# Task 2.2 captioning: handoff from Member 3 (data + evaluation) to Member 4 (model + training)

Everything below is on branch `caption/data-eval`, tested locally on CPU (all 26 captioning unit tests pass).
On Colab, run it with `notebooks/captioning_data_launcher.ipynb`.
The reasons behind each choice are in `docs/report/captioning_data.md`.

## 1. Data in 6 lines

```python
from src.data.caption_source import load_config
from src.data.caption_dataset import make_caption_loader, references
from src.data.caption_vocab import Vocabulary

cfg = load_config(root="/content/drive/MyDrive/dl_project")          # configs/caption_data.yaml
vocab = Vocabulary.load(cfg["vocab_file"])                           # outputs/captioning/vocab.json (committed)
feats = cfg["features_dir"] / "c9f97ff032a5_128"                     # scratch ResNet, 128x128
train = make_caption_loader("train", cfg, feats / "train.pt", batch_size=64, mode="all_pairs")
val = make_caption_loader("validation", cfg, feats / "validation.pt", batch_size=128, mode="images")
val_refs = references(cfg, "validation")                             # {image_id: [10 reference captions]}
```

- **Prepare everything once:** `python -m src.data.caption_prepare --root <Drive>/dl_project`. It builds:
  - the caption table,
  - `vocab.json`,
  - the token IDs,
  - the features.

  It also runs the 56.04% check and the EDA. Each step is skipped if its output already exists.
- **Images per split:** train 5,092 · validation 899 · test 5,794, exactly `outputs/eda/splits.csv`.
  - All 11,785 images have exactly 10 captions: 117,850 in total.
  - The 8 grayscale photos are **kept**: their captions are still correct, and the encoder sees them as RGB, as in Task 1.

### Batches

| `mode` | One item = | Items per epoch (train) | Keys |
|---|---|---:|---|
| `all_pairs` | one (image, caption) pair | 50,920 | `features`, `caption`, `image_id`, `image_index` |
| `sample_one` | one image + one random caption of it | 5,092 | same |
| `images` | one image, no caption (for generation and scoring) | 5,092 | `features`, `image_id`, `image_index` |

| Key | Shape | Type | Notes |
|---|---|---|---|
| `features` | `[B, 512, 8, 8]` | float32 | the scratch ResNet's last map **before** pooling (stored as float16 on disk) |
| `caption` | `[B, 26]` | long | `<start> w1 … wn <end> <pad> …` |

For teacher forcing: `inputs = caption[:, :-1]`, `targets = caption[:, 1:]`, and `CrossEntropyLoss(ignore_index=vocab.pad)`.

## 2. Vocabulary (`outputs/captioning/vocab.json`, the agreed format)

| | Value | Why |
|---|---|---|
| Special tokens | `<pad>` 0, `<start>` 1, `<end>` 2, `<unk>` 3 | fixed by the team contract |
| Built from | **train captions only** (50,920) | validation and test never influence the model |
| `min_freq` | 5, giving **1,155 tokens** | covers 99.49% of train word occurrences; min_freq 1 would need 3,775 tokens for the last 0.5% (mostly typos and one-off words). See `outputs/captioning/eda/vocab_coverage.png` |
| `max_len` | **26** = 24 words + `<start>` + `<end>` | 24 = 95th percentile of train caption length; 5.0% of train captions are cut (`<end>` is kept) |
| Tokenizer | `tokenize()`: lowercase, words of letters (inner apostrophe kept), punctuation and digits dropped | the same regex Task 1.1's EDA used |
| Fingerprint | `b8c7177984ad` | names the token cache folder, so tokens from different vocabularies never mix |

- **Converting:** `vocab.encode(text) -> ids` (length 26) and `vocab.decode(ids) -> text`. Decoding stops at `<end>` and skips `<start>`/`<pad>`.
- **Save `vocab.json` with every decoder checkpoint**, because inference needs it.

## 3. Encoder features (frozen, cached)

| Folder under `<root>/features/` | Encoder | Input | Map | Use |
|---|---|---|---|---|
| `c9f97ff032a5_128/` | scratch ResNet (`outputs/baseline/best.pth`, SHA-256 `c9f97ff032a5…`) | 128 | 512×8×8 | **main** |
| `c9f97ff032a5_224/` | scratch ResNet | 224 | 512×14×14 | 128 vs 224 comparison (launcher section 7); own head: val 35.71%, test 35.61% |
| `resnet50-11ad3fa6_224/` (name from the torchvision weights file) | ImageNet ResNet-50 | 224 | 2048×7×7 | **pretrained comparison only** (team plan section 7; launcher section 7) |

- The grid is **8×8 at 128, not 4×4** as the requirements guessed. The stem has stride 2 and 3 more stages each halve it: 128/16 = 8.
  - That is 64 positions to attend over, enough for attention at 128.
- **Sanity check that ran:** the encoder's own Task 1 head (average pool + fc) applied to the cached features gives:
  - validation **53.39%**, exactly the checkpoint's `best_val_accuracy`;
  - test **56.02%** (3,246 of 5,794 correct).

  56.02% is exactly Task 1's float32 result for this checkpoint (`docs/report/bug_postmortem.md`: stride 2, mixed precision off, 3,246 correct). The reported 56.04% (3,247) was measured with mixed precision on.
  - Re-extracting in float32 also gives 3,246, so the float16 storage changes no prediction.
  - The extractor stops with an error if test is more than 0.1 points away from 56.04% (`encoder.accuracy_tolerance: 0.001` in the config). The measured value is written to `features_report.json` before it stops, and printed as `Reference check OK/FAILED`.
- **Preprocessing:** `get_encoder_transform(size)` in `src/data/caption_features.py` is Task 1's evaluation pipeline. For 128 it is: short side → 144, center crop 144, center crop 128, train mean/std. A unit test checks it is identical to `make_transforms()`.
- **Frozen:** `FrozenEncoder` sets `requires_grad=False`, and its `train()` always keeps BatchNorm in eval mode.
  - `weights_fingerprint(encoder)` gives a hash of all weights. Compare it before and after training (team plan section 7).
  - A unit test runs an optimizer step that includes the encoder and checks the hash is unchanged.
- **No augmentation:** a cached feature is one fixed center-cropped view of the image.
- **End-to-end on one new photo (the CLI predict):**
  ```python
  from src.data.caption_features import load_encoder, get_encoder_transform
  enc = load_encoder("scratch_resnet", cfg["encoder"]["checkpoint"], device)
  feats = enc(get_encoder_transform(128)(pil_image).unsqueeze(0).to(device))   # [1, 512, 8, 8]
  ```
  This is exactly how the cached features were made.

## 4. Scoring a model

```python
import json
json.dump({image_id: caption_text, ...}, open("preds.json", "w"))   # one generated caption per image
```
```bash
python -m src.evaluation.caption_metrics score --predictions preds.json --split validation --run caption/m4/lstm-greedy
python -m src.visualization.caption_figures examples --predictions preds.json --split validation --run caption/m4/lstm-greedy
python -m src.visualization.caption_figures compare --split validation
```

- **In Python:** `evaluate(preds, refs) -> {"bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "meteor", "cider", "n_images"}`.
  - Add `per_image=True` for a per-image table.
  - `diagnostics(preds, train_captions)` gives the unique-caption share, average length, words used and the copied-from-train share.
- **Each caption is scored against all 10 references of its image.**
- **Normalization:** the predictions and references go through the same normalization (lowercase, the vocabulary tokenizer, grey → gray). The same function is used for BLIP.
- **Validation vs test references:**
  - Validation references are cleaned (Task 1.1). Pick the model, epoch and beam size on validation.
  - Test references are raw (Task 1.1 policy). Score the test split **once**, for the final model.
- **Where results go:** `score_and_record` appends to `outputs/captioning/runs.csv` and writes `outputs/captioning/scores/<run>/`. Pass `tracker=` to log the scores too.

## 5. Reference points (no model trained), and a warning about CUB captions

The scores below come from `outputs/captioning/baselines.json` and `outputs/captioning/runs.csv`. They use the same metrics and the same normalization as the models.

| Run (validation, 899 images) | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | CIDEr | Unique captions |
|---|---:|---:|---:|---:|---:|---:|
| `baseline/constant`: the most frequent train caption for every image | 0.876 | **0.569** | 0.700 | 0.337 | **0.393** | 0.1% (1 caption) |
| `baseline/human`: caption 1 vs the other 9 of the same image | 0.736 | 0.239 | 0.484 | 0.271 | 0.234 | 100% |
| `baseline/nearest-train-image`: caption 1 of the train image with the closest pooled encoder feature | 0.707 | 0.204 | 0.462 | 0.251 | 0.171 | 88.4% |

On test (5,794 images) all three are within ±0.01 of these numbers: constant 0.576 BLEU-4 / 0.405 CIDEr, human 0.236 / 0.233, nearest 0.209 / 0.173.

**Warning: one fixed sentence beats humans on every metric.** The constant caption is "this bird has wings that are brown and has a white belly". It is not a scoring bug: CUB's captions contain many **template sentences**.
- 11.3% of train captions occur 10 or more times word for word. This one alone occurs 519 times.
- "this bird has wings that are" is in the references of 62% of validation images.

N-gram metrics reward that phrasing, and BLEU-4 rewards it most. A decoder that **collapses to one generic sentence will look good**, but it is useless. Therefore:
- Always report **unique captions**, average length and **CIDEr** next to BLEU (`diagnostics()` does this). Show the constant baseline in every results table.
- Expect a well-trained LSTM to learn the templates too. A high BLEU-4 with a low unique share is mode collapse, not success. Use the risk table's fallback (team plan section 10).
- "Human" is not an upper bound here. Humans describe different parts of the bird, so they agree with each other less than the template does.
- The **nearest-train-image** baseline is the fair bar for "uses the image". Beam search will push towards the templates, so compare greedy vs beam on unique share as well as on BLEU.

## 6. Rules we agreed on

- Choose everything on **validation**. Use **test** once per final model.
- **Never edit** these shared files:
  - `vocab.json`,
  - the features,
  - `splits.csv`.

  If you need a different vocabulary, build it with a new `min_freq` (`--force` in a smoke copy first). It gets a new fingerprint, so caches never mix. Record it in `DECISIONS.md`.
- **Every script takes `--smoke`** (128 images, CPU, about 1 minute).
