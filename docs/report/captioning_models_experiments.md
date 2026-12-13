# Task 2.2 captioning: models, experiments and final selection (Member 4)

> **Status: draft.** The code, configs and tests are done (branch `caption/decoder`). **No result below has been
> measured yet.** Every cell marked *pending* is filled from a specific tracker run (`cub200-captioning`, run
> name given in the table) after `notebooks/captioning_model_launcher.ipynb` has run on Colab. Nothing is to be
> written into a table from memory or estimated (team plan section 7).

Data, vocabulary, features and metrics are Member 3's (`docs/report/captioning_data.md`,
`docs/report/captioning_HANDOFF.md`). This section uses them as they are.

## 1. What the decoder receives

- **Image:** the frozen scratch ResNet's last feature map before pooling, cached once by Member 3:
  512 × 8 × 8 at 128 × 128 (64 grid positions). The encoder is never run during training.
- **Words:** `vocab.json` (1,155 tokens, fingerprint `b8c7177984ad`), captions as 26 token ids:
  `<start>`, up to 24 words, `<end>`, `<pad>`.
- **Training pairs:** every (image, caption) pair once per epoch: 5,092 images × 10 captions = 50,920.

## 2. Models (`src/models/caption_decoder.py`)

Both decoders share every part except **how the image context for the next word is formed**, so a difference in
their scores comes from attention, not from a larger model or another training recipe.

| Part | Both decoders |
|---|---|
| Projection layer | per grid position: Linear(512 → 512) + LayerNorm + ReLU → 64 region vectors *r₁…r₆₄* |
| Initial state | *h₀ = tanh(W_h r̄)*, *c₀ = tanh(W_c r̄)*, with *r̄* the mean of the 64 regions |
| Word embedding | 1,155 × 256 (`<pad>` row fixed at 0) |
| LSTM cell | input = [word embedding; image context] (256 + 512), hidden 512 |
| Output | dropout 0.5, Linear(512 → 1,155) |

| Decoder | Image context at step *t* | Trainable parameters |
|---|---|---:|
| **LSTM baseline** (`lstm`) | *r̄*, the same for every word ("Show and Tell" style) | 4,302,723 |
| **Attention LSTM** (`attention`) | *β_t Σᵢ α_t,i rᵢ*, with *α_t = softmax(wᵀ tanh(W_r rᵢ + W_h h_{t−1}))* and gate *β_t = σ(W_β h_{t−1})* (Xu et al., 2015) | 4,828,292 |

- The projection maps any encoder's channel count to 512, so the same decoder runs on ResNet-50's 2,048 channels
  (5,614,724 parameters: only the projection is larger).
- The gate *β* lets the model turn the image down for words that do not depend on it ("this", "has").

## 3. Training (`src/training/train_caption.py`)

- **Teacher forcing:** input `caption[:, :-1]`, target `caption[:, 1:]`. Cross-entropy per word, `<pad>` ignored.
- **Attention regularizer** (attention decoder only): *λ Σᵢ (1 − Σ_t α_t,i)²*, λ = 1 (Xu et al., 2015, eq. 14).
  It pushes the model to spread its attention over the whole bird during a caption.
- **Optimizer:** Adam, learning rate 4e-4, batch 128, gradient-norm clipping at 5, mixed precision on the GPU.
- **Schedule:** the learning rate is halved when validation CIDEr has not improved for 2 epochs.
  Training stops at 20 epochs, or after 5 epochs without improvement.
- **Validation every epoch** (validation split only; the test split cannot be loaded by the training code):
  - the teacher-forced loss on all 8,990 validation captions;
  - greedy captions for the 899 validation images, scored with Member 3's metrics (BLEU-1–4, ROUGE-L, CIDEr; no
    METEOR because it needs Java and about a minute);
  - the share of distinct captions, to catch a collapse onto one template sentence.
- **`best.pt`** = the epoch with the highest validation CIDEr. It is saved with Member 3's
  `save_decoder_checkpoint`, so it contains `vocab.json` and the features' encoder hash, and Member 3's evaluation
  command reads it without a custom loader.
- **Frozen encoder check:** the SHA-256 of the cached training features is compared before and after training.
  The run stops with an error if they differ. The decoder holds no encoder weights.
- **Logged for every run** (shared tracker): the config, git commit, encoder SHA-256, `splits.csv` SHA-256,
  vocabulary fingerprint, input size, seed, features folder, per-epoch curves, best epoch, and the run folder on Drive.

## 4. Decoding

- **Greedy:** the most likely word at each step, until `<end>` or 25 ids.
- **Beam search (k):** keeps the *k* most likely partial captions per image. A caption that has emitted `<end>` keeps
  its score and competes with the unfinished ones. Final ranking: total log-probability / length^α, α = 0 (plain
  log-probability) unless a run says otherwise.
- `<pad>` and `<start>` can never be generated.
- Unit tests check that beam search with k = 1 equals greedy, that a batch gives the same captions as one image at a
  time, and that a beam as wide as the search space finds the same caption as trying every caption.

## 5. Experiments

Each experiment changes **one** setting. All are chosen and compared on **validation**.

| Run (`caption/m4/...`) | Config | Changes | Purpose |
|---|---|---|---|
| `lstm-baseline` | `caption_lstm.yaml` | (baseline) | the requirement's LSTM baseline |
| `attention` | `caption_attention.yaml` | decoder: attention | the improved decoder |
| `attention-224` | `caption_attention_224.yaml` | features: scratch ResNet at 224 (14 × 14) | 128 vs 224 grid |
| `attention-resnet50` | `caption_attention_resnet50.yaml` | encoder: ImageNet ResNet-50 at 224 (2048 × 7 × 7) | **pretrained comparison only** |
| greedy vs beam 3 vs beam 5 | evaluation flag | decoding only | decoding comparison |

### Results (validation, 899 images)

The constant-caption baseline is in every table (Member 3's rule, `DECISIONS.md` 2026-12-08). One fixed sentence
scores BLEU-4 0.569 and CIDEr 0.393 on validation, so BLEU alone cannot show that a model uses the image.

| Run | Decoding | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | CIDEr | Unique | Avg. length | Tracker run |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline/constant` (Member 3) | — | 0.876 | 0.569 | 0.700 | 0.337 | 0.393 | 0.1% | — | `caption/m3/baseline/constant/validation` |
| `baseline/nearest-train-image` (Member 3) | — | 0.707 | 0.204 | 0.462 | 0.251 | 0.171 | 88.4% | — | `caption/m3/baseline/nearest-train-image/validation` |
| `lstm-baseline` | greedy | *pending* | | | | | | | |
| `lstm-baseline` | beam 3 | *pending* | | | | | | | |
| `attention` | greedy | *pending* | | | | | | | |
| `attention` | beam 3 | *pending* | | | | | | | |
| `attention` | beam 5 | *pending* | | | | | | | |
| `attention-224` | greedy | *pending* | | | | | | | |
| `attention-resnet50` (pretrained comparison) | greedy | *pending* | | | | | | | |

*Pending:* training curves (`curves.png` per run), attention heatmaps and attention entropy
(`outputs/captioning/figures/caption__m4__attention/attention_validation.png`).

## 6. Final selection rule (written before the runs)

Among the **main-encoder** runs (scratch ResNet; the ResNet-50 run is excluded, team plan section 7), and over every
decoding tried on validation, take the highest **validation CIDEr**. If two are within 0.01 CIDEr, take the one with
more distinct captions. The test split is scored **once**, for that model and decoding, with
`caption_evaluate --split test --final`. The choice is recorded in `DECISIONS.md`.

Why CIDEr: it weights each n-gram by how rare it is across the references (TF-IDF), so the template phrases that
nearly every CUB image shares count for little. It is the metric the constant caption games least, relative to
humans (`docs/report/captioning_data.md`).

| Final model | Decoding | Test BLEU-4 | Test METEOR | Test CIDEr | Unique | Tracker run |
|---|---|---:|---:|---:|---:|---|
| *pending* | | | | | | `caption/m4/final/test` |

## 7. Failures and limitations (Member 4)

- *Pending: what did not work in the runs (to be filled from the tracker, failed runs included).*
- **One view per image.** The features are cached from one center crop, so the decoder never sees augmented images.
  This is the price of a frozen, cached encoder.
- **Selection without METEOR.** The per-epoch selection uses CIDEr without METEOR. The full scoring, with METEOR,
  runs once on `best.pt`.
- **Beam search and templates.** Beam search favors high-probability sentences, and in CUB those are the template
  sentences. We therefore compare greedy and beam on the distinct-caption share as well as on BLEU.

## References

- K. Xu et al., "Show, Attend and Tell: Neural Image Caption Generation with Visual Attention", ICML 2015.
- O. Vinyals et al., "Show and Tell: A Neural Image Caption Generator", CVPR 2015.
