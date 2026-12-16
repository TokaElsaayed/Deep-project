# Task 2.2 captioning: models, experiments and final selection (Member 4)

> **Status: results in.** Every number below comes from one Colab run of
> `notebooks/captioning_model_launcher.ipynb` at commit `29ff4ef` (T4 GPU). The source of each number is
> `outputs/captioning/runs.csv`, the score folders `outputs/captioning/scores/caption__m4__*/`, and the training
> records `outputs/captioning/training/m4/<run>/` (history.csv, curves.png, summary.json, config.yaml).
> Tracker: experiment `cub200-captioning`, run names in the tables.

Data, vocabulary, features and metrics are Member 3's (`docs/report/captioning_data.md`,
`docs/report/captioning_HANDOFF.md`). This section uses them as they are.

## 1. What the decoder receives

- **Image:** the frozen scratch ResNet's last feature map before pooling, cached once by Member 3:
  512 × 8 × 8 at 128 × 128 (64 grid positions). The encoder is never run during training.
- **Words:** `vocab.json` (1,155 tokens, fingerprint `b8c7177984ad`), captions as 26 token ids:
  `<start>`, up to 24 words, `<end>`, `<pad>`.
- **Training pairs:** every (image, caption) pair once per epoch: 5,092 images × 10 captions = 50,920.

## 2. Models (`src/models/caption_decoder.py`)

The decoders differ in **how the image context for the next word is formed**. Two things come with that change: the
attention decoder has 12% more parameters, and its training adds the attention regularizer (section 3). A difference
in their scores therefore measures attention *together with* its regularizer, not attention alone.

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
- **Attention regularizer** (attention decoder only): *λ · meanᵢ (1 − Σ_t α_t,i)²*, λ = 1, after Xu et al. (2015,
  eq. 14). It pushes the model to spread its attention over the whole image during a caption.
  - **Difference from the paper:** our code averages over the grid positions and the paper sums over them. On the
    8 × 8 grid, our λ = 1 equals λ = 1/64 in the paper's form.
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

The "Changes" column gives each run's difference and the run it is compared with. All are chosen and compared on **validation**.

| Run (`caption/m4/...`) | Config | Changes | Purpose |
|---|---|---|---|
| `lstm-baseline` | `caption_lstm.yaml` | (baseline) | the requirement's LSTM baseline |
| `attention` | `caption_attention.yaml` | vs `lstm-baseline`: attention, with its regularizer (λ = 1) | the improved decoder |
| `attention-224` | `caption_attention_224.yaml` | vs `attention`: scratch ResNet features at 224 (14 × 14) | 128 vs 224 grid |
| `attention-resnet50` | `caption_attention_resnet50.yaml` | vs `attention-224`: ImageNet ResNet-50 (2048 × 7 × 7) | **pretrained comparison only** |
| greedy vs beam 3 vs beam 5 | evaluation flag | decoding only | decoding comparison |

### Results (validation, 899 images)

The constant-caption baseline is in every table (Member 3's rule, `DECISIONS.md` 2026-12-08). One fixed sentence
scores BLEU-4 0.569 and CIDEr 0.393 on validation, so BLEU alone cannot show that a model uses the image.

| Run | Decoding | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | CIDEr | Unique | Avg. length | Tracker run |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline/constant` (Member 3) | — | 0.876 | 0.569 | 0.700 | 0.337 | 0.393 | 0.1% | — | `caption/m3/baseline/constant/validation` |
| `baseline/nearest-train-image` (Member 3) | — | 0.707 | 0.204 | 0.462 | 0.251 | 0.171 | 88.4% | — | `caption/m3/baseline/nearest-train-image/validation` |
| `baseline/human` (Member 3) | — | 0.736 | 0.239 | 0.484 | 0.271 | 0.234 | 100% | 16.3 | `caption/m3/baseline/human/validation` |
| `lstm-baseline` | greedy | 0.895 | 0.505 | 0.628 | 0.320 | 0.471 | 35.5% | 13.3 | `caption/m4/lstm-baseline-greedy/validation` |
| `lstm-baseline` | beam 3 | 0.918 | 0.657 | 0.743 | 0.386 | 0.734 | 7.2% | 12.0 | `caption/m4/lstm-baseline-beam3/validation` |
| `lstm-baseline` | beam 5 | 0.919 | 0.657 | 0.743 | 0.387 | **0.736** | 7.1% | 12.0 | `caption/m4/lstm-baseline-beam5/validation` |
| `attention` | greedy | 0.908 | 0.573 | 0.668 | 0.333 | 0.519 | 16.1% | 12.6 | `caption/m4/attention-greedy/validation` |
| `attention` | beam 3 | 0.914 | 0.664 | 0.742 | 0.385 | 0.714 | 3.8% | 12.0 | `caption/m4/attention-beam3/validation` |
| `attention` | beam 5 | 0.914 | 0.663 | 0.741 | 0.385 | 0.716 | 3.9% | 12.0 | `caption/m4/attention-beam5/validation` |
| `attention-224` | greedy | 0.910 | 0.548 | 0.660 | 0.338 | 0.535 | 27.3% | 13.4 | `caption/m4/attention-224-greedy/validation` |
| `attention-224` | beam 3 | 0.918 | 0.663 | 0.744 | 0.388 | 0.734 | 5.2% | 12.0 | `caption/m4/attention-224-beam3/validation` |
| `attention-resnet50` (pretrained comparison) | greedy | 0.907 | 0.513 | 0.643 | 0.331 | 0.502 | 43.4% | 13.6 | `caption/m4/attention-resnet50-greedy/validation` |
| `attention-resnet50` (pretrained comparison) | beam 3 | 0.921 | 0.663 | 0.746 | 0.394 | 0.774 | 10.1% | 12.0 | `caption/m4/attention-resnet50-beam3/validation` |

Unique = share of distinct captions among the 899. Chart: `outputs/captioning/figures/caption__m4__final/comparison_validation.png`.

![Figure 5.1: every decoder and decoding setting on validation, with the reference rows.](../../outputs/captioning/figures/caption__m4__final/comparison_validation.png)

*Figure 5.1: every decoder and decoding setting on validation, with the reference rows.*

**Training** (`outputs/captioning/training/m4/<run>/curves.png`; best epoch = highest validation CIDEr of greedy captions):

| Run | Epochs run | Best epoch | Val. loss at best | Val. CIDEr (greedy) at best |
|---|---:|---:|---:|---:|
| `lstm-baseline` | 16 | 11 | 1.841 | 0.470 |
| `attention` | 8 | 3 | 2.001 | 0.519 |
| `attention-224` | 10 | 5 | 1.912 | 0.535 |
| `attention-resnet50` | 13 | 8 | 1.861 | 0.501 |

Every run passed the frozen-encoder check (cached features unchanged after training). In epoch 1 every run wrote
fewer than 6% distinct captions (the trainer warns of a collapse below 10%), in epoch 2 between 7.3% and 10.3%, and
from epoch 3 on always more than 12.5%.

![Figure 5.2: LSTM baseline (the final model) per epoch: training vs validation loss, validation BLEU-4 and CIDEr, and the share of distinct captions; dashed line = best epoch.](../../outputs/captioning/training/m4/lstm-baseline/curves.png)

*Figure 5.2: LSTM baseline (the final model) per epoch: training vs validation loss, validation BLEU-4 and CIDEr, and the share of distinct captions; dashed line = best epoch.*

![Figure 5.3: the same curves for the attention LSTM.](../../outputs/captioning/training/m4/attention/curves.png)

*Figure 5.3: the same curves for the attention LSTM.*

### What the results show

1. **Every decoder beats the constant caption on CIDEr** (0.47-0.77 against 0.39), so the captions depend on the
   image. On BLEU-4 the greedy LSTM (0.505) is *below* the constant caption (0.569): BLEU alone would rank the
   one-sentence baseline above a model that looks at the image.
2. **Attention helps with greedy decoding** (CIDEr 0.519 against 0.471), but not with beam search (0.714 against
   0.734), and it writes fewer distinct captions (16.1% against 35.5% greedy).
3. **Beam search trades variety for score.** It raises CIDEr by about +0.2 for every decoder, and cuts the distinct
   captions to 4-10%. The most likely sentences in CUB are the templates ("this bird has wings that are brown and has a
   white belly"), and beam search finds them. Beam 5 changes almost nothing against beam 3 (±0.003 CIDEr).
4. **224 features: a worse classifier, slightly better captions.** At 224 the scratch encoder's species accuracy drops
   from 56.0% to 35.6% (Member 3's check), yet the attention decoder gains CIDEr (greedy 0.535 against 0.519;
   beam 3 0.734 against 0.714). The 14 × 14 grid gives attention four times more positions; species identity and
   colour/part description are not the same skill.
5. **The pretrained ResNet-50 gives the best captions** (beam 3 CIDEr 0.774, and the most variety: 10.1% beam,
   43.4% greedy). It shows what a stronger encoder would add; it is a comparison only and is excluded from the choice.
6. **Model scores above human agreement are not "better than humans".** One human caption scored against the other 9
   gets CIDEr 0.234; the decoders get 0.47-0.77 by writing the short, frequent phrasing that most references share.

### Attention (`outputs/captioning/figures/caption__m4__attention/attention_validation.png`)

- **Attention entropy 0.956** on validation (1.0 = uniform over the 8 × 8 grid): averaged over all words, the
  attention is close to uniform.
- The heatmaps show where it is not: the weight concentrates on the bird's body at the word just before a colour
  ("a" in "a black crown") and on the wing for "wings" / "brown". Function words ("this", "has", "and") get flat
  maps, which is what the gate β is for.
- With a near-uniform average, the attention context is close to the mean feature that the LSTM baseline already
  uses, which is consistent with the small difference between the two decoders.
- The regularizer may contribute. For a caption of a given length, its penalty is smallest when every position gets
  the same total attention, and uniform weights do exactly that. We did not train without it, so we cannot say how much it matters.

![Figure 5.4: attention heatmaps per generated word (attention LSTM, greedy, validation photos).](../../outputs/captioning/figures/caption__m4__attention/attention_validation.png)

*Figure 5.4: attention heatmaps per generated word (attention LSTM, greedy, validation photos).*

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
| `lstm-baseline` (best epoch 11) | beam 3 | **0.669** | **0.397** | **0.775** | 1.9% | `caption/m4/final/test` |

**Choice, by the rule.** Without ResNet-50, the highest validation CIDEr is `lstm-baseline` beam 5 (0.7364).
Within 0.01 of it: `attention-224` beam 3 (0.7344) and `lstm-baseline` beam 3 (0.7342). The most distinct captions
among the three: `lstm-baseline` beam 3 (7.23%, against 7.12% and 5.23%). Test scored once, 5,794 images.

**Test, with the reference rows** (all from `runs.csv`, test split):

| Run | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | CIDEr | Unique |
|---|---:|---:|---:|---:|---:|---:|
| `baseline/constant` | 0.874 | 0.576 | 0.706 | 0.344 | 0.405 | 0.02% |
| `baseline/human` | 0.738 | 0.236 | 0.484 | 0.271 | 0.233 | 99.2% |
| `baseline/nearest-train-image` | 0.714 | 0.209 | 0.465 | 0.253 | 0.173 | 52.7% |
| `benchmark/blip-base-zeroshot` (pretrained) | 0.432 | 0.075 | 0.323 | 0.131 | 0.034 | 25.0% |
| **`caption/m4/final`** (LSTM, beam 3) | **0.916** | **0.669** | **0.750** | **0.397** | **0.775** | 1.9% |

**What the final model writes** (`outputs/captioning/scores/caption__m4__final/test_scores.json`): 109 distinct
captions for 5,794 images, 40 distinct words, average 12.0 words; 99.7% of its captions occur word for word among
the training captions; the most common one, "this bird has wings that are brown and has a white belly" (which is the
constant baseline's sentence), is written for 25.1% of the images. The model has learned to pick a template and
fill in the wing and belly colours from the image. That is enough for CIDEr 0.775 against 0.405 for the fixed
sentence, but it is a narrow description of the bird.

![Figure 6.1: final model on test photos picked at random (seed 42): generated caption and reference captions.](../../outputs/captioning/figures/caption__m4__final/examples_test.png)

*Figure 6.1: final model on test photos picked at random (seed 42): generated caption and reference captions.*

![Figure 6.2: final model, best test photos by per-image CIDEr.](../../outputs/captioning/figures/caption__m4__final/best_test.png)

*Figure 6.2: final model, best test photos by per-image CIDEr.*

![Figure 6.3: final model, worst test photos by per-image CIDEr.](../../outputs/captioning/figures/caption__m4__final/worst_test.png)

*Figure 6.3: final model, worst test photos by per-image CIDEr.*

## 7. Failures and limitations (Member 4)

- **Template captions.** The final model (beam 3) writes 1.9% distinct captions on test. Greedy decoding gives
  more variety (35.5% on validation) for a much lower CIDEr. The selection rule, fixed before the runs, takes the
  CIDEr and so takes beam search; the variety cost is reported next to it rather than hidden.
- **Attention barely focuses** (entropy 0.956). The attention decoder did not beat the LSTM baseline under beam
  search, and stopped early (best epoch 3 of 8).
- **Noisy selection signal.** Validation CIDEr of greedy captions jumps by up to 0.14 between epochs while the
  validation loss falls smoothly (`attention-224`: 0.393 at epoch 4, 0.535 at epoch 5). Early stopping on it (patience 5)
  ended the attention run while its validation loss was still improving.
- **First Colab run.** The scoring cells stopped on Member 3's comparison chart (at most 8 runs per chart) after
  each score had been saved. The launcher was fixed (`29ff4ef`: scores with `--no-figures`, one chart of chosen
  runs) and every run was repeated from scratch; the numbers above are from that second run, which reproduced the
  first one exactly (fixed seed).
- **One view per image.** The features are cached from one center crop, so the decoder never sees augmented images.
  This is the price of a frozen, cached encoder.
- **No Transformer decoder.** The requirements suggest comparing an LSTM, an attention LSTM and a small Transformer
  decoder; only the two LSTM decoders were built. A Transformer cross-attending to the 8 × 8 grid is the next decoder to try.
- **Selection without METEOR.** The per-epoch selection uses CIDEr without METEOR. The full scoring, with METEOR,
  runs once on `best.pt`.
- **Beam search and templates.** Beam search favors high-probability sentences, and in CUB those are the template
  sentences. We therefore compare greedy and beam on the distinct-caption share as well as on BLEU.

## 8. Team contributions (Member 4's line)

Member 4: the projection layer, the LSTM baseline and the attention LSTM; greedy and beam search; the training loop with
validation-CIDEr selection, resume and the frozen-feature check; the 4 decoder configs; the attention heatmaps and
entropy; the single-photo caption predictor; the experiments and the final selection; the Colab launcher; and the tests
(`tests/test_caption_decoder.py`, `tests/test_caption_training.py`).

## References

- K. Xu et al., "Show, Attend and Tell: Neural Image Caption Generation with Visual Attention", ICML 2015.
- O. Vinyals et al., "Show and Tell: A Neural Image Caption Generator", CVPR 2015.
- A. Vaswani et al., "Attention Is All You Need", NeurIPS 2017 (the Transformer decoder, not tried here; section 7).
- Metrics (BLEU, ROUGE-L, METEOR, CIDEr), BLIP and pycocoevalcap: references in `docs/report/captioning_data.md`.
