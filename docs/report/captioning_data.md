# Task 2.2 captioning: data, evaluation and benchmark (Member 3, report draft)

Report sections owned by Member 3 (team plan, section 1). Every number below comes from a committed file, named next to it.
Code: `src/data/caption_*.py`, `src/evaluation/caption_*.py`, `src/visualization/caption_*.py`. Tests: `tests/test_caption*.py`.

## 1. Data

### 1.1 From descriptions to captions

| Step | What | Why |
|---|---|---|
| Split | Images come only from `outputs/eda/splits.csv` (SHA-256 `c16c89bc…`): 5,092 train · 899 validation · 5,794 test. | The same split as Task 1 and colorization, with the 2 removed training duplicates still removed. The split is **by image**, so no caption of a test image is ever seen in training. |
| One caption per row | Each `description` is split on new lines with Task 1.1's `split_description`. Blank lines are dropped. | Every image has exactly **10** captions: 117,850 in total, Task 1.1's 117,880 minus the 3 removed images (`outputs/captioning/eda/findings.md`). |
| Cleaning | Train and validation captions go through Task 1.1's `_clean_caption`: 6 reviewed typo fixes, adjacent repeated words, grey → gray. **Test captions stay raw.** | The same text as Task 1.1's `clean_captions.csv`, with no second cleaning (team plan section 2). The references we are scored against are never edited. Changed: 8,223 train and 1,523 validation captions; 0 test captions. |
| Grayscale photos | The 8 grayscale images are **kept**. | Unlike colorization, their captions are still correct, and the encoder sees them as RGB, exactly as in Task 1. |

The caption table is rebuilt from the Hugging Face `description` column without decoding images (`src/data/caption_source.py`).
- When Task 1.1's `clean_captions.csv` exists, `check_against_task1` compares the two and fails if any caption differs.

### 1.2 Tokenization and vocabulary (`outputs/captioning/vocab.json`)

![](../../outputs/captioning/eda/vocab_coverage.png)

- **Tokenizer:** lowercase, then keep words made of letters (an inner apostrophe is kept: `bird's`). Punctuation and digits are dropped.
  - It is the regex Task 1.1's EDA used to count words, so EDA statistics and the model see the same tokens.
  - The replacement character `�` (56 captions) can never become a token.
- **Built from the train captions only** (50,920 captions, 777,988 words, 3,771 word types), so validation and test words cannot influence the model.
- **`min_freq` = 5 → 1,155 tokens** (with `<pad>`, `<start>`, `<end>`, `<unk>` = 0, 1, 2, 3).
  - It covers **99.49%** of train word occurrences, and 6.4% of train captions contain at least one `<unk>`.
  - 1,736 word types occur only once. Keeping every word (min_freq 1) would triple the output layer (3,775 tokens) to cover the last 0.51%. Those are mostly typos and one-off words (`minuscule`, `creating`) with too few examples to learn.
  - The curve flattens after 5: min_freq 10 would remove another 343 tokens but put `<unk>` in 9.5% of captions (`outputs/captioning/eda/cutoff_table.csv`).
- **Coverage outside train:**
  - validation 99.43% of tokens;
  - test 99.39% after the metric normalization (grey → gray). On raw test it is 98.26%, because 8,915 raw test references spell "grey".

  The remaining unknown test words are mostly Task 1.1's known typos (`bil`, `supercillary`, `beek`).

### 1.3 Maximum length

![](../../outputs/captioning/eda/caption_lengths.png)

- **Train captions are 15.3 words on average** (median 14, range 1–66), and 90/95/99% are at most 21/24/32 words.
  - Very few captions are shorter than 10 words, and there is a sharp peak at 12. This suggests the annotators were asked for a minimum length.
- **`max_len` = 26** = the 95th percentile (24 words) + `<start>` + `<end>`.
  - 5.0% of train captions are cut. `<end>` is always kept, so the model still learns to stop.
  - A longer limit would mostly add padding for the other 95%.

### 1.4 Visual features (frozen encoder, cached)

- **Encoder:** the Task 1 scratch ResNet (`outputs/baseline/best.pth`, SHA-256 `c9f97ff0…`, epoch 91) without its pooling and classifier.
  - The features are the **last feature map before global pooling**, 512 × 8 × 8 at 128 × 128. That is 64 spatial positions for attention.
  - The requirements expected 4 × 4. The real grid is 8 × 8 because the stem has stride 2 and only 3 later stages halve the resolution: 128 / 16 = 8.
- **Preprocessing:** exactly the encoder's Task 1 evaluation pipeline (`get_encoder_transform`): short side 144 → center crop 144 → center crop 128 → train-split mean/std. A unit test checks it is identical to Task 1's transform.
- **Frozen:** no gradients, and BatchNorm is locked in eval mode. A weight fingerprint (SHA-256 of all weights) is identical before and after extraction. A unit test runs an optimizer step that includes the encoder and checks nothing changes.
- **Cached once to disk** (float16, `features/<encoder_hash>_<size>/{split}.pt`). Since the encoder is frozen, its output never changes, so running it every epoch would only waste GPU time.
- **Check before use:** the encoder's own Task 1 head (average pool + fc) applied to the cached features gives (`features_report.json`):
  - validation 53.39%, exactly the checkpoint's stored `best_val_accuracy`;
  - test 56.02%, 3,246 of 5,794 correct.

  This equals Task 1's float32 result for this checkpoint (`docs/report/bug_postmortem.md`: stride 2, mixed precision off, 3,246 correct). The reported 56.04% (3,247) used mixed precision. A float32 re-extraction gives the same 3,246, so float16 storage changes no prediction. The extractor refuses features that miss 56.04% by more than 0.1 points (`encoder.accuracy_tolerance: 0.001` in `configs/caption_data.yaml`; about 6 of 5,794 images) and writes the measured value to `features_report.json` either way: this is the guard against the Milestone 1 stride bug.
- **No augmentation:** a cached feature corresponds to one fixed view of the image. Random crops would need the encoder in every epoch, which is exactly what caching avoids.
- **Comparisons** (decoder retrained on cached features, so cheap):
  - the scratch ResNet at 224 (512 × 14 × 14; the encoder was trained at 128, so objects appear at a scale it never saw). Its own head drops to validation 35.71% and test 35.61%, so the 14 × 14 grid is finer but its features are much weaker;
  - the ImageNet ResNet-50 at 224 (2048 × 7 × 7), labelled **pretrained comparison only**.

### 1.5 Training pairs

`CaptionDataset` offers 3 modes:
- `all_pairs`: each of the 10 captions is its own example, 50,920 per epoch;
- `sample_one`: one random caption per image per epoch;
- `images`: features only, for generation.

The choice between them is Member 4's, made on validation.

## 2. Evaluation

### 2.1 Protocol

- **One caption per image**, scored against **all 10 references** of that image, with pycocoevalcap (the COCO caption evaluation code).
- **One normalization for every system:** lowercase, the vocabulary tokenizer, grey → gray. It applies to the predictions and the references of our models and of BLIP alike.
  - Without grey → gray, a model trained on cleaned captions (always "gray") would be penalized against raw test references that say "grey". That would measure spelling, not captioning.
- **Splits:** model selection on validation. The test split is used once per final model.

### 2.2 The metrics (all higher is better)

| Metric | What it is | What it measures | Weakness on CUB |
|---|---|---|---|
| BLEU-1…4 | Clipped n-gram **precision** against the references (geometric mean over 1…n-grams) × brevity penalty. Corpus-level. | Right words (BLEU-1) and right short phrases (BLEU-4). | Rewards stock phrases; see 2.3. |
| ROUGE-L | F-score (β = 1.2) of the **longest common subsequence**: precision and recall, each the maximum over the references. | Word order shared with a reference, gaps allowed. Recall-weighted. | Long common prefixes such as "this bird has" are cheap matches. |
| METEOR | Word alignment with exact, stem, synonym and paraphrase matches. Harmonic mean weighted to recall, with a fragmentation penalty. | Meaning-level word overlap; best sentence-level agreement with people among these. | Needs Java. |
| CIDEr (pycocoevalcap computes CIDEr-D) | TF-IDF weighted 1…4-gram cosine similarity to each reference, × 10, with clipping and a length penalty (σ = 6). IDF comes from the evaluated split's references. | **Distinctive** content: n-grams most images share get little weight. | Still rewards templates partly (2.3). |
| Diagnostics | Unique captions, average length, words used, share copied verbatim from train. | Whether the model says different things for different birds. | Not a similarity score. |

### 2.3 Reference points, and why BLEU alone misleads on CUB

`outputs/captioning/baselines.json`, `outputs/captioning/runs.csv`, `outputs/captioning/figures/comparison_validation.png`.

| Test split (5,794 images) | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | CIDEr | Unique captions |
|---|---:|---:|---:|---:|---:|---:|
| Constant: "this bird has wings that are brown and has a white belly" for every image | 0.874 | 0.576 | 0.706 | 0.344 | 0.405 | 1 caption |
| Human: caption 1 vs the other 9 of the same image | 0.738 | 0.236 | 0.484 | 0.271 | 0.233 | 99.2% |
| Nearest train image: caption 1 of the train image closest in pooled encoder features (cosine) | 0.714 | 0.209 | 0.465 | 0.253 | 0.173 | 52.7% |

Validation gives the same picture within ±0.01: constant 0.569 BLEU-4 / 0.393 CIDEr, human 0.239 / 0.234, nearest 0.204 / 0.171.

![](../../outputs/captioning/figures/comparison_validation.png)

**Finding: one fixed sentence scores higher than humans on every metric.** We investigated this before trusting it (team plan section 7). It is a property of the data, not a scoring bug: CUB's captions contain many **template sentences**.
- 11.3% of train captions occur ten or more times word for word. The constant sentence alone occurs 519 times in train, and 80 times in the validation references.
- The 4-gram "this bird has wings" is in the references of **62%** of validation images.

An n-gram metric with 10 references takes the best match over all of them, so a template sentence matches some reference of most images. Human captions describe different parts of each bird, and so overlap less with each other.

Consequences for how we report captioning:
1. **BLEU, ROUGE-L and METEOR cannot be read alone.** Every result table shows the constant baseline and the **unique-caption share**. A model that collapses to a few generic sentences can reach a high BLEU while ignoring the image.
2. **"Human agreement" is not an upper bound on CUB.** It is a reference point for how varied real descriptions are.
3. **The fair bar for "the model uses the image" is the nearest-train-image baseline.** It uses the frozen encoder alone and no language model. Our decoder should beat it on every metric with a high unique-caption share. The per-image best/worst CIDEr figures (`outputs/captioning/figures/<run>/`) show where it fails.

## 3. Benchmark: BLIP zero-shot (`src/evaluation/caption_benchmark.py`)

**Method.**
- `Salesforce/blip-image-captioning-base` (224M parameters, measured) is run **zero-shot** on **our test split** (5,794 images): beam search with 3 beams, at most 30 new tokens, no prompt.
- It is scored with **our** metrics, **our** normalization and the same 10 references.
- Predictions: `outputs/captioning/benchmark/blip-base_test_predictions.json`. Settings: `*_meta.json`.

**What differs** (stated next to its score, team plan section 7):
- **Input:** BLIP gets its own preprocessing (the full photo at 384 × 384), our models get the 128 × 128 crop. Each model gets the input it was trained for.
- **Model:** BLIP is far larger and pretrained on web-scale image–text data. The Hugging Face captioning checkpoint is fine-tuned on COCO captions (model card).
- **Caption style:** BLIP learned COCO's scene style ("a bird sitting on a branch"), not CUB's part-and-color style ("this bird has a red crown and white wingbars"). Much of any gap is style, not vision. Section 2.3 shows how much these metrics reward CUB's own phrasing.

**Result:** filled from `outputs/captioning/runs.csv`, row `benchmark/blip-base-zeroshot`, once the full test run has finished.

## 4. Failures and limitations (Member 3)

- **The metrics reward templates** (2.3). We mitigate this with diagnostics and baselines, but no automatic metric here measures whether a caption describes *this* bird's species-defining features.
- **The test references keep Task 1.1's known typos** (`bil`, `supercillary`, `larsus`, `beek`, `whtie`, `rectices`: 208 occurrences). They cost every system equally and were deliberately not corrected, because the test set is never edited.
- **Validation references are cleaned while test references are raw.** Validation scores are therefore slightly optimistic relative to test. The baselines show a difference of at most 0.01.
- **Human agreement uses 9 references instead of 10**, so it is slightly pessimistic.
- **Caption 1 for the nearest-train-image baseline is an arbitrary choice.** Another caption of the same image would give slightly different scores.
- **Features are one center crop at 128.** Birds that fill little of the photo are small on the 8 × 8 grid. The 224 comparison tests this, but the encoder's own head loses about 20 points at 224 (test 35.61% vs 56.02%), so a better 224 caption score would be despite weaker features, not because of them.

## 5. Team contribution (Member 3)

- Caption table from `splits.csv` with the shared Task 1.1 cleaning.
- Tokenizer and train-only vocabulary, with the cutoff and length analysis.
- Frozen-feature extraction and caching, with the 56.04% check and the frozen-weight test.
- Caption dataset and loaders for Member 4.
- Metrics module (BLEU-1…4, ROUGE-L, METEOR, CIDEr-D) with diagnostics and three reference baselines, including the template finding.
- Caption EDA and figures.
- BLIP zero-shot benchmark.
- Colab launcher and handoff document.

## References

- C. Wah, S. Branson, P. Welinder, P. Perona, S. Belongie. *The Caltech-UCSD Birds-200-2011 Dataset.* Caltech technical report CNS-TR-2011-001, 2011.
- S. Reed, Z. Akata, H. Lee, B. Schiele. *Learning Deep Representations of Fine-Grained Visual Descriptions.* CVPR 2016. (The CUB captions.)
- K. Papineni, S. Roukos, T. Ward, W.-J. Zhu. *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL 2002.
- C.-Y. Lin. *ROUGE: A Package for Automatic Evaluation of Summaries.* ACL Workshop 2004.
- S. Banerjee, A. Lavie. *METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments.* ACL Workshop 2005.
- R. Vedantam, C. L. Zitnick, D. Parikh. *CIDEr: Consensus-based Image Description Evaluation.* CVPR 2015.
- J. Li, D. Li, C. Xiong, S. Hoi. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.* ICML 2022.
- pycocoevalcap (COCO caption evaluation): https://github.com/salaniz/pycocoevalcap
- BLIP checkpoint: https://huggingface.co/Salesforce/blip-image-captioning-base
