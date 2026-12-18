# From Pixels to Language

One scratch-trained CNN encoder (CUB-200-2011 birds) is the backbone of three tasks: species classification,
colorization of grayscale photos, and caption generation. Setup and the exact training and inference commands for
every task: [Setup and run commands](#setup-and-run-commands).

**Final report (Milestones 1 and 2):** `outputs/Final_evaluation/report/CSE485-CSE488_Deep_Learning_Report.pdf`.
Working notes (transfer learning, tuning, bug post-mortem, audit, the handoffs and the colorization decisions):
`docs/PROJECT_NOTES.md`.

## Milestone 1 at a glance: bird species classification (CUB-200-2011)

| Model | Test accuracy | Details |
|---|---:|---|
| Scratch ResNet (Experiment 9) | 56.04% | `outputs/baseline/README.md` |
| ResNet-50, fine-tuned | 66.29% | `docs/PROJECT_NOTES.md`, section 1 |
| **EfficientNet-B3, frozen backbone (final model)** | **70.31%** | selected on validation accuracy |
| *Benchmark:* CLIP ViT-B/16, zero-shot / linear probe | 55.32% / 80.32% | external pretrained model on our split; `docs/report/benchmark.md` |

- **Report text** (metrics, model selection, analysis, limitations): `docs/report/milestone1_report.md`
- **Benchmark** against published results and CLIP: `docs/report/benchmark.md`
- **Grad-CAM:** `outputs/gradcam/observations.md`
- **Bug post-mortem** (22.6% vs 56.04%): `docs/PROJECT_NOTES.md`, section 3
- **Hyperparameter tuning:** `docs/PROJECT_NOTES.md`, section 2, `outputs/hyperparameter_tuning/README.md`

Everything runs through the CLI or a module entry point; notebooks only launch them (`notebooks/colab_launcher.ipynb`):

```bash
python -m src.cli evaluate --config configs/cls_efficientnet_b3.yaml          # also: train, predict --image bird.jpg
python -m src.cli predict  --config configs/cls_efficientnet_b3.yaml --smoke  # --smoke on any command = quick check
python -m src.visualization.gradcam_report --config configs/gradcam.yaml
python -m src.evaluation.benchmark                                           # CLIP zero-shot + linear probe
python -m src.tracking.backfill --backend mlflow                             # experiment tracking (mlflow.db)
mlflow ui --backend-store-uri sqlite:///mlflow.db                            # view the runs at http://127.0.0.1:5000
python -m unittest discover -s tests                                         # RUN_SLOW=1 also reproduces 56.04%
```

The transfer checkpoints are stored with Git LFS. Run `git lfs install && git lfs pull` after cloning. A checkpoint of about 130 bytes is an LFS pointer, not the model.

## Milestone 2 at a glance: colorization and captioning

| Task | Final model | Test results | For comparison (test) |
|---|---|---|---|
| 2.1 Colorization | U-Net on the scratch ResNet, fine-tuned, L1 loss | PSNR 23.92 dB, SSIM 0.9236, colorfulness 19.3 (real photos 37.9) | gray image: 22.68 dB, 0.9238; Zhang SIGGRAPH17: 23.73 dB, 0.9248 |
| 2.2 Captioning | LSTM decoder, beam search (k = 3) | BLEU-4 0.669, CIDEr 0.775, 1.9% distinct captions | one constant caption: 0.576, 0.405; BLIP zero-shot: 0.075, 0.034 |

- **Colorization report:** `docs/report/colorization_data_evaluation.md`, `docs/report/colorization_models_experiments.md`
- **Captioning report:** `docs/report/captioning_data.md`, `docs/report/captioning_models_experiments.md`
- **Shared decisions:** `DECISIONS.md`
- **Final checkpoints** (in the repo, fetched by `git lfs pull`):
  `outputs/colorization/final/unet-l1-finetuned/best.pt` (colorization, epoch 25) and
  `outputs/captioning/final/best.pt` (captioning, `caption/m4/lstm-baseline`, epoch 11)

Training and inference commands: [Setup and run commands](#setup-and-run-commands).

**Shared files, never edited:**

| File | Fingerprint |
|---|---|
| `outputs/baseline/best.pth` (Task 1 encoder, 56.04% test accuracy) | SHA-256 `c9f97ff032a5cba2f4f6f3ff01bcbe05fb61a3aaf684775695dd13bead291bdf` |
| `outputs/eda/splits.csv`, LF line endings (as stored in git; Colab, Kaggle) | SHA-256 `f655f23974d4a0a422195ba3f621cca9e9e13f819448ab267e789b4394dbef40` |
| `outputs/eda/splits.csv`, CRLF line endings (Windows checkout, same content) | SHA-256 `c16c89bc248d930e211c0d62723dd874851a1e3886344b4cbe1b26f89f6fa0e7` |
| `outputs/captioning/vocab.json` | vocabulary fingerprint `b8c7177984ad` |

---

## Setup and run commands

### Environment

Python 3.9 or newer and PyTorch. Training needs a GPU; the project was trained on free Colab and Kaggle T4 GPUs.

```bash
git clone https://github.com/TokaElsaayed/Deep-project.git && cd Deep-project
git lfs install && git lfs pull              # the large model checkpoints (transfer, colorization) are Git LFS files
python -m venv .venv                         # on Colab/Kaggle, skip the venv: torch is already installed
.venv\Scripts\activate                       # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests         # optional check, a few minutes on CPU
```

- **Java** is needed only for the METEOR caption metric (`apt-get install default-jre-headless` on Colab).
- **Data:** CUB-200-2011 downloads from the Hugging Face Hub on first use. The split is always `outputs/eda/splits.csv`.
- **Big generated files** (colorization image cache, caption features, new training runs) live outside git, in a data
  folder passed with `--data-root` (the team's is `dl_project/` on Google Drive). The final checkpoints are in the
  repo (`git lfs pull`).

### Command line

Every task trains and predicts through `python -m src.cli <train|evaluate|predict> --config <config>`. The task comes
from the config, or from `--task classification|colorization|caption`. `python -m src.cli <command> --help` lists every option.
With `--task` and no `--config`, the task's final model is used, so the shortest commands work as they are:

```bash
python -m src.cli predict --task classification --image bird.jpg   # species (EfficientNet-B3)
python -m src.cli predict --task colorization   --image bird.jpg   # saves the colorized photo
python -m src.cli predict --task caption        --image bird.jpg   # prints the caption (beam search, k = 3)
```

`bird.jpg` stands for any bird photo. The repo has 12 in `test_data/` (validation photos; `test_data/README.md` gives
each one's species and a human caption), for example `--image test_data/Barn_Swallow_0066_130214.jpg`.

| Option | Use |
|---|---|
| `--smoke` | quick pipeline check on a few images (never a result) |
| `--tracker mlflow` | log the run to MLflow (`none`, `mlflow` or `wandb`) |
| `--checkpoint PATH` | the model to evaluate or predict with; default: the run folder's `best.pt`, else the committed final model |
| `--data-root PATH` | colorization and captioning: the data folder |
| `--final` | colorization and captioning `evaluate`: allow the test split (already done for the final models) |
| `--decode greedy\|beam`, `--beam-size K` | captioning: decoding; the default is the final model's, beam search with k = 3 |

### Task 1: classification (final model: EfficientNet-B3)

```bash
python -m src.cli train    --task classification --config configs/cls_scratch_resnet.yaml   # the scratch encoder
python -m src.cli train    --task classification --config configs/cls_efficientnet_b3.yaml  # also cls_resnet50.yaml
python -m src.cli evaluate --task classification --config configs/cls_efficientnet_b3.yaml  # test accuracy
python -m src.cli predict  --task classification --config configs/cls_efficientnet_b3.yaml --image bird.jpg --top-k 5
```

The configs point to the committed checkpoints, so `evaluate` and `predict` work right after cloning.
Hyperparameter tuning: `docs/PROJECT_NOTES.md`, section 2. Grad-CAM: `python -m src.visualization.gradcam_report --config configs/gradcam.yaml`.

### Task 2.1: colorization (final model: `configs/colorization_l1_finetuned.yaml`)

```bash
python scripts/cache_colorization.py --root /content/colorization        # once: 128 x 128 image cache, < 1 min
python -m src.cli train   --task colorization --config configs/colorization_l1_finetuned.yaml --data-root /content/colorization
python -m src.cli predict --task colorization --config configs/colorization_l1_finetuned.yaml \
    --checkpoint outputs/colorization/final/unet-l1-finetuned/best.pt --image bird.jpg
```

- `predict` saves `outputs/colorization/predictions/<name>_colorized.png`: the gray input next to the colorized photo.
- The other experiments: `configs/colorization.yaml` (baseline), `colorization_l1_perceptual.yaml`,
  `colorization_resnet50_frozen.yaml` (pretrained comparison).
- Test evaluation with the Zhang et al. benchmark (done once for the final model):
  `python -m src.cli evaluate --task colorization --config configs/colorization_l1_finetuned.yaml --final --data-root /content/colorization --checkpoint outputs/colorization/final/unet-l1-finetuned/best.pt --zhang-repo <clone of richzhang/colorization>`.

### Task 2.2: captioning (final model: `configs/caption_lstm.yaml`, beam search k = 3)

```bash
python -m src.data.caption_prepare --root dl_project                     # once: captions, vocabulary, tokens, frozen-encoder features
python -m src.cli train    --task caption --config configs/caption_lstm.yaml --data-root dl_project
python -m src.cli evaluate --task caption --config configs/caption_lstm.yaml --data-root dl_project \
    --checkpoint outputs/captioning/final/best.pt                       # validation scores
python -m src.cli predict  --task caption --config configs/caption_lstm.yaml \
    --checkpoint outputs/captioning/final/best.pt --image bird.jpg
```

- `predict` prints the caption. The vocabulary is saved inside `best.pt`, so no other file is needed.
- With `--data-root dl_project`, `predict` and `evaluate` find the checkpoint without `--checkpoint`.
- The other experiments: `configs/caption_attention.yaml`, `caption_attention_224.yaml`, `caption_attention_resnet50.yaml`
  (pretrained comparison). Their 224 and ResNet-50 features: `python -m src.data.caption_features --root dl_project --input-size 224`
  (add `--encoder resnet50`).
- BLIP benchmark: `python -m src.evaluation.caption_benchmark --root dl_project --split test`.

### Experiment tracking

MLflow experiments `cub200-classification`, `cub200-colorization` and `cub200-captioning`. Colorization logs by default;
for the other tasks, add `--tracker mlflow`.

| Task | MLflow store |
|---|---|
| classification, colorization | `mlflow.db` in the repository root |
| captioning | `<data-root>/tracking/mlflow.db` (the team's: `dl_project/tracking/mlflow.db`) |

To view a store: `mlflow ui --backend-store-uri sqlite:///<path to mlflow.db>`, then open http://127.0.0.1:5000.
The Milestone 1 runs are rebuilt from the committed results with `python -m src.tracking.backfill --backend mlflow`.

### Notebooks

The notebooks in `notebooks/` only launch the commands above on Colab or Kaggle; they hold no project code.
`notebooks/member5_integration_launcher.ipynb` runs every check and the end-to-end demo in one session.

### Demo page (all three tasks)

```bash
pip install gradio
python -m src.demo_app --share --examples test_data   # upload a bird photo -> species, colorized photo, caption
```

`test_data/` holds 12 validation photos (never test photos, one per species) to try on the page; its `README.md`
lists each photo's true species and one human caption to compare with.

The page uses the final models in the repo and the same predictor classes as `python -m src.cli predict`.
On Colab: `notebooks/demo_app.ipynb` (T4, run the cells in order, open the `gradio.live` link it prints).

---

## Task 1.1 (EDA)

This repository's first milestone analyzes the CUB bird images/captions, creates a leakage-aware train/validation/test split, and prepares image transforms for classification. Paths, dataset IDs, split seed, pHash threshold, preprocessing sizes, and augmentation settings are in `configs/eda.yaml`.

## Rebuild the EDA outputs

Run these commands from the repository root. The first command downloads/loads the configured Hugging Face datasets; the first run needs network access. The EDA command rebuilds the raw image/caption reports, plots, cleaned captions, and split. If `outputs/eda/confirmed_perceptual_removals.csv` is present, it also excludes those previously reviewed training copies (never test records).

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.data.eda --config configs/eda.yaml
.venv\Scripts\python.exe -m src.data.transforms --config configs/eda.yaml
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

To refresh the perceptual-hash review, run:

```powershell
.venv\Scripts\python.exe -m src.data.near_duplicates --config configs/eda.yaml
```

Review `outputs/eda/perceptual_duplicate_review.png` and `outputs/eda/perceptual_duplicate_pairs.csv`. Mark each row's `visual_decision` as `confirmed duplicate` only when images are the same photo; otherwise record why it is not a duplicate. Then apply the review and regenerate captions/splits:

```powershell
.venv\Scripts\python.exe -m src.data.near_duplicates --config configs/eda.yaml --apply-reviewed
.venv\Scripts\python.exe -m src.data.transforms --config configs/eda.yaml
```

The optional `--final-audit` flag writes a separate pHash report for the resulting split. It is read-only with respect to the split, but its candidates still need visual review. Keep the small reviewed removal CSV and decision reports in version control for reproducibility; `caption_source.csv`, `clean_captions.csv`, and `image_report.csv` are larger generated files and are ignored by `.gitignore`.

## Findings → Decision → Reason

| Finding (evidence) | Decision | Reason |
|---|---|---|
| The final train split has 200 species with 25–26 images per species (`outputs/eda/class_counts.csv`). | Use stratified sampling for train/validation. | It keeps each species represented and nearly balanced in both partitions. |
| The supplied test split has 5,794 images; class counts range from 11 to 30 (`outputs/eda/test_class_distribution.png`). | Do not rebalance or edit test. Later report macro-F1 and per-class accuracy as well as accuracy. | The class support differs substantially, so overall accuracy alone can hide weak classes. |
| There are 11,788 images total; 11,780 are RGB and 8 are stored as grayscale `L`. Widths are 121–500 px, heights 120–500 px, and aspect ratios are 0.375–3.597 (`outputs/eda/image_report.csv`). | Convert every image to three-channel RGB and use 224×224 inputs. | A common input shape is required by the CNN; grayscale inputs must match RGB model inputs. |
| All 11,788 images decoded successfully. Mean normalized brightness is 0.488 and mean contrast proxy is 0.178 (`outputs/eda/image_report.csv`). | Record brightness/contrast as basic quality indicators, not a definitive quality score. | Blur, focus, and subject visibility were not measured automatically. |
| Exact-hash review found one duplicate within the original training data and zero exact train/test duplicates. pHash (8×8, Hamming distance ≤5) initially flagged 6 pairs; visual review confirmed 2 training copies to remove. The final scan's 4 remaining pairs were false positives; no train/validation candidates remained (`outputs/eda/perceptual_duplicate_pairs.csv`, `outputs/eda/perceptual_duplicate_pairs_final.csv`). | Remove only confirmed training copies; leave test unchanged. Treat pHash hits as candidates, not automatic duplicates. | Different photos of the same species and unrelated birds can have similar perceptual hashes. |
| The cleaned split contains 5,092 train, 899 validation, and all 5,794 test images (`outputs/eda/splits.csv`); seed is 42. | Stratify the train/validation split by label; keep the supplied test partition fixed. | This makes train/validation assignment reproducible and prevents test leakage from split generation. |
| There are 117,880 captions. Mean length is 15.27 words (median 14; range 1–66); the tokenized vocabulary has 5,466 word types (`outputs/eda/caption_source.csv`, `outputs/eda/vocabulary.csv`). | Split each description into separate caption rows and retain raw text beside cleaned text. | Caption-level analysis and later captioning need individual captions, and preserving raw text makes cleanup auditable. |
| A spell-check heuristic flagged 1,301 word types, including valid bird terms such as `wingbars`, `rectrices`, and `superciliary` (`outputs/eda/typo_candidates.csv`). Six approved mappings corrected 240 occurrences; `grey`→`gray` was applied 10,562 times (`outputs/eda/caption_cleaning_summary.csv`). | Apply only the reviewed mapping; do not run automatic spell correction. | General spell-check suggestions often damage correct ornithology terms. |
| 479 caption rows contained adjacent repeated-word runs; cleanup made 250 regex substitutions. | Remove adjacent duplicate runs, but keep the original caption column. | The 479 count is captions containing a run; 250 counts matched runs, not affected captions or individual repeated tokens. One substitution may collapse multiple adjacent repeats such as “with with with.” |
| The raw text contains 1,700 replacement characters (`�`) in 56 captions (`outputs/eda/caption_cleaning_summary.csv`). | Preserve and flag these characters. | The original characters cannot be reliably reconstructed without source evidence. |
| Sample review shows text/watermark content in at least one image; there is no dataset-wide detector/count. | Do not remove image regions; inspect later with Grad-CAM and report this as an unquantified risk. | A watermark or background text may become a shortcut feature, but cropping it could remove useful bird evidence. |
| Possible label noise in test has not been manually audited or counted. | Keep test labels unchanged; record this as a limitation and review suspicious errors later. | Changing test labels would compromise an independent evaluation. |
| RGB mean/std were computed using only the final 5,092 training images: mean `[0.484575, 0.499069, 0.432698]`, std `[0.232036, 0.227526, 0.266081]` (`configs/eda.yaml`). | Use these statistics for a scratch model; use ImageNet statistics for an ImageNet-pretrained model. | Normalization should match the model's training distribution; test data must not contribute to estimates. |
| Training uses random-resized crop, 50% horizontal flip, rotation up to 5°/10°, and brightness/contrast jitter of 0.08/0.15 for light/medium. Validation/test use short-side resize 256 and center crop 224 (`src/data/transforms.py`). | Compare light and medium augmentation; avoid vertical flips and hue changes. | Small viewpoint/lighting variation helps generalization while preserving bird orientation and species-defining color. |

## Task 1.1 checklist

| Requirement | Status | Evidence / remaining work |
|---|---|---|
| Class counts and imbalance analysis | DONE | `class_counts.csv`; test distribution plot; test support 11–30 per class. |
| Image dimensions, grayscale count, and basic quality | PARTIAL | Dimensions, grayscale modes, brightness, and contrast are reported. No blur/focus/subject-quality score. |
| Corrupt-image and duplicate checks | DONE | Zero unreadable images; exact and pHash reports; only confirmed training copies removed. |
| Caption length, vocabulary, typo candidates, and noisy-caption checks | PARTIAL | Length/vocabulary and repeated words are measured; spell-check output is a candidate list, not a full human typo audit. Replacement characters are preserved and flagged. |
| Split and caption cleaning | DONE | Ten captions per image are split; raw and cleaned columns remain; seed-42 stratified train/validation split; test rows/captions unchanged. |
| Resize, RGB conversion, and train-only normalization | DONE | Transform code and train-only RGB statistics in `configs/eda.yaml`. |
| Train-only augmentation and examples | DONE | Light/medium pipelines and `outputs/eda/augmentation_examples.png`; evaluation transforms are deterministic. |
| Test label noise audit | MISSING | No manual label audit or noise count exists; preserve test labels and assess errors during evaluation. |
| Dataset-wide text/watermark estimate | MISSING | A watermark is visible in sample review, but no OCR/watermark scan or prevalence estimate has been produced. Grad-CAM review remains for the classification milestone. |
