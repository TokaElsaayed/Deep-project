# Project notes: From Pixels to Language (CUB-200-2011)

The working notes of the project, kept in one file. Each section below is one of the earlier separate notes,
with its text unchanged: only its headings moved down one level, and references to the other notes now point
to their section here. The report sources (`docs/report/*.md`), `README.md`, `DECISIONS.md` and the
README files next to the results in `outputs/` are separate files.

## Contents

1. Transfer learning (was `TRANSFER_LEARNING.md`)
2. Hyperparameter tuning (scratch ResNet) (was `HYPERPARAMETER_TUNING.md`)
3. Bug post-mortem: scratch ResNet evaluated at 22.6% instead of 56.04% (was `docs/report/bug_postmortem.md`)
4. Transfer-learning results: which numbers are authoritative (was `docs/report/transfer_results_verification.md`)
5. Milestone 1 audit: From Pixels to Language (CUB-200-2011) (was `AUDIT_MILESTONE1.md`)
6. Task 2.1 colorization: handoff from Member 1 (data + evaluation) to Member 2 (model + training) (was `docs/report/colorization_HANDOFF.md`)
7. Task 2.1 colorization: decisions to defend (Member 1: data and evaluation) (was `docs/report/colorization_decisions.md`)
8. Task 2.2 captioning: handoff from Member 3 (data + evaluation) to Member 4 (model + training) (was `docs/report/captioning_HANDOFF.md`)

## 1. Transfer learning

*Was `TRANSFER_LEARNING.md`.*

The transfer-learning pipeline reuses `outputs/eda/splits.csv` and the Hugging Face loader in `src/data/eda.py`. It does not create or modify partitions. Labels remain the existing integer IDs 0–199. ResNet-50 uses the official ImageNet weights' 224-pixel evaluation crop; EfficientNet-B3 uses its official 300-pixel crop. Training uses random resized crops and horizontal flips. Validation and test use the selected weights' deterministic resize, center crop, and ImageNet normalization. The project's scratch-model mean/std transform is not used here.

Install dependencies in the project's virtual environment. Install a matching PyTorch/torchvision pair for your operating system and CUDA version using the official PyTorch install selector, then install the remaining requirements:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The first training run downloads the selected ImageNet weights and loads the configured CUB datasets. From the repository root, train the classifier head, then fine-tune from that stage's best validation checkpoint:

```powershell
# ResNet-50: feature extraction and fine-tuning
.venv\Scripts\python.exe -m src.training.transfer_learning train --model resnet50 --stage feature_extraction
.venv\Scripts\python.exe -m src.training.transfer_learning train --model resnet50 --stage fine_tuning --init-checkpoint outputs/transfer_learning/resnet50/feature_extraction/best_checkpoint.pth

# EfficientNet-B3: feature extraction and fine-tuning
.venv\Scripts\python.exe -m src.training.transfer_learning train --model efficientnet_b3 --stage feature_extraction
.venv\Scripts\python.exe -m src.training.transfer_learning train --model efficientnet_b3 --stage fine_tuning --init-checkpoint outputs/transfer_learning/efficientnet_b3/feature_extraction/best_checkpoint.pth
```

Once a model/stage has been selected using validation performance, evaluate its best checkpoint on test exactly once:

```powershell
.venv\Scripts\python.exe -m src.training.transfer_learning evaluate --model resnet50 --checkpoint outputs/transfer_learning/resnet50/fine_tuning/best_checkpoint.pth
.venv\Scripts\python.exe -m src.training.transfer_learning evaluate --model efficientnet_b3 --checkpoint outputs/transfer_learning/efficientnet_b3/feature_extraction/best_checkpoint.pth
```

These are the stages selected on validation accuracy in the recorded runs: ResNet-50 fine-tuning (64.29% vs 60.85%) and EfficientNet-B3 feature extraction (69.30% vs 68.85%). If a re-run selects a different stage, evaluate that stage's checkpoint instead. The same steps are available as `python -m src.cli train|evaluate --config configs/cls_<model>.yaml`, which writes to `outputs/cli_runs/` instead of over the recorded results. For limited GPU memory, reduce batch size explicitly, for example by appending `--batch-size 16` (or `8`) to a train or evaluate command. Epochs, batch size, worker count, learning rates, weight decay, patience, and backbone blocks are configurable in `configs/transfer_learning.yaml`; `--epochs` and `--patience` override stage values. `--device cpu` forces CPU execution, and `--device cuda` requires an available CUDA device.

Training writes a validation-selected checkpoint, epoch history CSV, and loss/accuracy plot under `outputs/transfer_learning/<model>/<stage>/`. Evaluation writes JSON metrics, per-class metrics, a 200×200 confusion matrix CSV, predictions with CUB sample IDs, a class-index mapping, and an updated comparison table under `outputs/transfer_learning/<model>/`. Reported macro and weighted precision/recall/F1 use one-vs-rest class scores with zero-division set to zero. Inference time is wall-clock time for the full test DataLoader iteration, including preprocessing and transfers; CUDA is synchronized at the end. Test data is not used for checkpoint selection.

The scratch baseline row in the comparison table is copied from `outputs/baseline/README.md`; it contains recorded accuracy and loss only, without per-class metrics, predictions, or timing. No pretrained model results are included until the commands above are actually run.

Run checks from the repository root:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 2. Hyperparameter tuning (scratch ResNet)

*Was `HYPERPARAMETER_TUNING.md`.*

This step tunes the scratch-trained ResNet from Experiment 9 (`src/models/scratch_resnet.py`) with Grid Search, Random Search and, as the optional extra, Optuna. All three methods are compared on best validation accuracy, number of trials and time taken. The script reuses the data loading, augmentation, CutMix and evaluation code in `src/training/train_scratch_resnet.py`, so each trial trains with the same recipe as the baseline; only the tuned values change.

### What is tuned

| Hyperparameter | Grid values | Random / Optuna range | Experiment 9 value |
|---|---|---|---|
| `max_lr` (OneCycleLR peak) | 0.001, 0.002, 0.004 | 0.001–0.004, log-uniform | 0.002 |
| `weight_decay` (AdamW) | 0.01, 0.03, 0.1 | 0.01–0.1, log-uniform | 0.03 |

Learning rate and weight decay are the two settings that most affect how this model trains and how much it overfits. Dropout (0.3), label smoothing (0.1), CutMix probability (0.5) and batch size (64) stay at their Experiment 9 values. The search space and the fixed values are set in `configs/hyperparameter_tuning.yaml`. To tune another hyperparameter, add an entry under `search_space`, for example `dropout`, which is read from `fixed` today. Any tuned parameter also has to be wired into `run_trial`.

**Architecture note (stem stride).** All recorded tuning and final runs used a ScratchResNet with a **stride-1** stem. The Experiment 9 checkpoint they are compared against was trained with **stride 2** (see `docs/PROJECT_NOTES.md`, section 3). The runs are comparable with each other, but they tune a stride-1 variant, not Experiment 9 itself; that includes the retrained "Experiment 9 settings" baseline. `fixed.stem_stride: 1` in `configs/hyperparameter_tuning.yaml` keeps them reproducible. Set it to 2 to tune the Experiment 9 architecture.

### How the comparison is kept fair

- **Same search box.** Random search and Optuna sample from the range between the lowest and highest grid values.
- **Same trial budget.** Random search and Optuna each get as many trials as the grid has (3 × 3 = 9). You can override this with `budget.random_trials` / `budget.optuna_trials` or `--trials`.
- **Same training per trial.** Every trial trains a new model from scratch for 10 epochs (`budget.epochs_per_trial`, with the OneCycle schedule compressed to fit), using the same seed (42) and the same data order.
- **Same score.** A trial's score is its best validation accuracy across its epochs, the same rule used to pick the baseline checkpoint. The test split is never loaded during tuning.
- **Optuna differences.** Optuna uses a TPE sampler (each new trial is chosen from the results so far) and a median pruner. The pruner stops a trial early, after at least 3 epochs, when its validation accuracy is below the median of earlier trials at the same epoch. Pruning is how Optuna saves time, so the comparison reports pruned trials and total epochs trained.

Ten epochs is a short proxy for the full 100-epoch run. It ranks settings by how quickly they learn, which usually, but not always, matches how they rank after full training. The final model must be retrained with the selected settings for the full schedule (see below).

### Running on Kaggle

Upload `notebooks/kaggle_hyperparameter_tuning.ipynb` to Kaggle (**Create → New Notebook → File → Import Notebook**). Set **Accelerator: GPU T4 x2** and **Internet: On**, then click **Save Version → Save & Run All (Commit)** so it runs in the background. The notebook clones this branch, runs all three searches with `--max-hours 11` (Kaggle stops sessions at 12 hours), and saves the results to the version's Output tab. If the time limit stops it early, attach that output as input and run again; finished trials are skipped.

### Running elsewhere (Colab or a local GPU)

```bash
pip install -r requirements.txt
# Optional: print every grid/random configuration without training
python src/training/tune_scratch_resnet.py --method all --dry-run

python src/training/tune_scratch_resnet.py --method grid
python src/training/tune_scratch_resnet.py --method random
python src/training/tune_scratch_resnet.py --method optuna      # optional
python src/training/tune_scratch_resnet.py --method compare
```

`--method all` runs all three searches one after another and then the comparison. Each search writes a row to `outputs/hyperparameter_tuning/<method>_trials.csv` as soon as a trial finishes. If Colab disconnects, run the same command again and it continues from the next unfinished trial; Optuna resumes from `optuna_study.db`. On Colab, keep `outputs/hyperparameter_tuning/` on Google Drive (or copy it there between sessions), so it survives a runtime reset. Use `--epochs` to change the per-trial budget and `--output-dir` to keep a separate set of runs.

### Outputs (`outputs/hyperparameter_tuning/`)

| File | Contents |
|---|---|
| `grid_trials.csv`, `random_trials.csv`, `optuna_trials.csv` | One row per trial: settings, best/final validation accuracy, best epoch, epochs completed, whether it was pruned, seconds |
| `comparison.csv`, `comparison.md` | Per method: trials, pruned trials, epochs trained, best validation accuracy and settings, trials and minutes needed to reach the best, total time |
| `best_score_comparison.png` | Best-so-far validation accuracy against trial number and against cumulative time |
| `search_space_coverage.png` | The settings each method tried and their scores (grid points vs. random/TPE samples) |
| `best_hyperparameters.json` | The best settings across all methods, chosen on validation accuracy only |

### Final model (full 100-epoch training)

A 10-epoch score only ranks settings. To get accuracies that can be compared with the baseline, `python src/training/tune_scratch_resnet.py --method final` retrains these candidates for the full 100 epochs:

- the best setting from each tuning method
- the Experiment 9 setting (`max_lr` 0.002, `weight_decay` 0.03), retrained on the same hardware

Every candidate uses the same seed, data and recipe, so only `max_lr` and `weight_decay` differ. The model with the highest validation accuracy is selected. Every model is then evaluated on the test set for reporting only, never for selection.

```bash
python src/training/tune_scratch_resnet.py --method final --dry-run   # list the candidates
python src/training/tune_scratch_resnet.py --method final             # train + evaluate each (about 1 h per model on a T4)
```

On Kaggle, use `notebooks/kaggle_final_training.ipynb`. Attach the tuning notebook's output as input (**Add Input → Your Work**), then **Save & Run All**. Results are written to `outputs/hyperparameter_tuning/final/` (on Kaggle, `/kaggle/working/hyperparameter_tuning/final/`):

- one folder per candidate, each with its checkpoint, `history.csv`, curves and `evaluation_results.json`
- `final_comparison.csv` and `final_comparison.md`
- `final_validation_curves.png`

Finished candidates are skipped if the command is run again. For reference, the recorded Experiment 9 run reached 53.39% validation and 56.04% test accuracy (`outputs/baseline/README.md`).

**Recorded results.** The Kaggle output folders were not kept. The final-retrain results were recovered from the notebook log into `outputs/hyperparameter_tuning/final/` (`scripts/extract_tuning_from_notebook.py`). Optuna's setting was selected (53.95% val, 57.70% test, 58.44% with flip TTA). See `outputs/hyperparameter_tuning/README.md` for the full table, what could not be recovered, and the stem-stride caveat.

### Tests

```bash
python -m unittest tests.test_hyperparameter_tuning -v
```

The tests check the grid's size, that random sampling is reproducible and stays within the bounds, the default trial budgets, one pruned trial on tiny random tensors, and the comparison reports. They don't need the dataset or a GPU.

## 3. Bug post-mortem: scratch ResNet evaluated at 22.6% instead of 56.04%

*Was `docs/report/bug_postmortem.md`.*

### Symptom

The Experiment 9 checkpoint (`outputs/baseline/best.pth`, epoch 91) was reported at **56.04%** test accuracy (`outputs/baseline/README.md`). The visualization script evaluated the same file at **22.63%** (`outputs/scratch_resnet_visualizations/evaluation_summary.json`), with a mean confidence of only 0.11. No script in the repository reproduced 56.04%.

### Cause

The model definition in `src/models/scratch_resnet.py` did not match the model that produced the checkpoint. The original Experiment 9 notebook (`git show 4648d05:notebooks/experiment_9_scratch_resnet.ipynb`) used a first convolution with **stride 2**. The repository's `ScratchResNet` used **stride 1**.

A stride has no weights. So `load_state_dict(..., strict=True)` accepted the checkpoint without any error: every parameter name and shape matched. At run time, though, the stride-1 network passed feature maps twice as large in each direction through every layer (16×16 instead of 8×8 at the last stage for a 128×128 input). The learned filters were applied at a scale they were never trained on, and accuracy collapsed.

Every evaluation path in the repository (training-script evaluation, visualization, tuning) built the model from the same file. So none of them could reproduce the reported number.

### How it was found

1. **Compared the two evaluation paths item by item:** input size, resize/crop order, normalization, label mapping, checkpoint loading (`strict=True`, key prefixes), `eval()` mode, TTA, mixed precision. All were identical, which ruled out preprocessing.
2. **Confirmed the checkpoint was the right file.** Its stored epoch (91) and validation accuracy (0.5339265850945495) equal row 91 of `outputs/baseline/history.csv`.
3. **Compared the model code with the original notebook in git history** and found the stem stride difference.
4. **Proved it** with `scripts/diagnose_scratch_eval.py`. It loads the same weights and only changes the stem stride, then evaluates the full test split (5,794 images; Colab T4):

| Stem stride | Mixed precision | Correct | Test accuracy | Mean confidence |
|---|---|---|---|---|
| 2 | on | 3,247 | **56.04%** | 0.414 |
| 2 | off | 3,246 | 56.02% | 0.414 |
| 1 | on | 1,314 | 22.68% | 0.110 |
| 1 | off | 1,311 | **22.63%** | 0.110 |

Both numbers are reproduced exactly:
- Stride 2 with mixed precision gives the reported 56.04%. Mixed precision is how the original evaluation ran.
- Stride 1 without mixed precision gives 0.226269, identical to the visualization script's 0.2262685536762168 (it runs in float32).

Only the stride was changed, so it is the cause.

### Fix

- `ScratchResNet` takes a `stem_stride` argument. It defaults to 2, the Experiment 9 architecture, and rejects any value other than 1 or 2.
- New training runs save `stem_stride` in the checkpoint's `config`. `load_checkpoint()` always uses the recorded value, so a checkpoint can no longer be loaded with the wrong stride. Older checkpoints don't record it; for those, `--stem-stride` selects it.
- The visualization script now uses the same `load_checkpoint()` as training and evaluation instead of its own copy.
- `tests/test_eval_consistency.py` checks:
  - the default stride
  - the last-stage feature-map size (8×8 vs 16×16)
  - that the Experiment 9 checkpoint loads with stride 2
  - that a stride recorded in a checkpoint takes precedence
  - (slow, `RUN_SLOW=1`) that the checkpoint reproduces 56.04% ± 0.2 on test

### Consequences

- **The reported Experiment 9 numbers are correct.** 56.04% test was reproduced. The 56.56% TTA figure was not re-measured by the diagnostic.
- **All outputs in `outputs/scratch_resnet_visualizations/` are invalid** (22.6% run) and must be regenerated: Grad-CAM, per-class accuracy, confusion matrix, prediction examples, confidence histogram.
- **The hyperparameter-tuning runs used a different architecture.** All grid, random and Optuna trials and the 100-epoch final retrains used the stride-1 model, because that was the code at the time. Those results are internally consistent and comparable with each other, but they describe a stride-1 variant (about 4× the compute per image), not Experiment 9 itself. The retrained "Experiment 9 settings" baseline in that study (53.06% val / 56.96% test) is a stride-1 model. `configs/hyperparameter_tuning.yaml` pins `stem_stride: 1` so those runs stay reproducible.

### Lesson

`strict=True` only checks parameter names and shapes, not hyperparameters that have no weights (stride, padding, dilation, pooling). Two safeguards prevent a repeat:
- Store the architecture configuration in the checkpoint and build the model from it.
- Have a test that reproduces a known validation or test number from the saved checkpoint.

## 4. Transfer-learning results: which numbers are authoritative

*Was `docs/report/transfer_results_verification.md`.*

### Problem

The repository contained two slightly different sets of test results for the same transfer-learning models:

| Source | EfficientNet-B3 (feature extraction) | ResNet-50 (fine-tuning) |
|---|---|---|
| `outputs/transfer_learning/<model>/evaluation_metrics.json` | 70.31% acc, loss 1.6243 | 66.29% acc, loss 1.2535 |
| `outputs/transfer_learning/comparison_all_experiments.csv` | 70.37% acc, loss 1.8254 | 66.33% acc, loss 1.2528 |

Neither file said which one was final.

### Where each version came from

- `comparison_all_experiments.csv` was produced at the end of training in the original Colab notebook (`DLproj.ipynb`, commit `1eba7f2`).
- The `evaluation_metrics.json` files (with `per_class_metrics.csv`, `confusion_matrix.csv` and `test_predictions.csv`) were written by the repository's own evaluation command, `python -m src.training.transfer_learning evaluate`, and committed in `502af81` ("Update transfer learning evaluation results").

### Verification (2026-12-01)

The saved checkpoints (`outputs/transfer_learning/<model>/<stage>/best_checkpoint.pth`, Git LFS, commit `078806a`) were checked in two ways:

1. **Metadata.** The model, stage, best epoch, best validation accuracy, best validation loss and training time stored in each checkpoint match `history.csv` and `evaluation_metrics.json` exactly, so these are the checkpoints that produced the reported results.
2. **Re-evaluation.** The selected EfficientNet-B3 feature-extraction checkpoint was re-evaluated on Colab (T4 GPU, mixed precision, current PyTorch) with the unchanged repository command, writing to a separate folder so the committed files were not overwritten:

| EfficientNet-B3, feature extraction | Test accuracy | Correct / 5,794 | Test loss | Macro F1 |
|---|---:|---:|---:|---:|
| Re-evaluation, 2026-12-01 | 70.30% | 4,073 | 1.6533 | 70.29% |
| `evaluation_metrics.json` (committed) | 70.31% | 4,074 | 1.6243 | 70.33% |
| `comparison_all_experiments.csv` | 70.37% | ~4,077 | 1.8254 | 70.36% |

The re-evaluation differs from `evaluation_metrics.json` by one image. This is expected run-to-run noise from mixed-precision arithmetic and a newer PyTorch/torchvision version. It is further from the CSV, especially in test loss.

### Decision

- **Authoritative:** the `evaluation_metrics.json` files. The reported test accuracies are **70.31%** (EfficientNet-B3, feature extraction) and **66.29%** (ResNet-50, fine-tuning). They are the same numbers used in `model_comparison.md` and `comparison.csv`.
- **Superseded:** `comparison_all_experiments.csv`. It is kept as the training-notebook record because it is the only source of test results for the two stages that were *not* selected by validation accuracy (EfficientNet-B3 fine-tuning, ResNet-50 feature extraction). Those two rows should be cited as "notebook evaluation", not as final results.
- **Inference time:** the re-evaluation measured 0.37 s/image, but that time was dominated by CPU image decoding on Colab, not by the model, so it is not used. The committed value (0.099 s/image end-to-end) is kept, with its stated timing method.

### Scope note

Only the selected EfficientNet-B3 checkpoint was re-evaluated. A full re-evaluation of all four checkpoints takes about 40 minutes per model on Colab because of data loading. The ResNet-50 result was not re-run. It is trusted on the same basis: its checkpoint metadata matches exactly and it was produced by the same command.

## 5. Milestone 1 audit: From Pixels to Language (CUB-200-2011)

*Was `AUDIT_MILESTONE1.md`.*

### Status update (2026-12-01): how each blocking issue was resolved

| # | Blocking issue (from section 2 below) | Status | Resolution |
|---|---|---|---|
| 1–2 | Scratch ResNet 22.6% vs 56.04%; stem-stride ambiguity | ✅ | Cause: a stem stride of 1 in the repo vs 2 in training. Fixed, with tests; 56.04% reproduced exactly (`docs/PROJECT_NOTES.md`, section 3). |
| 3 | Transfer checkpoints absent | ✅ | All four recovered, verified against `history.csv`/metrics, and stored with Git LFS. |
| 4 | Two versions of the transfer results | ✅ | `evaluation_metrics.json` is authoritative; a re-evaluation reproduced it to within 1 image (`docs/PROJECT_NOTES.md`, section 4). |
| 5 | Tuning results only on Kaggle | 🟡 | The final 100-epoch retrains were recovered from the notebook log (`outputs/hyperparameter_tuning/`). The per-method search comparison was lost; re-running it takes about 2.5 GPU hours. |
| 6 | Basic CNN val == test == 10.01% | ✅ | Documented as a superseded experiment, with the reasons it failed. Both values are arithmetically possible (90/899, 580/5,794) and can't be re-checked. |
| 7 | Missing components | ✅ | Tracking (`src/tracking`), CLI with predict (`src/cli.py`), benchmark (`src/evaluation/benchmark.py`, `docs/report/benchmark.md`; CLIP ViT-B/16 on our split: 55.32% zero-shot, 80.32% linear probe), Grad-CAM for transfer models with written analysis (`outputs/gradcam/`), and report text (`docs/report/milestone1_report.md`). |

The audit below is kept unchanged as the record of the state on 2026-11-03.

---

Audited commit: `b930a68` (main, 2026-11-03). Working-tree change at audit time: `DLproj.ipynb` deleted locally, not committed.
Method: files, git history and notebook outputs were read directly. No code was run except `python -m src.cli` (empty module). PyTorch is not installed in the local `.venv`, so nothing that needs torch was executed; items needing that are marked UNVERIFIED.

Status key: ✅ DONE · 🟡 PARTIAL · ❌ MISSING · ⚠️ BROKEN / SUSPICIOUS

---

### 1. Summary table

#### A. Task 1.1: Data understanding & EDA

| ID | Requirement | Status | Evidence | What's missing |
|---|---|---|---|---|
| A1 | Class distribution analyzed + plotted | ✅ | `src/data/eda.py:_plot_eda` (L142–152), `src/data/clean_phase2.py:113`; `outputs/eda/class_counts.csv` (train 25–26/class), `class_distribution.png`, `test_class_distribution.png` (test 11–30/class) | — |
| A2 | Image sizes / aspect ratios / resolution | 🟡 | `eda.py:_inspect_record` (L71), `image_dimensions.png` (width and height histograms, L154–161); README reports aspect ratio 0.375–3.597 | No aspect-ratio plot; aspect-ratio stats exist only as README text. `image_report.csv` is gitignored, so the numbers can't be checked from the repo |
| A3 | Corrupt + grayscale handled | ✅ | `outputs/eda/corrupt_images.csv` (header only = 0 corrupt); README: 8 images in mode `L`; RGB conversion in `train_scratch_resnet.py:to_pil` L89–92 and `transfer_dataset.py:43` | — |
| A4 | Duplicates (exact + near) with decision | ✅ | `eda.py` SHA hash (L182), `src/data/near_duplicates.py` (pHash, 8×8, Hamming ≤5); `duplicate_images.csv` (1 pair, Pigeon_Guillemot 0018/0081), `confirmed_duplicate_removals.csv` (3 train removals), `perceptual_duplicate_review(_final).png`; `caption_cleaning_summary.csv`: 0 train-test exact dups | — |
| A5 | Unusual findings noted | 🟡 | README "Findings" table: imbalance in test, watermark seen in a sample, 1,700 `�` chars in 56 captions | Watermark prevalence not measured; no mislabel audit (README marks both MISSING); no noisy-sample listing |
| A6 | Sample images with labels | 🟡 | `eda.py:_plot_sample_images` (L200–222) generates `outputs/eda/sample_images.png` | The file is **gitignored** (`.gitignore` L8) and is not in the repo |
| A7 | RGB mean/std from TRAIN only | ✅ | `src/data/transforms.py:compute_train_rgb_statistics` (L152); `configs/eda.yaml` `normalization.computed_from: final train split only` | — |
| A8 | `description` split into 10 captions | ✅ | `eda.py:split_description` (L49); `caption_quality.csv` `exactly_ten_captions`; `caption_statistics.png` right panel (all images = 10) | — |
| A9 | Caption stats: length, vocab, frequencies, typos, noisy/empty/dup, all plotted | 🟡 | `caption_statistics.png` (length histogram, captions per image); `vocabulary.csv` (5,466 types); `typo_candidates.csv` (1,301 candidates); repeated-word count in `caption_cleaning_summary.csv` | **No word-frequency plot**, no vocabulary plot, no typo plot. Duplicate captions within one image are not checked (e.g. `duplicate_images.csv` shows "this bird has wings that are black and has red feet" twice for one image). Empty/very short captions (min = 1 word) are counted in text but not analyzed |
| A10 | Caption cleaning + justification, original kept | 🟡 | `clean_phase2.py:_clean_caption` L31–49: 6-entry `TYPO_MAP`, adjacent repeated-word removal, `grey→gray`; raw column kept; README justifies each step | **No lowercasing or punctuation normalization** in the cleaned text (lowercasing is used only for counting tokens, `eda.py:127`). `clean_captions.csv` is gitignored |
| A11 | Split: method, seed, sizes, test untouched, no leakage | ✅ | `outputs/eda/splits.csv` (5,092 / 899 / 5,794); seed 42, `validation_fraction: 0.15` (`configs/eda.yaml`); `caption_cleaning_summary.csv`: `test_captions_changed 0`, 0 train-test dups; README: final pHash scan has no train/val candidates | — |
| A12 | Augmentation designed + justified | 🟡 | `transforms.py:BirdImageTransform` (L70) light/medium; README rationale (no vertical flips or hue changes) | **No trained model uses this pipeline.** The scratch model uses its own `make_transforms` (128 px, `RandomResizedCrop(scale=0.35–1)`, `ColorJitter(0.2,0.2,0.1)`, `RandomErasing`; `train_scratch_resnet.py:124–139`). Transfer models use `RandomResizedCrop` with the default scale (0.08–1) + flip (`transfer_dataset.py:89–96`). Neither choice is justified anywhere |
| A13 | Augmentation examples visualized | ✅ | `outputs/eda/augmentation_examples.png` (`transforms.py:_make_augmentation_figure` L168) | Shows the EDA pipeline, not the one the models were trained with |
| A14 | Findings → decisions write-up; EDA → modeling | 🟡 | `README.md` "Findings → Decision → Reason" table + Task 1.1 checklist | README decides "224×224 inputs" and "compare light and medium augmentation"; the scratch model uses 128 px and neither preset, and no light-vs-medium comparison exists. The EDA → model link is stated but not followed |

#### B. Task 1.2: Classification & encoder

| ID | Requirement | Status | Evidence | What's missing |
|---|---|---|---|---|
| B1 | CNN trained fully from scratch | ✅ | `src/models/scratch_resnet.py` (no weight loading); `train_scratch_resnet.py:train` builds `ScratchResNet(num_classes=200)` (L288) with no pretrained call | See B9: the committed checkpoint may not match this file's architecture |
| B2 | Transfer learning; frozen vs fine-tuned | ✅ | `src/models/transfer_learning.py:configure_trainable_layers` (L36–59): feature extraction = all frozen except head; fine-tuning = ResNet-50 `layer4`, EfficientNet-B3 last `features` block (`fine_tune_backbone_blocks: 1`); histories in `outputs/transfer_learning/*/{feature_extraction,fine_tuning}/history.csv` | — |
| B3 | Scratch vs transfer comparison (table + plot) | 🟡 | Table: `outputs/transfer_learning/model_comparison.md`, `comparison_with_scratch_resnet.csv`; plot: `outputs/scratch_resnet_visualizations/model_comparison.png` | The scratch row (56.04%) has never been reproduced by repo code (see B9) |
| B4 | Accuracy, P, R, F1 (macro), confusion matrix for every model | ⚠️ | ResNet-50 and EfficientNet-B3: `evaluation_metrics.json` (macro/weighted P/R/F1), `confusion_matrix.csv`, `per_class_metrics.csv` | **Scratch ResNet: test loss, macro P/R/F1 = n/a** in `comparison_with_scratch_resnet.csv`. Its only confusion matrix/F1 (`evaluation_summary.json`, macro-F1 0.2257) comes from the broken 22.6% run. Basic CNN: macro-F1 empty in `comparison.csv`. No confusion-matrix **figure** for the transfer models (CSV only) |
| B5 | Each metric explained | ❌ | Searched all `.md` files: metrics are named, never defined or interpreted | Definitions + meaning of our scores |
| B6 | Train vs val curves (loss + acc) per model | ✅ | Scratch: `outputs/baseline/loss_curves.png`, `accuracy_curves.png`; transfer: `*/feature_extraction/training_curves.png`, `*/fine_tuning/training_curves.png` (`transfer_learning.py:_make_plot` plots both); basic CNN: `outputs/baseline/training_curves.png` | Basic-CNN curves were "recreated from metrics printed in the original notebook" (`README_basic_cnn.md`) |
| B7 | Per-class / worst classes / confused pairs | 🟡 | Transfer: `per_class_metrics.csv`, `confusion_matrix.csv` (raw data only). Scratch: `lowest_class_accuracy.png`, `confusion_matrix_top_errors.png`, `per_class_accuracy.csv` | Scratch outputs come from the **broken 22.6% run**. No worst-class or most-confused-pair analysis or figure for transfer models. No written discussion |
| B8 | Checkpoints saved; evaluated checkpoint identified | 🟡 | Scratch: `outputs/baseline/best.pth` (epoch 91, `best_val_accuracy` 0.5339265850945495 in the pickle = `history.csv` row 91). Transfer: paths recorded in `evaluation_metrics.json` (e.g. `efficientnet_b3/feature_extraction/best_checkpoint.pth`) | **Transfer `.pth` files are not in the repo** (gitignored, `.gitignore` L12). Basic CNN checkpoint not available (README says so). Tuned/final scratch checkpoints exist only on Kaggle |
| B9 | Reproducibility; cross-script consistency | ⚠️ | Seeds: `seed_everything` (`train_scratch_resnet.py:52`), `set_seed` (`transfer_learning.py:29`); configs saved per run (`config.json`, L325) | **KNOWN ISSUE confirmed:** same checkpoint, 22.63% (`evaluation_summary.json`, `notebook40ff6ec293.ipynb` cell 10 output) vs 56.04% reported. No script or saved output in the repo reproduces 56.04% (no `evaluation_results.json`; the original notebook has no saved outputs). Cause analysis below |
| B10 | Architecture experiments kept, incl. failures | 🟡 | Basic CNN: `outputs/baseline/README_basic_cnn.md` (3-conv, 119k params, val 10.01% / test 10.01%), row in `comparison.csv`; code recoverable from git (`git show eb8c0c2:src/models/baseline_cnn.py`) | Code deleted in `4b952ec`; `README_basic_cnn.md` and `outputs/baseline/README.md` L71 still point to the deleted `baseline_cnn_complete.py` / `train_baseline.py`. "Experiment 9" implies Experiments 2–8; **none are recorded anywhere** (searched `.md/.py/.yaml`). ⚠️ val == test == 10.01% exactly is suspicious (possible copy error) |
| B11 | Final model/encoder chosen + reason | ❌ | Not found. Best number is EfficientNet-B3 70.31% (`model_comparison.md`), and Optuna is marked "(selected)" only within the scratch tuning (`notebook0ce43d1600.ipynb` cell 10) | An explicit selection of the encoder for Milestone 2, with reasons |
| B12 | Sanity check, e.g. FT ResNet-50 < frozen EffNet-B3 | 🟡 | `model_comparison.md` L11 says pipelines differ in resolution/preprocessing (224 vs 300 px) | No explanation of why fine-tuning underperformed. Evidence available: ResNet-50 FT unfroze only `layer4` at backbone lr 1e-5, best FT epoch = 2, early-stopped (`resnet50/fine_tuning/history.csv`). EfficientNet-B3 FT peaked at epoch 1 with val 68.85% < FE 69.30% (`comparison_all_experiments.csv`). ⚠️ `comparison_all_experiments.csv` (EffNet FE 70.37%, R50 FT 66.33%) disagrees with `evaluation_metrics.json` (70.31%, 66.29%); two different evaluation runs, and which is the reported one isn't stated |

#### C. Hyperparameter tuning

| ID | Requirement | Status | Evidence | What's missing |
|---|---|---|---|---|
| C1 | Subset tuned; search space documented | ✅ | `configs/hyperparameter_tuning.yaml` (`max_lr` 1e-3–4e-3, `weight_decay` 0.01–0.1, log); `docs/PROJECT_NOTES.md`, section 2 | — |
| C2 | Grid search + saved results | 🟡 | `tune_scratch_resnet.py:grid_configurations` (L80), `run_listed_search` (L230); Kaggle run listed `grid_trials.csv` (`notebook0ce43d1600.ipynb` cell 5 output) | `outputs/hyperparameter_tuning/` **does not exist in the repo** |
| C3 | Random search + saved results | 🟡 | `random_configurations` (L94); `random_trials.csv` on Kaggle only | Same |
| C4 | Optuna | 🟡 | `run_optuna_search` (L252, TPE + median pruner); `optuna_trials.csv`, `optuna_study.db` on Kaggle only | Same |
| C5 | Comparison: best score, trials, time | 🟡 | Code: `compare_methods` (L330), `plot_comparison` (L363). Only the per-method best 10-epoch val acc survives in the repo, in notebook output (cell 6): grid 8.57%, random 8.23%, Optuna 8.90% | `comparison.csv/md`, `best_score_comparison.png`, `search_space_coverage.png` not in repo; trial counts and times not visible anywhere in the repo |
| C6 | Best config retrained + evaluated | 🟡 | `--method final` (`run_final` L616). Results only as rendered markdown in `notebook0ce43d1600.ipynb` cell 10: baseline 53.06% val / 56.96% test; grid 52.39 / 55.76; random 52.61 / 55.92; **Optuna (selected) 53.95 / 57.70 (58.44 TTA)** | Not in `outputs/`; checkpoints and `final_validation_curves.png` only on Kaggle |
| C7 | Where results live | 🟡 | Kaggle input `/kaggle/input/notebooks/carolleid/notebook7edfc21ea0/hyperparameter_tuning` (cell 5) and `/kaggle/working/hyperparameter_tuning/final` | **Extract into `outputs/hyperparameter_tuning/`:** `grid_trials.csv`, `random_trials.csv`, `optuna_trials.csv`, `comparison.csv`, `comparison.md`, `best_hyperparameters.json`, `best_score_comparison.png`, `search_space_coverage.png`, `final/final_comparison.{csv,md}`, `final/final_validation_curves.png`, `final/*/history.csv`, `final/*/evaluation_results.json` |

Tuning caveats (from the evidence, not opinion):
- The 10-epoch proxy scores are 8.2–8.9%, so the three methods are separated by less than 1 percentage point of a very noisy signal.
- The proxy ranking did not hold at full length: grid had the 2nd-best short run but was the worst final model (52.39% < baseline 53.06%).
- All tuning and final runs used the current `src/models/scratch_resnet.py` (see B9 on the architecture question).

#### D. Explainability (Grad-CAM)

| ID | Requirement | Status | Evidence | What's missing |
|---|---|---|---|---|
| D1 | Grad-CAM implemented | 🟡 | Own hook-based implementation: `src/training/visualize_scratch_resnet.py:gradcam` L140–155 (target `model.layers[-1]`) | Lives inside a script in `training/`, not a reusable module; hard-wired to the scratch model and `IMAGE_SIZE` |
| D2 | Scratch AND transfer | 🟡 | Scratch only | ❌ for ResNet-50 / EfficientNet-B3 |
| D3 | Correct and wrong examples | 🟡 | `save_gradcam_grid` L158–184: 8 incorrect + 8 correct, random with seed 42 → `outputs/scratch_resnet_visualizations/gradcam_examples.png` | Built on the broken run (D5) |
| D4 | Saved and analyzed (written observations) | ❌ | Figures saved; no written analysis anywhere | Observations |
| D5 | Same correct pipeline as reported accuracy | ⚠️ | Generated in the same run that measured 22.6% (`notebook40ff6ec293.ipynb` cell 10) | Must be regenerated after B9 is resolved |

#### E. Experiment tracking

| ID | Requirement | Status | Evidence | What's missing |
|---|---|---|---|---|
| E1 | Tool used | ❌ | Searched `src/`, `tests/`, `configs/`, `requirements.txt`, all notebooks: no `mlflow`, `wandb` or `tensorboard` | Everything |
| E2 | Params / metrics / curves / checkpoint logged | ❌ | Only local CSV/JSON (`history.csv`, `config.json`, `evaluation_metrics.json`) | — |
| E3 | Run comparison + screenshots | ❌ | — | — |

#### F. Benchmarking

| ID | Requirement | Status | Evidence | What's missing |
|---|---|---|---|---|
| F1 | Compare with published / open-source results | ❌ | Nothing found (only hit for "benchmark" is `cudnn.benchmark`, `train_scratch_resnet.py:60`) | Everything |
| F2 | Fair: same split + metrics | ❌ | — | Note: our train split is 5,092 images, not the official 5,994, because validation was carved from it; this must be stated |
| F3 | Differences explained | ❌ | — | — |

#### G. Visualizations (Matplotlib; all use `matplotlib`)

| ID | Requirement | Status | Figures found |
|---|---|---|---|
| G1 | Data | 🟡 | `outputs/eda/`: `class_distribution.png`, `test_class_distribution.png`, `image_dimensions.png`, `image_quality.png`, `caption_statistics.png`, `augmentation_examples.png`, `perceptual_duplicate_review.png`, `perceptual_duplicate_review_final.png`. **Missing:** `sample_images.png` (gitignored), word-frequency plot, aspect-ratio plot |
| G2 | Training curves | ✅ | `outputs/baseline/{loss_curves,accuracy_curves,training_curves}.png`; `outputs/transfer_learning/{resnet50,efficientnet_b3}/{feature_extraction,fine_tuning}/training_curves.png`; `outputs/scratch_resnet_visualizations/training_curves.png` |
| G3 | Model comparison / architecture / tuning / final | 🟡 | `outputs/scratch_resnet_visualizations/model_comparison.png` only. **Missing in repo:** tuning plots (`best_score_comparison.png`, `search_space_coverage.png`, `final_validation_curves.png`; Kaggle only), any basic-CNN vs ResNet architecture plot |
| G4 | Grad-CAM | ⚠️ | `outputs/scratch_resnet_visualizations/gradcam_examples.png`, `prediction_examples.png`, `confidence_distribution.png`, `lowest_class_accuracy.png`, `confusion_matrix_top_errors.png` (all from the 22.6% run) |

#### H. Engineering

| ID | Requirement | Status | Evidence | What's missing |
|---|---|---|---|---|
| H1 | Python + PyTorch only | ✅ | All imports: torch, torchvision, sklearn (metrics only), datasets, optuna, pandas, matplotlib; no TF/Keras | — |
| H2 | Modular; encoder swappable; no duplication | 🟡 | `src/data`, `src/models`, `src/training` exist. `src/evaluation/` and `src/visualization/` are **empty** (and untracked, since git ignores empty dirs) | Duplication: **3 training loops** (`train_scratch_resnet.train` L332–396, `tune_scratch_resnet.run_trial` L144–165 is a copy of it, `transfer_learning._train_epoch` L63); **3 evaluate/predict functions** (`train_scratch_resnet.evaluate` L225, `transfer_learning._evaluate_epoch` L84, `visualize_scratch_resnet.predict` L102); **2 identical checkpoint loaders** (`load_checkpoint` L404 vs `restore_model` L89); **3 transform definitions** (`transforms.py`, `make_transforms`, `transfer_dataset.py`). The scratch model can't be dropped into the transfer loop or vice versa. Mixed import styles (`from models.…` via `sys.path` hack vs `from src.…`) |
| H3 | SOLID / patterns | 🟡 | One factory: `create_transfer_model` (if/elif, `transfer_learning.py:20`); transfer + tuning are config-driven | No registry, no common Trainer/Task abstraction, no model factory covering the scratch model |
| H4 | Hyperparameters in configs | 🟡 | `configs/eda.yaml`, `transfer_learning.yaml`, `hyperparameter_tuning.yaml` | **No config for the scratch model**: `IMAGE_SIZE=128`, `CACHE_SIZE=144`, mean/std (duplicated from `eda.yaml`), augmentation params, dataset IDs (L158, L190), `num_workers=0` all hard-coded in `train_scratch_resnet.py`; hyperparameters only as argparse defaults |
| H5 | CLI with train + predict | ❌ | `src/cli.py` is **0 bytes**. `python -m src.cli --help` and `python -m src.cli train --task classification` print nothing, exit 0 | Entire CLI; no predict/inference path exists anywhere |
| H6 | Notebooks for experiments only | 🟡 | Final code is `.py` | The tuning and final results exist **only** as notebook output; `visualize_scratch_resnet.py` was authored via `%%writefile` in a notebook. Three notebooks sit at the repo root (`DLproj.ipynb`, `notebook0ce43d1600.ipynb`, `notebook40ff6ec293.ipynb`) |
| H7 | README setup + exact train/inference commands | 🟡 | `README.md` L9–27: setup + EDA commands only; `docs/PROJECT_NOTES.md`, section 1 has transfer train/eval; `docs/PROJECT_NOTES.md`, section 2 has tuning | No scratch-training command in any README (only the script docstring); **no inference command anywhere**; `outputs/baseline/README.md` L71 points to a deleted script |
| H8 | requirements complete + pinned | 🟡 | `requirements.txt` (12 entries) | **`tqdm` imported but not listed**; **nothing pinned** (no versions); torch/torchvision unpinned (Kaggle run used torch 2.11.0+cu128) |
| H9 | No large files in outputs; .gitignore OK | ⚠️ | `.gitignore` covers transfer `.pth`, big EDA CSVs, `.venv` | **`outputs/baseline/best.pth` (45 MB) committed**; `notebook40ff6ec293.ipynb` 3.4 MB of outputs; untracked `outputs/transfer_learning/DLproj.ipynb` duplicate |
| H10 | Tests exist | 🟡 | 16 tests: `test_clean_phase2.py` (1), `test_hyperparameter_tuning.py` (10), `test_transfer_learning.py` (2), `test_transforms.py` (3) | No tests for scratch train/eval, metrics, eval consistency, Grad-CAM, CLI. **UNVERIFIED** whether they pass (torch not installed locally; run `python -m unittest discover -s tests -v`) |

#### I. Team / GitHub

| ID | Requirement | Status | Evidence |
|---|---|---|---|
| I1 | Incremental commits from the start | ✅ | 29 commits, 2026-10-25 → 2026-11-03; PRs #1–#6 from per-person branches (`person1-baseline-cnn`, `person1-experiment-9`, `transfer-learning`, `hyperparameter-tuning`); all branches fully merged into main. Some bulk uploads ("Created using Colab", "Add files via upload") |
| I2 | Commits from multiple individual accounts | 🟡 | See the table below. Several people commit under multiple identities |
| I3 | Submittable at the 1 Nov deadline | 🟡 | At 2026-11-01 23:59 (+0200), `main` was at `61e8ac2` (Oct 29): EDA, basic CNN results, scratch ResNet, transfer learning, comparison. Tuning code was on `hyperparameter-tuning` (last commit 11-01 19:33) and was **merged 11-02 00:59**; final-retraining notebook uploaded 11-02 00:50; Grad-CAM 11-03. Whether that counts as on time depends on the deadline timezone and whether branches count |

Commits per person (identities merged by email/name):

| Person | Identities | Commits | Substantive content |
|---|---|---|---|
| TokaElsaayed | 1 | 11 (6 are PR merges) | Initial upload, EDA pipeline (31 files, `3f5b242`), removal of basic CNN files |
| logine | `logine`, `logineomar`, `logineomae` (email typo `gmailcom`) | 6 | Basic CNN, Experiment 9 scratch ResNet + training script |
| Maryamabdelmoniem | 1 | 5 | Transfer-learning pipeline + results, comparison table, `DLproj.ipynb` |
| caroleid | `caroleid`, `Caroleid590` | 4 | Hyperparameter tuning (grid/random/Optuna/final), Kaggle notebook |
| JanaHasheesh | 2 (emails differ only in case) | 2 | Grad-CAM/visualization script + outputs (11-03, the 22.6% run), Kaggle notebook upload |

Flag: JanaHasheesh has 2 commits, both after the 1 Nov date, and the main one contains the broken 22.6% results. Several people use multiple author identities; consider a `.mailmap` so `git shortlog` attributes work correctly.

#### J. Report readiness

| Report section | Material in repo? | Where / gap |
|---|---|---|
| Introduction | ❌ | Nothing |
| Data | ✅ mostly | `README.md` findings table + `outputs/eda/*`; missing sample-images figure (gitignored), word-frequency plot |
| Models | 🟡 | `outputs/baseline/README.md` (scratch), `README_basic_cnn.md`, `docs/PROJECT_NOTES.md`, section 1; the scratch architecture description doesn't mention the stem stride (relevant to B9) |
| Experiments | 🟡 | Basic CNN, Exp 9, transfer FE/FT (`comparison_all_experiments.csv`); Exps 2–8 absent |
| Hyperparameter tuning | 🟡 | Method: `docs/PROJECT_NOTES.md`, section 2; results: only in `notebook0ce43d1600.ipynb` |
| Experiment tracking | ❌ | Nothing |
| Evaluation | 🟡 | Transfer: full metrics. Scratch: accuracy only, unverified |
| Explainability | ⚠️ | Figures from the broken run; no text |
| Benchmarking | ❌ | Nothing |
| Final selection | ❌ | Nothing |
| Failures & limitations | 🟡 | README checklist lists EDA gaps; basic CNN "interpretation" paragraph; nothing on modeling failures |
| Team contributions | 🟡 | Derivable from git (table above); no written section |
| References | ❌ | No citations anywhere |

---

### B9 detail: likely causes of 22.6% vs 56.04% (code reading only)

Facts:
- The committed `outputs/baseline/best.pth` stores `epoch=91` and `best_val_accuracy=0.5339265850945495`, identical to `history.csv` row 91. So it **is** the Experiment 9 checkpoint.
- The 22.6% run loaded exactly this file (`/kaggle/working/Deep-project/outputs/baseline/best.pth`, cloned from main).

| Candidate | Verdict from code | Evidence |
|---|---|---|
| Input size (128 vs 224) | Ruled out | Both paths use `IMAGE_SIZE=128`, `CACHE_SIZE=144` from the same module (`visualize_scratch_resnet.py:35–37` imports them) |
| Resize/crop order | Ruled out | Both: `Resize(144)→CenterCrop(144)→CenterCrop(128)` (`train_scratch_resnet.py:114,134–138`; `visualize_scratch_resnet.py:68–72`) |
| Normalization | Ruled out | Same `DEFAULT_MEAN/STD` constants imported |
| Label order / mapping | Ruled out between the two scripts | Both take `int(row["label"])` from `splits.csv`; class names are only for display |
| Checkpoint loading | Ruled out for key mismatch | Both use `strict=True` on `model_state_dict`; keys use `fc.*`, no `module.`/`_orig_mod.` prefix (read from the pickle) |
| eval() / BatchNorm | Ruled out | Both call `model.eval()` |
| TTA | Ruled out | 56.04% is the no-TTA number; 22.6% is no-TTA |
| AMP vs FP32 | Can't explain 33 points | Visualization runs FP32, training eval uses autocast; changes only a few predictions |
| **Model definition differs from the one that trained the checkpoint** | **Most likely; UNVERIFIED** | The original notebook (`git show 4648d05:notebooks/experiment_9_scratch_resnet.ipynb`, cell 8) defines the stem as `Conv2d(3,64,kernel_size=3,stride=2)`; `src/models/scratch_resnet.py:50` uses **`stride=1`**. A stride has no weights, so `strict=True` loads silently and the network then runs on 2× larger feature maps than it was trained on. That notebook names the head `classifier`, while the checkpoint uses `fc`, so the exact training code isn't in the repo |
| The 56.04% itself | UNVERIFIED | Not produced by any committed code or saved output. `train_scratch_resnet.py --mode evaluate` shares every component with the visualization script, so it would most likely also give about 22.6% |

The test that settles it: evaluate the checkpoint on the **validation** split (899 images) with `stem_stride=1` and with `stem_stride=2`. Whichever reproduces 53.39% is the training architecture. This needs no test data and only a few minutes on CPU or GPU.

Related evidence: the Kaggle 100-epoch retrain of the current stride-1 model with Experiment 9 settings reached 53.06% val / 56.96% test (`notebook0ce43d1600.ipynb`). So the stride-1 model is a valid model in its own right, but it may not be the model inside `best.pth`.

---

### 2. Blocking issues (ranked)

1. **Scratch ResNet results are unreproduced and contradicted (B9).** 56.04% has no reproducing code or output; the only repo evaluation of the same checkpoint gives 22.63%. Everything built on it (scratch per-class results, confusion matrix, Grad-CAM, the scratch row of the comparison) is untrustworthy.
2. **Architecture ambiguity of `ScratchResNet` (B9/C6).** The repo model file (stem stride 1) probably differs from the model that trained `best.pth` (stride 2 in the original notebook). Until resolved, the "Experiment 9" architecture description, tuning results and final retrain describe a possibly different network than the reported baseline.
3. **Transfer checkpoints absent (B8).** ResNet-50 / EfficientNet-B3 metrics can't be re-evaluated, and Grad-CAM for transfer models can't be produced without the `.pth` files (or a retrain).
4. **Two versions of the transfer results (B12).** `comparison_all_experiments.csv` (70.37 / 66.33) and `evaluation_metrics.json` (70.31 / 66.29) disagree; which run is authoritative isn't stated.
5. **Tuning results live only on Kaggle (C2–C7).** The required method comparison (score, trials, time) isn't in the repo.
6. **Basic CNN val == test == 10.01% (B10).** Possibly a copy error; its code is deleted and its curves were reconstructed by hand.
7. **Missing required components:** experiment tracking (E), CLI with predict (H5), benchmarking (F), Grad-CAM for transfer + written analysis (D2/D4), metric explanations (B5), final model selection (B11).

---

### 3. To do to finish Milestone 1 (prioritized)

| # | Task | Effort | GPU? |
|---|---|---|---|
| 1 | Diagnose B9: evaluate `best.pth` on validation with stem stride 1 vs 2 (+ AMP on/off); then test with the winner. Record the cause | S | No (CPU OK for 899 val images; test faster on GPU) |
| 2 | Fix the model definition / make one shared eval transform + loader + metrics module used by train, eval, visualize; add an eval-consistency test | M | No |
| 3 | Compute scratch macro P/R/F1, confusion matrix, test loss with the fixed pipeline | S | Yes (or slow CPU) |
| 4 | Recover transfer checkpoints from Kaggle/Colab/Drive (or retrain EffNet-B3 FE ≈35 min, R50 ≈1–1.5 h on T4) | S–L | Yes if retraining |
| 5 | Resolve which transfer numbers are authoritative (70.31 vs 70.37, 66.29 vs 66.33) | S | No |
| 6 | Extract tuning + final-retrain outputs from Kaggle into `outputs/hyperparameter_tuning/` (file list in C7) | S | No |
| 7 | Implement `src/cli.py` (train / evaluate / predict, `--task classification`) | M | No |
| 8 | Add experiment tracking (MLflow or W&B), log at least the final runs, backfill past results tagged as such, take screenshots | M | Yes for live runs |
| 9 | Move Grad-CAM to a module; run on scratch (fixed) + EfficientNet-B3; correct/wrong examples; write observations | M | Yes |
| 10 | Benchmarking: published CUB results table with citations + at least one open-source model (e.g. CLIP zero-shot) on our test split; gap explanation | M | Yes (CLIP inference) |
| 11 | Write metric explanations, final model selection + reason, FT-vs-FE explanation, limitations | S | No |
| 12 | Repo hygiene: pin requirements + add `tqdm`; remove/relocate root notebooks; fix stale README references to deleted scripts; decide on committed 45 MB `best.pth`; commit `sample_images.png` or regenerate it for the report; add `.mailmap` | S | No |
| 13 | EDA gaps: word-frequency plot, aspect-ratio plot, within-image duplicate-caption check, lowercasing/punctuation decision documented | S | No |
| 14 | Reconcile EDA decisions with model inputs (224 px / light-medium aug vs what models actually use) in the report, or document why they differ | S | No |
| 15 | Run the test suite in a torch environment and record the result | S | No |

---

### 4. Questions for the team

1. Which code/notebook produced the **56.04%** test accuracy and the `best.pth` checkpoint? The committed notebook names the head `classifier` but the checkpoint uses `fc`. Was the stem stride 1 or 2 in that run?
2. Where are the **ResNet-50 and EfficientNet-B3 `.pth`** files (Kaggle output, Colab/Drive, a laptop)?
3. Which transfer evaluation is authoritative: `evaluation_metrics.json` (70.31%, 66.29%) or `comparison_all_experiments.csv` (70.37%, 66.33%)? Commit `502af81` replaced the predictions; why?
4. Can someone export the **Kaggle tuning outputs** (`carolleid/notebook7edfc21ea0/hyperparameter_tuning` and `/kaggle/working/hyperparameter_tuning/final`)?
5. Were **Experiments 1–8** run? If so, where are their results?
6. Is the basic CNN's **val = test = 10.01%** correct, or a copy error?
7. What is the exact **deadline** (date, time, timezone), and does work on unmerged branches count?
8. How many **team members** are there, and is everyone represented in the author list (5 people found)?
9. Was the EDA's 224 px / light-medium augmentation plan intentionally dropped for the scratch model (128 px, custom aug)? If so, why?
10. Has anyone run the unit tests recently, and did they pass?

## 6. Task 2.1 colorization: handoff from Member 1 (data + evaluation) to Member 2 (model + training)

*Was `docs/report/colorization_HANDOFF.md`.*

Everything below is on `main` and was tested on Colab/Kaggle (53 unit tests, all passing; 1 skipped on purpose). Run it with `notebooks/colorization_launcher.ipynb`.
Reasons behind each choice: `docs/PROJECT_NOTES.md`, section 7.

### 1. Data in 4 lines

```python
from src.data.colorization_source import load_config
from src.data.colorization_dataset import make_loader

cfg = load_config(root="/content/colorization")        # configs/colorization_data.yaml
train_loader = make_loader("train", cfg)                # shuffled, augmented, batch 64, 2 workers
val_loader = make_loader("validation", cfg)             # fixed center crop, not shuffled
for batch in train_loader:
    L, ab, ids = batch["L"], batch["ab"], batch["id"]   # [B,1,128,128], [B,2,128,128], list of str
```

- **Build the image cache first (once per session, under 1 minute):**
  `python scripts/cache_colorization.py --root /content/colorization`. Without it, every epoch decodes JPEGs again.
- **Images per split:** train 5,088 · validation 899 · test 5,790. These are `outputs/eda/splits.csv` minus 8 grayscale photos (`outputs/colorization/excluded_grayscale.csv`).
- **Augmentation:** train only. Random resized crop (scale 0.6–1.0) and horizontal flip. No color augmentation: the colors are the target.

#### Data flow: L in, ab out

```
real photo (RGB)
      │  dataset (Member 1): rgb_to_lab
      ▼
 L  [1×128×128]  ──►  MODEL (Member 2)  ──►  ab  [2×128×128]   (predicted colors)
 the input                                     the output
      │                                         │
      └──────────────┬──────────────────────────┘
                     ▼  lab_to_rgb(L, ab)   (Member 1, after the model)
              colored photo (RGB) → metrics (PSNR, SSIM…) and figures
```

| | What | Shape | Range |
|---|---|---|---|
| **Model input** | L = the gray photo | `[B, 1, 128, 128]` | −1 … 1 |
| **Model output** | ab = the predicted colors | `[B, 2, 128, 128]` | −1 … 1 (a final `tanh` fits) |
| **Training target** | the real ab from the dataset | `[B, 2, 128, 128]` | −1 … 1 |

- **The model never outputs RGB.** L is already known, so predicting RGB would make it re-create the brightness it was given. RGB is made only **after** the model, by `lab_to_rgb(L, ab)`, for the metrics and the figures.
- **Inside the model:** the encoder was trained on 3-channel RGB. Turn L into a gray 3-channel image with `l_to_gray_rgb(L)` and apply the encoder's mean/std (section 3). The model's interface stays **L in → ab out**.

### 2. Scaling (do not change; defined once in `src/data/color.py`)

| Channel | Lab range | Model range | Formula |
|---|---|---|---|
| L | 0 … 100 | −1 … 1 | `L / 50 − 1` |
| a, b | about −110 … 110 | −1 … 1 | `ab / 110` |

- **Model interface:** `forward(L [B,1,H,W]) -> ab [B,2,H,W]`, in the same [−1, 1] scale. A final `tanh` fits this range exactly.
- **Back to RGB:** always `lab_to_rgb(L, ab)`, which returns RGB in [0, 1], clipped. It is the only conversion used by the metrics and the figures.
  - With the default kornia backend it is differentiable, so it can also be used for a loss in RGB. The scikit-image fallback is not differentiable.

### 3. Encoder: the scratch ResNet (`outputs/baseline/best.pth`)

- **Load it** with `load_checkpoint` from `src/training/train_scratch_resnet.py`:
  ```python
  from pathlib import Path
  from src.training.train_scratch_resnet import load_checkpoint
  classifier, saved = load_checkpoint(Path("outputs/baseline/best.pth"), device)   # a Path, not a str
  encoder_parts = classifier.stem, classifier.layers   # use these; drop classifier.pool / .dropout / .fc
  ```
  - It must use **stem stride 2** (which `load_checkpoint` does). A stride-1 model loads without any error but is wrong; this was the 22.6% bug in Milestone 1.
  - The checkpoint holds epoch 91, val accuracy 53.39%, and 11.17 M encoder parameters. The `fc` head is not needed.
- **Input:** 3-channel RGB at 128×128, normalized with the **train** statistics:
  - mean `[0.4846, 0.4991, 0.4327]`
  - std `[0.2320, 0.2275, 0.2661]`
  - (`DEFAULT_MEAN`, `DEFAULT_STD` in the same file)
- **Suggested way to feed L:** `l_to_gray_rgb(L)` (from `src/data/color.py`), then apply that normalization. This is a suggestion; Members 2 and 5 make the final call.
- **Feature maps for a 128×128 input** (measured on Colab):

| Output of | C×H×W | Natural skip connection |
|---|---|---|
| stem | 64×64×64 | 1/2 resolution |
| layers[0] | 64×64×64 | 1/2 |
| layers[1] | 128×32×32 | 1/4 |
| layers[2] | 256×16×16 | 1/8 |
| layers[3] | 512×8×8 | bottleneck |

- **Decoder size:** the decoder needs **4 upsampling steps** (8 → 16 → 32 → 64 → 128). The stem already halves the resolution, so there is no 128×128 skip connection. L itself can serve as one.

### 4. Evaluate a model

```python
from src.evaluation.colorization_metrics import evaluate_model, update_runs_table
from src.visualization.colorization_figures import run_figures

summary, per_image = evaluate_model(model, val_loader, device)   # dict of means + per-image DataFrame
update_runs_table(cfg["output_dir"] / "runs.csv", "unet_l1", "validation", summary, notes="L1, 30 epochs")
run_figures(cfg, "validation", model, "unet_l1", device)          # triplets, best/worst, metric comparison
```

- For a single batch: `evaluate(pred_rgb, target_rgb)`. It returns the keys `psnr`, `ssim`, `mae`, plus `per_image` lists.
- **Lower bound:** the gray image (ab = 0) scored as a prediction (`outputs/colorization/grayscale_baseline.json`, measured on Colab 2026-12-05). A model must beat it on PSNR, SSIM and MAE, **and** show real colorfulness. (Result, 2026-12-08: the final model beats it on PSNR and MAE but not on test SSIM, 0.9236 against 0.9238.)

| Split | n | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ (×255) | Colorfulness: prediction / ground truth |
|---|---:|---:|---:|---:|---:|
| validation | 899 | **22.67** | **0.926** | 0.0586 (14.9) | 0.00 / 38.0 |
| test | 5,790 | **22.68** | **0.924** | 0.0582 (14.8) | 0.00 / 37.9 |

- **Report colorfulness next to PSNR.** PSNR rewards safe grayish colors: the gray image already scores 22.7 dB.
  - Per image, the baseline's PSNR correlates **−0.94** (Spearman) with how colorful the real photo is. PSNR therefore mostly measures the photo, not the colorization.
  - Always look at `best_worst_*.png` as well.
- **Tracking:** use `get_tracker("mlflow", experiment="cub200-colorization")` from `src/tracking`. The baseline run above was **not** logged to MLflow. To add it, run `python -m src.evaluation.colorization_metrics --root /content/colorization --tracker mlflow`.

### 5. Rules we agreed on

- **Choices are made on validation only.** Use **test** only once, for the final chosen model: `evaluate_model` on `make_loader("test", cfg)`, and `run_figures(..., "test", ...)` for the report.
- **Never re-split.** Never change `splits.csv`, the exclusion list or the scaling.
- **Every script takes `--smoke`** (a few images, CPU).

### 6. What the data looks like (Step 4 EDA, train only: `outputs/colorization/eda/findings.md`)

- **Most pixels are near gray:** 41% have chroma below 10, and 66% below 20.
- **Colors lean warm:** b has mean +9 and std 19; a has mean −3 and std 10. The "safe" average color is **brownish/sepia**, so an L1/L2 model will drift there.
- **Bird colors are small, rare patches** (orange, red, blue), so a pixel-averaged loss gives them little weight. If outputs look dull, consider **class-rebalanced or classification-style losses** (Zhang et al., ECCV 2016) or a perceptual/GAN term. That is Member 2's choice.

## 7. Task 2.1 colorization: decisions to defend (Member 1: data and evaluation)

*Was `docs/report/colorization_decisions.md`.*

Each entry gives the decision, the reason, and a likely exam question with a short answer.
New entries are added at the end of each step.

---

### Step 0: encoder checkpoint (`outputs/baseline/best.pth`)

**What the file holds.** A dict with three keys: `epoch` = 91, `best_val_accuracy` = 0.5339, and `model_state_dict` (122 tensors). It contains no saved config and no `module.` / `_orig_mod.` prefixes. `fc.weight` has shape 200×512, so it is the scratch ResNet (Experiment 9), not the old basic CNN.

**Confirmed on Colab (2026-12-05, `scripts/inspect_encoder_checkpoint.py`, `outputs/colorization/encoder_check.json`):**
- `strict=True` load: OK.
- 11.27 M parameters in total, of which 11.17 M belong to the encoder; the `fc` head is not used for colorization.
- The stage shapes below were measured, not just calculated.

**D0.1: Input size and normalization come from the training code, not the file.**
- **Why:** the checkpoint does not store them. They are taken from the script that trained it (`src/training/train_scratch_resnet.py`):
  - 128×128 RGB input (resize to 144, then center crop to 128)
  - normalized with train-split mean `[0.4846, 0.4991, 0.4327]` and std `[0.2320, 0.2275, 0.2661]`
- **Exam question:** "How do you know which preprocessing the encoder expects?" The training script defines it, and the Milestone 1 re-evaluation with exactly this preprocessing reproduced 56.04%.

**D0.2: The stem stride must be 2.**
- **Why:** a stride has no weights, so a stride-1 model loads the same checkpoint without any error. It then sees feature maps twice as large as in training, which caused the 22.6% bug in Milestone 1 (`docs/PROJECT_NOTES.md`, section 3). The encoder must be loaded with `load_checkpoint()`, which uses stride 2.
- **Exam question:** "strict=True passed, so isn't the model guaranteed correct?" No: strict=True only checks parameter names and shapes, and stride is not a parameter.

**D0.3: Stage shapes for a 128×128 input.**

| Stage | C×H×W |
|---|---|
| stem | 64×64×64 |
| layers[0] | 64×64×64 |
| layers[1] | 128×32×32 |
| layers[2] | 256×16×16 |
| layers[3] | 512×8×8 |

- **Consequence:** the stem already halves the resolution, so the decoder needs four 2× upsampling steps (8 → 128). The highest-resolution skip connection is 64×64.

**D0.4: The encoder sees L as a gray RGB image** (proposed by Member 1; Members 2 and 5 make the final call).
- **Why:** the encoder was trained on 3-channel RGB, but colorization input is L. Converting L to a gray RGB image (ab = 0, so R = G = B) and applying the encoder's own mean/std gives it input in a familiar format. The first-layer weights stay pretrained instead of being replaced with a new 1-channel layer.
- **Exam question:** "Why not change the first convolution to 1 channel?" That would discard the trained stem weights. Gray RGB keeps them and matches how a gray photo looks to the encoder.

---

### Step 2: Lab conversion (`src/data/color.py`)

**D2.1: Predict in Lab, not RGB.**
- **Why:** Lab separates lightness (L) from color (a, b). The model gets L as input and only predicts the 2 color channels, so it never has to reproduce brightness, which is already known.
- **Exam question:** "Why not predict RGB directly?" In RGB the model would have to predict all 3 channels, including the brightness it already has. In Lab, the input and the output do not overlap.

**D2.2: Scaling to [−1, 1].**
- L ∈ [0, 100] → L/50 − 1.
- a, b → a/110, b/110.
- **Why 110 and not 128:** real sRGB colors only reach about a ∈ [−86, 98] and b ∈ [−108, 95]. 110 is the smallest round number that covers them, so no real pixel is clipped. 128 (the full Lab definition range) would leave about 15% of [−1, 1] unused, so the network's outputs would have to be smaller for the same colors.
- **Why [−1, 1] at all:** it matches a `tanh` output layer and keeps L and ab on similar scales.
- **Where it is checked:** a test shows that pure blue reaches |b| ≈ 0.98, so the range is used almost fully.

**D2.3: One conversion function for everyone.**
- **Why:** `lab_to_rgb` is the only way back to RGB for metrics, figures and the benchmark. If two people convert differently, their PSNR values are not comparable.

**D2.4: kornia first, scikit-image as fallback.**
- **Why:** kornia converts whole batches on the GPU and is differentiable, so a loss can also be computed in RGB if Member 2 wants it. scikit-image runs only on the CPU, one image at a time. It is a fallback when kornia is missing, and a test checks the two agree to within 0.01 (scaled units).

**D2.5: Always convert in float32.**
- **Why:** under mixed precision the model may output float16, and the Lab formulas (cube roots, matrix products) lose visible precision in float16.

**D2.6: `lab_to_rgb` clamps its input and clips its output.**
- **Why:** a model can predict values slightly outside [−1, 1], and some valid Lab colors fall outside what sRGB can show. Clamping to [−1, 1] and clipping RGB to [0, 1] is what any screen would show anyway, and it keeps the metrics well defined.

**D2.7: `l_to_gray_rgb(L)` = Lab → RGB with ab = 0.**
- **Why:** it gives the exact gray image the model sees. It is used:
  - for the input column in the figures
  - for the grayscale baseline (the lower bound for every metric)
  - as the 3-channel input for the encoder (D0.4)

**Tests (`tests/test_color.py`):**
- Round trip on random images has max error < 1e-2.
- The 8 corners of the RGB cube (the most saturated colors) survive the round trip.
- Known values: black → L = −1; white → L = 1 and ab = 0; gray → ab = 0.
- Out-of-range input gives valid RGB.
- Gray RGB has equal channels.
- Gradients flow through the conversion.
- kornia and scikit-image agree.

---

### Step 3: dataset (`src/data/colorization_source.py`, `src/data/colorization_dataset.py`, `scripts/cache_colorization.py`, `configs/colorization_data.yaml`)

**Final counts** (splits.csv minus grayscale images):

| Split | In splits.csv | Grayscale excluded | Used |
|---|---:|---:|---:|
| train | 5,092 | 4 | **5,088** |
| validation | 899 | 0 | **899** |
| test | 5,794 | 4 | **5,790** |

**D3.1: The split comes only from `outputs/eda/splits.csv`.**
- **Why:** every milestone must use the same train/validation/test images. Re-splitting could move a test image into training (leakage) and would make results incomparable with Milestone 1.

**D3.2: The image ID is the file name without `.jpg`, not the `id` column.**
- **Why:** `id` in splits.csv is the row number inside each Hugging Face dataset, so it restarts at 0 for the test set. Train id 0 and test id 0 are two different photos. The file name is unique across all 11,785 images.
- **Exam question:** "How do you know no image is in two splits?" A check (`check_disjoint`) runs in the cache script and in the tests.

**D3.3: Exclude the 8 grayscale photos (4 train, 4 test).**
- **Why:** a grayscale photo has ab = 0 everywhere.
  - As a training target, it teaches "predict gray".
  - As a test target, any color the model adds counts as an error, even if it is correct for the bird.
- **Rule:** the image is stored in a gray mode, or R == G == B at every pixel. All 8 are stored in mode `L`. This is the same list as the Task 1.1 EDA, found again by our own scan (`excluded_grayscale.csv`).
- **Is excluding test images allowed?** Yes. This is a data-validity filter decided **before** looking at any result: these images have no color ground truth. It is not a choice made to improve a score.
- **Borderline case:** `California_Gull_0012_41272` is stored as RGB but its channels differ by at most 4/255 (almost gray). It is **kept**, because the agreed rule is exact R == G == B. It can be excluded with `gray_max_channel_diff` in the config.

**D3.4: 128×128 images, made exactly like the encoder's input.**
- **Pipeline:** resize the short side to 144, center crop to 144, then crop 128. This is the same pipeline the scratch ResNet was trained and evaluated with, so the encoder sees the image sizes and object scales it knows.

**D3.5: Augmentation is geometric only, and on train only.**
- **Train:** random resized crop (scale 0.6–1.0) and a 50% horizontal flip. Validation and test: center crop only, so their scores are deterministic.
- **No color jitter, hue, saturation, brightness or random grayscale:** in colorization the colors ARE the label. Changing them would teach wrong colors.
- **Scale 0.6, not 0.35 as in Milestone 1:** a strong crop zooms in a lot, which blurs the image and often cuts the bird. Colorization needs the whole scene to choose colors.
- **Flip is fine:** birds have no left/right color rule.

**D3.6: Crop and flip happen before the split into L and ab.**
- **Why:** the input (L) and the answer (ab) must describe exactly the same pixels. A test uses a half-blue, half-yellow image and checks, after random crops and flips, that bright pixels are still yellow and dark pixels are still blue.

**D3.7: Cache uint8 RGB at 144×144, not Lab.**
- **Why cache at all:** decoding 5,088 JPEGs every epoch makes the GPU wait for the CPU. The cache does this once.
- **Why RGB and not Lab:**
  - uint8 RGB is exact (no extra rounding).
  - It is half the size of float16 Lab. Measured on Colab: train 302 MB, validation 53 MB, test 344 MB (699 MB in total), built in 50 s.
  - The random crop must happen in RGB before the L/ab split anyway.
  - Converting a 128×128 image to Lab is cheap.
- **Safety:**
  - The cache stores the image IDs and the resize size, and is refused if they no longer match splits.csv minus the exclusions.
  - The cache script checks that cached items are bit-identical to the raw JPEG pipeline.
  - The cache lives in `/content/colorization` (the Colab session), is never committed, and is ignored by git.

**D3.8: Lab conversion happens per image in the dataset (CPU workers).**
- **Why:** it keeps the agreed interface (the dataset returns L and ab) and the model code simple. At 128×128 it costs much less than reading the image.

**Tests (`tests/test_colorization_dataset.py`):**
- Keys, shapes and ranges.
- Grayscale images are excluded and listed, and counts equal splits.csv minus the exclusions.
- No ID appears in two splits.
- Validation is deterministic and train is augmented.
- Augmentation is geometric only.
- L and ab share the same geometry.
- The cache equals the raw pipeline, and a stale cache is refused.
- Real split sizes: 5,092 / 899 / 5,794 → used 5,088 / 899 / 5,790.

---

### Step 4: colorization EDA (`src/visualization/colorization_eda.py`, `outputs/colorization/eda/`)

**D4.1: Train split only.**
- **Why:** anything we learn from the EDA can influence choices (loss, color balancing). Looking at validation or test colors would leak information from data that must stay unseen. A test checks that the EDA only ever opens the train split.

**D4.2: The pixels the model actually sees.**
- **Why:** the EDA uses the same center-cropped 128×128 images the model is trained and evaluated on, with grayscale photos excluded. Statistics on full-size originals would describe different pixels.

**D4.3: A 2D (a, b) histogram on a log scale.**
- **Why 2D:** a and b together define a color, so the 2D view shows which colors exist (e.g. browns = small positive a and b).
- **Why log scale:** the peak near gray is orders of magnitude taller than the rest and would hide everything else on a linear scale.

**D4.4: "Most pixels are near gray" explains dull outputs.**
- **Argument:** an L1/L2 loss is minimized by predicting the median/mean color when the model is unsure. If most pixels are near (0, 0), that prediction is "almost gray", so the outputs look desaturated. This is the argument of Zhang, Isola & Efros (ECCV 2016).
- **Consequence for evaluation:** the grayscale baseline (ab = 0) will already get a good PSNR. PSNR alone can't show whether a model produces real color, which is why we also report colorfulness (Step 5).

**D4.5: Colorfulness metric (Hasler & Süsstrunk, 2003).**
- **What it is:** a standard single-number measure of how colorful an image looks, computed from the opponent channels R−G and (R+G)/2−B. It also has named levels ("slightly", "moderately", "quite" colorful), which makes the histogram easy to read.
- **Reported next to it:** the mean chroma √(a²+b²) per image, in Lab units, the same space the model predicts in.

**Step 4 results** (Colab/Kaggle 2026-12-05; `outputs/colorization/eda/summary.json`). Train only: 5,088 images, 83.4 M pixels.

| Number | Value | Meaning |
|---|---|---|
| Pixels with chroma < 10 / < 20 | 41.1% / 65.5% | most pixels are close to gray |
| a mean ± std | −2.6 ± 10.1 | a slight green lean, narrow spread |
| b mean ± std | +9.1 ± 18.9 | a clear **warm (yellow-brown) lean**, twice the spread of a |
| Pixels with \|a\| or \|b\| > 100 | 0.0% | the ab / 110 scaling clips nothing (D2.2 confirmed) |
| Median colorfulness (p10–p90) | 34.3 (15.2–62.9) | a typical photo is "moderately colorful" |
| Images below 33 ("not/slightly colorful") | 47.5% | about half the photos are dull |
| Images at 59 or above ("quite colorful" or more) | 13.0% | few strongly colored photos |

- **Exam point:** the safe guess for a model is not pure gray but **warm brownish (sepia)**, because b leans positive. Strong bird colors (orange, red, blue) are small, rare patches, so a pixel-averaged L1 loss gives them little weight. Expect dull outputs that are good on PSNR and poor on colorfulness.

---

### Step 5: metrics and grayscale baseline (`src/evaluation/colorization_metrics.py`)

**D5.1: Three agreed metrics, plus colorfulness.**

| Metric | What it measures | Better | Weakness |
|---|---|---|---|
| PSNR = 10·log10(1/MSE), data range 1 | pixel closeness | higher | rewards safe gray/average colors: a wrong saturated color costs much more than a dull guess |
| SSIM (Wang et al. 2004, 11×11 Gaussian, σ = 1.5) | local structure (mean, contrast, correlation) | higher (max 1) | structure comes mostly from L, which the model gets for free, so even the gray image scores high |
| MAE on RGB [0, 1] (also ×255) | average color error | lower | like PSNR, favors the median color |
| Colorfulness (Hasler & Süsstrunk) of prediction vs ground truth | how colorful the output is | closer to ground truth | not a similarity score; it is there to expose the PSNR weakness |

**D5.2: Average per image, then over the dataset.**
- **Why:** every photo counts equally. One MSE over the whole dataset would let large errors on a few photos dominate.
- **It also gives per-image scores,** which are needed to find the best and worst cases.

**D5.3: Perfect prediction = 100 dB, not infinity.**
- **Why:** MSE is clamped at 1e-10, so PSNR stays finite and dataset averages remain defined. A test checks that identical images give 100 dB.

**D5.4: Both prediction and ground truth go through `lab_to_rgb` with the same L.**
- **Why:** only the predicted colors differ, so the metric measures color, not conversion noise.

**D5.5: Grayscale baseline = the input itself scored as a prediction (ab = 0).**
- **Why:** it is the score of doing nothing, the **lower bound**. It is computed on validation (for development) and test (for the report).
- **Test-set use:** this is one of the two places where test is used: `evaluate()` and `grayscale_baseline()`. No choice is made from it.

**D5.6: SSIM from torchmetrics** (pinned `torchmetrics>=1.0`).
- **Why:** it is batched, runs on the GPU and returns one value per image. A test checks it agrees with scikit-image's SSIM to within 0.02 (they handle image borders slightly differently).

**D5.7: A runs table, `outputs/colorization/runs.csv`.**
- **What:** one row per (run, split).
- **How it is filled:** the baseline fills its rows, Member 2 adds one row per model with `update_runs_table`, and the comparison bar chart reads it.

### Step 6: figures (`src/visualization/colorization_figures.py`, stub `src/models/colorization_stub.py`)

**D6.1: Built and tested with a STUB model (`GrayscaleStub`, always ab = 0).**
- **Why:** the figures and metrics must work before Member 2's U-Net exists. The stub follows the agreed interface `forward(L) -> ab`, so the real model replaces it without any code change.

**D6.2: Triplets in the order gray input | prediction | ground truth, with PSNR in each title, images chosen with a fixed seed.**
- **Why:** reproducible figures. The same images appear every time, so models can be compared visually.

**D6.3: Best and worst images by PSNR.**
- **Expected result with the stub:** the best images are the least colorful photos, and the worst are the most colorful. This shows directly that PSNR measures closeness to gray as much as color quality.

**D6.4: Figures default to validation.**
- **Why:** test figures are made only once, for the final chosen model.

**Step 5 results: the grayscale lower bound** (Colab 2026-12-05; `outputs/colorization/grayscale_baseline.json`, `runs.csv`)

| Split | n | PSNR | SSIM | MAE (×255) | Colorfulness: pred / ground truth |
|---|---:|---:|---:|---:|---:|
| validation | 899 | 22.67 dB | 0.926 | 0.0586 (14.9) | 0.003 / 38.0 |
| test | 5,790 | 22.68 dB | 0.924 | 0.0582 (14.8) | 0.003 / 37.9 |

**Exam points:**
- **Doing nothing already scores PSNR 22.7 dB and SSIM 0.92.** SSIM is high because the structure is in L, which is given. A trained model therefore has to beat a strong-looking number. A gain of 1–2 dB is meaningful, and colorfulness is what shows whether real color appeared.
- **Validation and test agree to within 0.01 dB,** so the validation set is representative for choosing models.
- **The prediction's colorfulness is 0.003, not exactly 0.** The gray image comes back from `lab_to_rgb` with float rounding (channel differences of about 1e-5). It is effectively zero.

**Step 6 results: figures with the grayscale stub** (Colab 2026-12-05; `outputs/colorization/figures/`)

- **PSNR spread per image** (baseline, validation): min 8.5, median 21.9, max 44.8 dB. 35% of images score below 20 dB. Test gives the same picture: 8.8 / 21.9 / 46.5 dB.
- **Best images (39–45 dB):** seabirds on gray water or asphalt (Northern Fulmar, Forster's Tern, White Pelican, Glaucous-winged Gull). The whole scene is almost colorless.
- **Worst images (8.5–12.3 dB):** birds in **green foliage**, often yellow birds (Bobolink, Common Yellowthroat, Cape May and Blue-winged Warblers, Marsh Wren on an olive background). The error comes mostly from the **background**, not the bird.
- **Key exam point:** the Chipping Sparrow scores 41.9 dB even though its red cap is lost completely. Small bird colors hardly change PSNR. For the gray baseline, PSNR and ground-truth colorfulness have a Spearman correlation of **−0.94** (validation and test). So PSNR here mostly measures **how colorful the photo is**, not how good the colorization is. That is why we also report colorfulness and look at the figures.

## 8. Task 2.2 captioning: handoff from Member 3 (data + evaluation) to Member 4 (model + training)

*Was `docs/report/captioning_HANDOFF.md`.*

Everything below is on branch `caption/data-eval`, tested locally on CPU (all 26 captioning unit tests pass).
On Colab, run it with `notebooks/captioning_data_launcher.ipynb`.
The reasons behind each choice are in `docs/report/captioning_data.md`.

### 1. Data in 6 lines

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

#### Batches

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

### 2. Vocabulary (`outputs/captioning/vocab.json`, the agreed format)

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

### 3. Encoder features (frozen, cached)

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

  56.02% is exactly Task 1's float32 result for this checkpoint (`docs/PROJECT_NOTES.md`, section 3: stride 2, mixed precision off, 3,246 correct). The reported 56.04% (3,247) was measured with mixed precision on.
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

### 4. Scoring a model: one command

**What the evaluation needs from your decoder** (the team plan's interface):
```python
model.generate(features, method="greedy" | "beam", k=...)  # -> list of token-id lists, one per image
```
- `features`: the cached maps, float32 `[B, C, H, W]` (`512×8×8` in the main setting), already on the model's device.
- `k` is passed only for beam search. A decoder that calls it `beam_size` also works.
- `max_len` (26, from `vocab.json`) is passed only if `generate()` has a `max_len` parameter.
- A `[B, T]` tensor is accepted as well as a list. A leading `<start>`, `<pad>` and anything after the first `<end>` are ignored.

**Your checkpoint, in your format.** The command loads it through a **loader hook**: `--loader module.path:function` (or `evaluation.loader` in `configs/caption_data.yaml`):
```python
def load_for_eval(checkpoint_path, vocab, device):       # in your own module
    ...                                                  # build your model, load your weights
    return model, {"vocab_fingerprint": ..., "encoder_sha256": ..., "input_size": 128, "epoch": ...}  # info is optional
```
- `info` is optional, but each key adds a check or a log entry:
  - `vocab_fingerprint`: the command checks it against `vocab.json` (`b8c7177984ad`);
  - `encoder_sha256` and `input_size`: pick and check the features folder;
  - anything else is logged as `train.*` params.
- **Without `info`:**
  - the vocabulary match is not checked, and that is recorded as `vocab_checked = False`;
  - the features come from the config's encoder at its input size (the main `c9f97ff032a5_128`).

**Optional helper**, if you have no checkpoint format yet: `save_decoder_checkpoint(...)` in `src/evaluation/caption_evaluate.py`.
- It writes one file that the default loader reads, so no `--loader` is needed.
- As the plan requires, the **vocabulary is saved with the model**: the whole `vocab.json` content, its fingerprint and its path.
- It also stores the weights, a builder (`function(model_config, vocab) -> nn.Module`), `model_config`, which features you trained on, and `extra`.
```python
save_decoder_checkpoint("<your run folder>/best.pt", decoder, builder="src.models.caption_decoder:build_decoder",
                        model_config={...}, vocab=vocab, features=train_features, vocab_path=cfg["vocab_file"],
                        extra={"epoch": epoch, "val_loss": val_loss})
```

**Then one command** does the rest:
```bash
# validation: choose the model, epoch and decoding here (as often as needed)
python -m src.evaluation.caption_evaluate --checkpoint best.pt --split validation --run caption/m4/lstm-greedy \
    --root /content/drive/MyDrive/dl_project --tracker mlflow
python -m src.evaluation.caption_evaluate --checkpoint best.pt --split validation --decode beam --k 3 \
    --run caption/m4/lstm-beam3 --root /content/drive/MyDrive/dl_project --tracker mlflow
# your own checkpoint format: add --loader your.module:load_for_eval
# test: ONCE, for the final model
python -m src.evaluation.caption_evaluate --checkpoint best.pt --split test --final --run caption/m4/final \
    --root /content/drive/MyDrive/dl_project --tracker mlflow
```
What it does, in this order:
1. **Loads the decoder** through the loader hook and **checks** what it can:
   - the vocabulary fingerprint must equal `vocab.json`'s (`b8c7177984ad`), when the loader gives one;
   - the cached-features folder must come from the encoder SHA-256 the decoder was trained on, when the loader gives one. Otherwise the config's encoder is used.
2. **Generates** one caption per image of the split from the cached features.
3. **Scores** every image with the same metrics, normalization and references as the baselines and BLIP, and computes the diagnostics.
4. **Writes** `outputs/captioning/runs.csv` and `outputs/captioning/scores/<run>/`.
5. **Logs through the shared tracker** (`src/tracking`, experiment `cub200-captioning`; never MLflow directly):
   - **store:** `<ROOT>/tracking/mlflow.db` on Drive (config `tracking.root`), so runs survive the Colab session;
   - **tag** `type` from the plan's set: `experiment` on validation, `final` with `--final`, `smoke-test` with `--smoke`. A run that crashes is marked FAILED by the tracker;
   - **params on every run:** config file, git commit (`-dirty` if tracked code or configs changed; `outputs/` is ignored), encoder SHA-256, `splits.csv` SHA-256, vocabulary fingerprint, input size, seed, features folder;
   - **params for the decoder:** decoding, `k`, `max_len`, loader, checkpoint path and SHA, whether the vocabulary was checked, trainable parameters, `model.*` and `train.*` from the loader's `info`;
   - **metrics:** `<split>_bleu1` to `<split>_cider`, unique share, average length, words used, copied-from-train share;
   - **artifacts:** predictions, scores, per-image table and figures.
6. **Makes the figures:** 8 random examples (seed 42), the best and worst 4 by CIDEr, and the comparison chart (counts from `figures:` in the config).

**Rules and options:**
- The test split is refused without `--final`.
- Defaults for decoding, `k`, batch size and loader come from `evaluation:` in `configs/caption_data.yaml`, the tracker backend, experiment and store from `tracking:`, and BLIP's settings from `benchmark:`; the flags override them.
- Run names: `caption/m4/<description>` for your runs (mine are `caption/m3/...`).
- `--no-figures` and `--no-meteor` skip those steps.

**A predictions file from anywhere** goes through exactly the same scoring and logging:
```bash
python -m src.evaluation.caption_evaluate --predictions preds.json --split validation --run caption/m4/x --tracker mlflow
python -m src.evaluation.caption_metrics score --predictions preds.json --split validation --run caption/m4/x --tracker mlflow  # same, without figures
```
`preds.json` is `{image_id: caption_text, ...}` and must cover every image of the split.

- **In Python:** `evaluate(preds, refs) -> {"bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "meteor", "cider", "n_images"}`.
  - Add `per_image=True` for a per-image table.
  - `diagnostics(preds, train_captions)` gives the unique-caption share, average length, words used and the copied-from-train share.
- **Each caption is scored against all 10 references of its image.**
- **Normalization:** the predictions and references go through the same normalization (lowercase, the vocabulary tokenizer, grey → gray). The same function is used for BLIP.
- **Validation vs test references:**
  - Validation references are cleaned (Task 1.1). Pick the model, epoch and beam size on validation.
  - Test references are raw (Task 1.1 policy). Score the test split **once**, for the final model.
- **Where results go:** `score_and_record` appends to `outputs/captioning/runs.csv` and writes `outputs/captioning/scores/<run>/`. Pass `tracker=` to log the scores too.

### 5. Reference points (no model trained), and a warning about CUB captions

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

### 6. Rules we agreed on

- Choose everything on **validation**. Use **test** once per final model.
- **Never edit** these shared files:
  - `vocab.json`,
  - the features,
  - `splits.csv`.

  If you need a different vocabulary, build it with a new `min_freq` (`--force` in a smoke copy first). It gets a new fingerprint, so caches never mix. Record it in `DECISIONS.md`.
- **Every script takes `--smoke`** (128 images, CPU, about 1 minute).
