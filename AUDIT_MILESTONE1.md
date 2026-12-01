# Milestone 1 audit: From Pixels to Language (CUB-200-2011)

## Status update (2026-12-01): how each blocking issue was resolved

| # | Blocking issue (from section 2 below) | Status | Resolution |
|---|---|---|---|
| 1–2 | Scratch ResNet 22.6% vs 56.04%; stem-stride ambiguity | ✅ | Cause: a stem stride of 1 in the repo vs 2 in training. Fixed, with tests; 56.04% reproduced exactly (`docs/report/bug_postmortem.md`). |
| 3 | Transfer checkpoints absent | ✅ | All four recovered, verified against `history.csv`/metrics, and stored with Git LFS. |
| 4 | Two versions of the transfer results | ✅ | `evaluation_metrics.json` is authoritative; a re-evaluation reproduced it to within 1 image (`docs/report/transfer_results_verification.md`). |
| 5 | Tuning results only on Kaggle | 🟡 | The final 100-epoch retrains were recovered from the notebook log (`outputs/hyperparameter_tuning/`). The per-method search comparison was lost; re-running it takes about 2.5 GPU hours. |
| 6 | Basic CNN val == test == 10.01% | ✅ | Documented as a superseded experiment, with the reasons it failed. Both values are arithmetically possible (90/899, 580/5,794) and can't be re-checked. |
| 7 | Missing components | ✅ | Tracking (`src/tracking`), CLI with predict (`src/cli.py`), benchmark (`src/evaluation/benchmark.py`, `docs/report/benchmark.md`; CLIP ViT-B/16 on our split: 55.32% zero-shot, 80.32% linear probe), Grad-CAM for transfer models with written analysis (`outputs/gradcam/`), and report text (`docs/report/milestone1_report.md`). |

The audit below is kept unchanged as the record of the state on 2026-11-03.

---

Audited commit: `b930a68` (main, 2026-11-03). Working-tree change at audit time: `DLproj.ipynb` deleted locally, not committed.
Method: files, git history and notebook outputs were read directly. No code was run except `python -m src.cli` (empty module). PyTorch is not installed in the local `.venv`, so nothing that needs torch was executed; items needing that are marked UNVERIFIED.

Status key: ✅ DONE · 🟡 PARTIAL · ❌ MISSING · ⚠️ BROKEN / SUSPICIOUS

---

## 1. Summary table

### A. Task 1.1: Data understanding & EDA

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

### B. Task 1.2: Classification & encoder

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

### C. Hyperparameter tuning

| ID | Requirement | Status | Evidence | What's missing |
|---|---|---|---|---|
| C1 | Subset tuned; search space documented | ✅ | `configs/hyperparameter_tuning.yaml` (`max_lr` 1e-3–4e-3, `weight_decay` 0.01–0.1, log); `HYPERPARAMETER_TUNING.md` | — |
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

### D. Explainability (Grad-CAM)

| ID | Requirement | Status | Evidence | What's missing |
|---|---|---|---|---|
| D1 | Grad-CAM implemented | 🟡 | Own hook-based implementation: `src/training/visualize_scratch_resnet.py:gradcam` L140–155 (target `model.layers[-1]`) | Lives inside a script in `training/`, not a reusable module; hard-wired to the scratch model and `IMAGE_SIZE` |
| D2 | Scratch AND transfer | 🟡 | Scratch only | ❌ for ResNet-50 / EfficientNet-B3 |
| D3 | Correct and wrong examples | 🟡 | `save_gradcam_grid` L158–184: 8 incorrect + 8 correct, random with seed 42 → `outputs/scratch_resnet_visualizations/gradcam_examples.png` | Built on the broken run (D5) |
| D4 | Saved and analyzed (written observations) | ❌ | Figures saved; no written analysis anywhere | Observations |
| D5 | Same correct pipeline as reported accuracy | ⚠️ | Generated in the same run that measured 22.6% (`notebook40ff6ec293.ipynb` cell 10) | Must be regenerated after B9 is resolved |

### E. Experiment tracking

| ID | Requirement | Status | Evidence | What's missing |
|---|---|---|---|---|
| E1 | Tool used | ❌ | Searched `src/`, `tests/`, `configs/`, `requirements.txt`, all notebooks: no `mlflow`, `wandb` or `tensorboard` | Everything |
| E2 | Params / metrics / curves / checkpoint logged | ❌ | Only local CSV/JSON (`history.csv`, `config.json`, `evaluation_metrics.json`) | — |
| E3 | Run comparison + screenshots | ❌ | — | — |

### F. Benchmarking

| ID | Requirement | Status | Evidence | What's missing |
|---|---|---|---|---|
| F1 | Compare with published / open-source results | ❌ | Nothing found (only hit for "benchmark" is `cudnn.benchmark`, `train_scratch_resnet.py:60`) | Everything |
| F2 | Fair: same split + metrics | ❌ | — | Note: our train split is 5,092 images, not the official 5,994, because validation was carved from it; this must be stated |
| F3 | Differences explained | ❌ | — | — |

### G. Visualizations (Matplotlib; all use `matplotlib`)

| ID | Requirement | Status | Figures found |
|---|---|---|---|
| G1 | Data | 🟡 | `outputs/eda/`: `class_distribution.png`, `test_class_distribution.png`, `image_dimensions.png`, `image_quality.png`, `caption_statistics.png`, `augmentation_examples.png`, `perceptual_duplicate_review.png`, `perceptual_duplicate_review_final.png`. **Missing:** `sample_images.png` (gitignored), word-frequency plot, aspect-ratio plot |
| G2 | Training curves | ✅ | `outputs/baseline/{loss_curves,accuracy_curves,training_curves}.png`; `outputs/transfer_learning/{resnet50,efficientnet_b3}/{feature_extraction,fine_tuning}/training_curves.png`; `outputs/scratch_resnet_visualizations/training_curves.png` |
| G3 | Model comparison / architecture / tuning / final | 🟡 | `outputs/scratch_resnet_visualizations/model_comparison.png` only. **Missing in repo:** tuning plots (`best_score_comparison.png`, `search_space_coverage.png`, `final_validation_curves.png`; Kaggle only), any basic-CNN vs ResNet architecture plot |
| G4 | Grad-CAM | ⚠️ | `outputs/scratch_resnet_visualizations/gradcam_examples.png`, `prediction_examples.png`, `confidence_distribution.png`, `lowest_class_accuracy.png`, `confusion_matrix_top_errors.png` (all from the 22.6% run) |

### H. Engineering

| ID | Requirement | Status | Evidence | What's missing |
|---|---|---|---|---|
| H1 | Python + PyTorch only | ✅ | All imports: torch, torchvision, sklearn (metrics only), datasets, optuna, pandas, matplotlib; no TF/Keras | — |
| H2 | Modular; encoder swappable; no duplication | 🟡 | `src/data`, `src/models`, `src/training` exist. `src/evaluation/` and `src/visualization/` are **empty** (and untracked, since git ignores empty dirs) | Duplication: **3 training loops** (`train_scratch_resnet.train` L332–396, `tune_scratch_resnet.run_trial` L144–165 is a copy of it, `transfer_learning._train_epoch` L63); **3 evaluate/predict functions** (`train_scratch_resnet.evaluate` L225, `transfer_learning._evaluate_epoch` L84, `visualize_scratch_resnet.predict` L102); **2 identical checkpoint loaders** (`load_checkpoint` L404 vs `restore_model` L89); **3 transform definitions** (`transforms.py`, `make_transforms`, `transfer_dataset.py`). The scratch model can't be dropped into the transfer loop or vice versa. Mixed import styles (`from models.…` via `sys.path` hack vs `from src.…`) |
| H3 | SOLID / patterns | 🟡 | One factory: `create_transfer_model` (if/elif, `transfer_learning.py:20`); transfer + tuning are config-driven | No registry, no common Trainer/Task abstraction, no model factory covering the scratch model |
| H4 | Hyperparameters in configs | 🟡 | `configs/eda.yaml`, `transfer_learning.yaml`, `hyperparameter_tuning.yaml` | **No config for the scratch model**: `IMAGE_SIZE=128`, `CACHE_SIZE=144`, mean/std (duplicated from `eda.yaml`), augmentation params, dataset IDs (L158, L190), `num_workers=0` all hard-coded in `train_scratch_resnet.py`; hyperparameters only as argparse defaults |
| H5 | CLI with train + predict | ❌ | `src/cli.py` is **0 bytes**. `python -m src.cli --help` and `python -m src.cli train --task classification` print nothing, exit 0 | Entire CLI; no predict/inference path exists anywhere |
| H6 | Notebooks for experiments only | 🟡 | Final code is `.py` | The tuning and final results exist **only** as notebook output; `visualize_scratch_resnet.py` was authored via `%%writefile` in a notebook. Three notebooks sit at the repo root (`DLproj.ipynb`, `notebook0ce43d1600.ipynb`, `notebook40ff6ec293.ipynb`) |
| H7 | README setup + exact train/inference commands | 🟡 | `README.md` L9–27: setup + EDA commands only; `TRANSFER_LEARNING.md` has transfer train/eval; `HYPERPARAMETER_TUNING.md` has tuning | No scratch-training command in any README (only the script docstring); **no inference command anywhere**; `outputs/baseline/README.md` L71 points to a deleted script |
| H8 | requirements complete + pinned | 🟡 | `requirements.txt` (12 entries) | **`tqdm` imported but not listed**; **nothing pinned** (no versions); torch/torchvision unpinned (Kaggle run used torch 2.11.0+cu128) |
| H9 | No large files in outputs; .gitignore OK | ⚠️ | `.gitignore` covers transfer `.pth`, big EDA CSVs, `.venv` | **`outputs/baseline/best.pth` (45 MB) committed**; `notebook40ff6ec293.ipynb` 3.4 MB of outputs; untracked `outputs/transfer_learning/DLproj.ipynb` duplicate |
| H10 | Tests exist | 🟡 | 16 tests: `test_clean_phase2.py` (1), `test_hyperparameter_tuning.py` (10), `test_transfer_learning.py` (2), `test_transforms.py` (3) | No tests for scratch train/eval, metrics, eval consistency, Grad-CAM, CLI. **UNVERIFIED** whether they pass (torch not installed locally; run `python -m unittest discover -s tests -v`) |

### I. Team / GitHub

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

### J. Report readiness

| Report section | Material in repo? | Where / gap |
|---|---|---|
| Introduction | ❌ | Nothing |
| Data | ✅ mostly | `README.md` findings table + `outputs/eda/*`; missing sample-images figure (gitignored), word-frequency plot |
| Models | 🟡 | `outputs/baseline/README.md` (scratch), `README_basic_cnn.md`, `TRANSFER_LEARNING.md`; the scratch architecture description doesn't mention the stem stride (relevant to B9) |
| Experiments | 🟡 | Basic CNN, Exp 9, transfer FE/FT (`comparison_all_experiments.csv`); Exps 2–8 absent |
| Hyperparameter tuning | 🟡 | Method: `HYPERPARAMETER_TUNING.md`; results: only in `notebook0ce43d1600.ipynb` |
| Experiment tracking | ❌ | Nothing |
| Evaluation | 🟡 | Transfer: full metrics. Scratch: accuracy only, unverified |
| Explainability | ⚠️ | Figures from the broken run; no text |
| Benchmarking | ❌ | Nothing |
| Final selection | ❌ | Nothing |
| Failures & limitations | 🟡 | README checklist lists EDA gaps; basic CNN "interpretation" paragraph; nothing on modeling failures |
| Team contributions | 🟡 | Derivable from git (table above); no written section |
| References | ❌ | No citations anywhere |

---

## B9 detail: likely causes of 22.6% vs 56.04% (code reading only)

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

## 2. Blocking issues (ranked)

1. **Scratch ResNet results are unreproduced and contradicted (B9).** 56.04% has no reproducing code or output; the only repo evaluation of the same checkpoint gives 22.63%. Everything built on it (scratch per-class results, confusion matrix, Grad-CAM, the scratch row of the comparison) is untrustworthy.
2. **Architecture ambiguity of `ScratchResNet` (B9/C6).** The repo model file (stem stride 1) probably differs from the model that trained `best.pth` (stride 2 in the original notebook). Until resolved, the "Experiment 9" architecture description, tuning results and final retrain describe a possibly different network than the reported baseline.
3. **Transfer checkpoints absent (B8).** ResNet-50 / EfficientNet-B3 metrics can't be re-evaluated, and Grad-CAM for transfer models can't be produced without the `.pth` files (or a retrain).
4. **Two versions of the transfer results (B12).** `comparison_all_experiments.csv` (70.37 / 66.33) and `evaluation_metrics.json` (70.31 / 66.29) disagree; which run is authoritative isn't stated.
5. **Tuning results live only on Kaggle (C2–C7).** The required method comparison (score, trials, time) isn't in the repo.
6. **Basic CNN val == test == 10.01% (B10).** Possibly a copy error; its code is deleted and its curves were reconstructed by hand.
7. **Missing required components:** experiment tracking (E), CLI with predict (H5), benchmarking (F), Grad-CAM for transfer + written analysis (D2/D4), metric explanations (B5), final model selection (B11).

---

## 3. To do to finish Milestone 1 (prioritized)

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

## 4. Questions for the team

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
