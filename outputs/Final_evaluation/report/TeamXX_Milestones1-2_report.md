# TeamXX: From Pixels to Language, Milestones 1 and 2 report

CSE 485/488 Deep Learning · commit `9144cae` · built 2026-12-16

## 1. Introduction

This report covers both milestones of *From Pixels to Language* (CSE 485/488) on the CUB-200-2011 bird photos.
**Milestone 1, Task 1: classification** (name the species of a bird photo, 200 classes; section 2). **Milestone 2** builds two tasks
on top of it: **Task 2.1, colorization** (predict the colors of a photo from its lightness; sections 3-4) and **Task 2.2, captioning**
(describe a bird photo in one sentence; sections 5-6). Both Milestone 2 tasks reuse the scratch ResNet trained in Milestone 1
(56.04% test accuracy) as their encoder. Every task uses the same frozen train / validation / test split
(`outputs/eda/splits.csv`: 5,092 / 899 / 5,794 images). Every model was chosen on the validation split; the test split was used for
the final models only.

| Task | Final model | Test results | For comparison (test) |
|---|---|---|---|
| 1 Classification | EfficientNet-B3, ImageNet weights, frozen backbone + linear head | accuracy 70.31% | scratch ResNet (our encoder): 56.04% |
| 2.1 Colorization | U-Net on the scratch ResNet, fine-tuned, L1 loss | PSNR 23.92 dB, SSIM 0.9236, colorfulness 19.3 (real photos 37.9) | gray image: 22.68 dB, 0.9238; Zhang SIGGRAPH17: 23.73 dB, 0.9248 |
| 2.2 Captioning | LSTM decoder, beam search (k = 3) | BLEU-4 0.669, CIDEr 0.775, 1.9% distinct captions | one constant caption: 0.576, 0.405; BLIP zero-shot: 0.075, 0.034 |

Every number in this table was checked against its committed result file (section 8.4). Code: <https://github.com/TokaElsaayed/Deep-project> at commit `9144cae`.

![Demo: one validation photo through the three final models](figures/demo_grid.png)


## 2. Milestone 1: bird species classification on CUB-200-2011

*The Milestone 1 report, unchanged. Source: `docs/report/milestone1_report.md`.*

### 1. Setup

- **Data.** CUB-200-2011 from the Hugging Face Hub (`Multimodal-Fatima/CUB_train`, `CUB_test`): 200 species, 11,788 images.
- **Split.** `outputs/eda/splits.csv` is fixed once and used by every model:
  - **5,092 train** and **899 validation** images: a stratified 15% of the official training set.
  - **5,794 test** images: the official test set.
- **How the split is used.** The validation set chooses checkpoints, hyperparameters and stages. The test set is evaluated once per final model and is never used for a decision.

### 2. Results

| Model | Training | Input | Best val acc | Test acc | Test macro F1 | Notes |
|---|---|---|---:|---:|---:|---|
| Basic CNN | from scratch | 224 | 10.01% | 10.01% | – | superseded first attempt; `outputs/baseline/README_basic_cnn.md` |
| Scratch ResNet (Experiment 9) | from scratch, 100 epochs | 128 | 53.39% | 56.04% | 55.80% | 56.56% with flip TTA |
| Scratch ResNet, Optuna setting | from scratch, 100 epochs, stem stride 1 | 128 | 53.95% | 57.70% | – | tuning retrain; checkpoint not kept |
| ResNet-50 | ImageNet, `layer4` fine-tuned | 224 | 64.29% | 66.29% | 66.23% | fine-tuning stage selected (FE: 60.85% val) |
| **EfficientNet-B3** | ImageNet, frozen backbone + linear head | 300 | **69.30%** | **70.31%** | **70.33%** | feature-extraction stage selected (FT: 68.85% val) |

**Sources:**
- `outputs/baseline/README.md`
- `outputs/transfer_learning/<model>/evaluation_metrics.json`
- `outputs/hyperparameter_tuning/README.md`

All of them are also in the MLflow experiment `cub200-classification` (see section 8).

**Verification:**
- The scratch result was reproduced exactly: 3,247 of 5,794 images correct (`docs/report/bug_postmortem.md`). It was reproduced again through the new CLI on Colab (`python -m src.cli evaluate --config configs/cls_scratch_resnet.yaml`, 2026-12-01): 56.04% standard, 56.54% with flip TTA. The reported TTA value is 56.56%, so that is 1 image apart, from mixed-precision rounding.
- The EfficientNet-B3 result was reproduced to within 1 image (`docs/report/transfer_results_verification.md`).

### 3. Metrics

- **Accuracy (top-1).** The share of test images whose highest-scoring class is the true species. It is our main metric because the test set is close to balanced (about 29 images per class), so accuracy is not dominated by a few large classes.
- **Cross-entropy loss.** The average of −log(probability given to the true class). Unlike accuracy, it also rewards *confidence* in the correct class. Two models with the same accuracy can differ in loss: our EfficientNet-B3 has higher accuracy than ResNet-50 but also higher test loss (1.62 vs 1.25), meaning its wrong answers are more confident.
- **Precision, recall and F1 per class.** For one species:
  - Precision is the share of images *predicted* as that species that really are that species.
  - Recall is the share of images *of* that species that the model found.
  - F1 is their harmonic mean, which is high only if both are high.
- **Macro vs weighted averages.**
  - *Macro* averages the 200 per-class scores equally, so a rare or hard species counts as much as an easy one.
  - *Weighted* averages them by class size.

  We report macro F1 because every species matters equally in this task. Here macro F1 ≈ accuracy (70.33% vs 70.31%), which shows that no small group of classes drives the result.
- **Test-time augmentation (TTA).** Averages the prediction on the image and on its mirror image (scratch model only). It is reported separately, never in place of standard accuracy.

### 4. Final model: EfficientNet-B3 (frozen backbone)

- **Selection rule.** The model with the highest **validation** accuracy is selected. EfficientNet-B3 feature extraction has the highest validation accuracy of all models: 69.30%, compared with 68.85% for its own fine-tuning stage, 64.29% for ResNet-50, and 53.95% for the best scratch model.
- **Test result.** Its test accuracy of 70.31% was looked at only after the choice was made.
- **Cost.** It is also the cheapest to train: only the 200-class linear head learns (about 0.3 M parameters on top of 1,536 frozen features). The whole run took 35 minutes on a T4.
- **Not compared against.** The CLIP linear probe from the benchmark (80.32% test) is higher. It is an external pretrained model evaluated with our protocol, used as a reference rather than as a candidate. It shows the clearest way to improve: better frozen features (section 7).

### 5. Why the frozen EfficientNet-B3 beats the fine-tuned ResNet-50

Fine-tuning *should* help, and it does help ResNet-50 (feature extraction 60.85% → fine-tuning 64.29% validation). Even so, a frozen EfficientNet-B3 ends 4 points higher. Four reasons, in order of how much evidence we have:

1. **A better starting point.** In torchvision's weight table, the EfficientNet-B3 weights reach 82.0% ImageNet top-1, against 80.9% for the ResNet-50 weights we used. Its frozen features are already more discriminative, and with frozen features the final accuracy is bounded by feature quality.
2. **Higher input resolution: 300 px vs 224 px.** Bird species differ in small details: bill shape, eye ring, wing bars. At 300 px each detail covers about 1.8 times as many pixels.
3. **Fine-tuning on 5,092 images saturates fast.** ResNet-50's best fine-tuning epoch was **2** (of 9, stopped early), and EfficientNet-B3's was **1**. After that, validation accuracy stayed flat or slightly lower, within about 1 point of the best, while training accuracy kept creeping up (to 87% and 92%). With about 25 images per class, updating millions of backbone weights mainly fits the training set. Freezing the backbone acts as strong regularization.
4. **Context helps on CUB.** In the Grad-CAM figures, the frozen EfficientNet-B3 often draws evidence from the background (bark, beach, water), while the fine-tuned ResNet-50 focuses on bird parts (`outputs/gradcam/observations.md`, finding 2). Habitat correlates with species in CUB, so this context is a real signal. It is, however, a shortcut that could fail on unusual photos.

A cleaner test would fine-tune both models at the same resolution and with a longer warm-up. That was not done for this milestone.

### 6. Scratch vs transfer (56% vs 66–70%)

The scratch ResNet learns everything from 5,092 images at 128 px. The transfer models start from features learned on 1.28 M ImageNet images. Regularization (CutMix, label smoothing, weight decay, dropout) and 100 epochs took the scratch model from 10% (basic CNN) to 56%, but it cannot make up for the missing pretraining.

Hyperparameter tuning helped a little. The Optuna setting reached 57.70% test, against 56.96% for the Experiment 9 settings retrained under identical conditions (+0.74 points). Both runs used a stem-stride-1 variant of the network. See `outputs/hyperparameter_tuning/README.md`.

### 7. Explainability and benchmark

- **Grad-CAM** (`outputs/gradcam/`, `src/visualization/gradcam.py`): the module is our own hook-based implementation, tested against a direct autograd computation. Findings: each model has a typical map style; the best model uses context the most; errors are either (a) right region but look-alike species, or (b) wrong-class evidence taken from the background.
- **Benchmark** (`docs/report/benchmark.md`): published methods reach 84–92% on the same test images. The main reasons for our gap are 448 px inputs, full fine-tuning, 15% more training data and part-based architectures.

  On **our** split, CLIP ViT-B/16 reaches **55.32% zero-shot**, with no CUB training: that is level with our scratch ResNet. A **linear probe** on its frozen features reaches **80.32%**, 10 points above our best model with the same frozen-backbone-plus-linear-head recipe. The difference is the pretraining data: web image-text pairs vs ImageNet-1k. This is the strongest evidence that, for 5,092 images, feature quality matters more than anything we tuned. It also makes CLIP the natural backbone for the captioning milestone.

### 8. Reproducibility

- **CLI:**
  ```bash
  python -m src.cli {train|evaluate|predict} --config configs/cls_<model>.yaml [--smoke] [--tracker mlflow]
  ```
- **Configs:** `configs/cls_scratch_resnet.yaml`, `cls_efficientnet_b3.yaml`, `cls_resnet50.yaml`. Re-runs write to `outputs/cli_runs/` and never overwrite reported results.
- **Colab:** `notebooks/colab_launcher.ipynb` only calls these commands. It also checks that the Git LFS checkpoints were really downloaded.
- **Tracking:** `src/tracking/` exposes a `Tracker` interface with MLflow, W&B and no-op backends.
  - The finished experiments were backfilled from the committed result files with `python -m src.tracking.backfill`, and every one is tagged `origin=backfilled`.
  - New CLI runs log per-epoch metrics live.
  - To view them, run `mlflow ui --backend-store-uri sqlite:///mlflow.db` from the repository root.
- **Tests:** `python -m unittest discover -s tests`. Set `RUN_SLOW=1` to also reproduce the 56.04% test accuracy.

### 9. Limitations and what was not done

- **One seed per model.** Differences under about 1 point (for example the tuning candidates) are within run-to-run noise.
- **Missing tuning comparison.** The per-method comparison (trials, time, pruning for grid / random / Optuna) was lost with the Kaggle output. Only the final 100-epoch retrains were recovered. It can be regenerated with `python src/training/tune_scratch_resnet.py --method all` (about 2.5 GPU hours).
- **No resume support.** The training scripts don't save per-epoch resume checkpoints (`--resume`). All reported runs completed, so none needed resuming, and changing the original training loops after the fact would have risked their reproducibility.
- **Input sizes differ from the EDA.** The models use 128 / 224 / 300 px instead of the 224 px suggested in the EDA. The scratch model uses 128 px to fit 100 epochs in the GPU budget; the transfer models use the resolution their pretrained weights expect.
- **Grad-CAM is qualitative.** It covers 38 images; no bounding-box overlap was measured.

## 3. Task 2.1 colorization: data and evaluation

*Member 1, colorization data and evaluation. Source: `docs/report/colorization_data_evaluation.md`.*

The reason behind each choice is in `docs/report/colorization_decisions.md` (entry numbers in brackets). The models and
results are in `docs/report/colorization_models_experiments.md`.

### 1. Data

- **Task:** predict the colors of a photo (ab) from its brightness (L), in Lab space. L is given, so the model never has
  to reproduce it [D2.1]. L is scaled to [−1, 1] by L/50 − 1, and ab by ab/110 [D2.2].
- **Split:** `outputs/eda/splits.csv`, the same as in Milestone 1 [D3.1].

| Split | In `splits.csv` | Grayscale photos excluded | Used |
|---|---:|---:|---:|
| train | 5,092 | 4 | 5,088 |
| validation | 899 | 0 | 899 |
| test | 5,794 | 4 | 5,790 |

- **Excluded images:** 8 photos have no color, so they have no ground truth. The filter was fixed before any result
  [D3.3]; the list is `outputs/colorization/excluded_grayscale.csv`.
- **Size:** short side resized to 144, then a 128 × 128 crop, as the encoder was trained [D3.4].
- **Augmentation:** random crop and horizontal flip, on train only. No color augmentation, because the colors are the
  label [D3.5].

![Figure 1.1: eight train photos, each split into L (the model input) and a, b (the color target).](figures/outputs__colorization__eda__lab_examples.png)

*Figure 1.1: eight train photos, each split into L (the model input) and a, b (the color target).*

![Figure 1.2: training augmentation, random crop and horizontal flip only; the colors are never changed.](figures/outputs__colorization__eda__augmentation_examples.png)

*Figure 1.2: training augmentation, random crop and horizontal flip only; the colors are never changed.*

### 2. What the training colors look like

Train split only, 5,088 images (`outputs/colorization/eda/`).

- **Most pixels are close to gray:** 41% have a chroma below 10, and 66% below 20.
- **Colors lean warm:** b has mean +9.1, and a has mean −2.6. The safe guess for a model is a brownish color, not gray.
- **Strong bird colors are small, rare patches.** A loss averaged over pixels gives them little weight, so dull
  predictions are the expected failure.

![Figure 2.1: the a and b values of all train pixels (log scale), jointly and one channel at a time; most pixels are close to gray.](figures/outputs__colorization__eda__ab_histogram.png)

*Figure 2.1: the a and b values of all train pixels (log scale), jointly and one channel at a time; most pixels are close to gray.*

![Figure 2.2: colorfulness (Hasler and Süsstrunk) and mean color strength (chroma) per train photo.](figures/outputs__colorization__eda__colorfulness.png)

*Figure 2.2: colorfulness (Hasler and Süsstrunk) and mean color strength (chroma) per train photo.*

### 3. Metrics and the lower bound

PSNR, SSIM and MAE are computed on RGB in [0, 1], per image, then averaged [D5.1, D5.2]. Colorfulness (Hasler and
Süsstrunk) is reported next to them, because the other three reward dull colors.

The lower bound is the gray input scored as if it were a prediction [D5.5]:

| Split | Images | PSNR ↑ | SSIM ↑ | MAE ↓ (×255) | Colorfulness (real photos) |
|---|---:|---:|---:|---:|---:|
| validation | 899 | 22.67 dB | 0.9255 | 14.9 | 0.0 (38.0) |
| test | 5,790 | 22.68 dB | 0.9238 | 14.8 | 0.0 (37.9) |

- **Doing nothing already scores 22.7 dB**, so a gain of 1 to 2 dB is meaningful.
- **PSNR mostly measures the photo:** per image, the gray baseline's PSNR has a Spearman correlation of −0.94 with how
  colorful the real photo is.

### 6. References

- D. Hasler, S. Süsstrunk. "Measuring Colorfulness in Natural Images." SPIE Human Vision and Electronic Imaging, 2003.
- Z. Wang, A. Bovik, H. Sheikh, E. Simoncelli. "Image Quality Assessment: From Error Visibility to Structural
  Similarity." IEEE Transactions on Image Processing, 2004.
- R. Zhang, P. Isola, A. A. Efros. "Colorful Image Colorization." ECCV 2016.

## 4. Task 2.1 colorization: models, experiments, benchmark, final selection

*Member 2, colorization model. Source: `docs/report/colorization_models_experiments.md`.*

Member 2's report sections (team plan, section 1), for Member 5 to combine into the report. Every number comes
from the MLflow run named next to its table (team plan, section 6) and from the files named next to it
(`outputs/colorization/figures/`, `outputs/colorization/benchmark/`). Data, metrics and their explanations are Member 1's sections
(`docs/report/colorization_HANDOFF.md`, `colorization_decisions.md`).

### 1. Models

#### 1.1 Main model: U-Net on our scratch ResNet (Task 1 encoder)

Input: the L (lightness) channel, `[1, 128, 128]` scaled to [-1, 1]. Output: the two color channels a, b,
`[2, 128, 128]` in [-1, 1]. RGB is only rebuilt afterwards with `lab_to_rgb(L, ab)`, using the input's own L,
so the model can never change the image's brightness or edges, only its colors.

```
L 1x128x128 -> gray RGB (L copied to 3 channels) -> Task 1 normalization (train mean/std)
  ENCODER: scratch ResNet from Task 1 (epoch 91 checkpoint, 56.04% test accuracy), head removed
    stem (conv, stride 2) -> 64 x 64x64
    stage 1 -> 64  x 64x64   (skip s1)
    stage 2 -> 128 x 32x32   (skip s2)
    stage 3 -> 256 x 16x16   (skip s3)
    stage 4 -> 512 x 8x8     (bottleneck)
  DECODER: 4 up blocks; each = 2x2 transposed conv (doubles the size) + concatenate the skip
           + 2 x (3x3 conv, BatchNorm, ReLU)
    up1: 512 x 8x8   + s3 -> 256 x 16x16
    up2: 256 x 16x16 + s2 -> 128 x 32x32
    up3: 128 x 32x32 + s1 -> 64  x 64x64
    up4: 64  x 64x64 + L  -> 32  x 128x128   (L itself is the full-resolution skip)
    head: 1x1 conv -> 2 channels, tanh -> ab in [-1, 1]
```

- **Why a U-Net:** colorization needs the global context (what the object is) from the deep layers and the exact
  position of edges from the early layers; the skip connections carry the early layers' detail to the decoder.
- **Why L as the last skip:** the stem already halves the size, so no encoder map exists at 128x128.
- **Why tanh:** it bounds the output to exactly the [-1, 1] range of the scaled ab target.
- **Classification head dropped:** pooling, dropout and the 200-class layer are removed; colorization needs
  spatial feature maps, not a class score (requirements, section 1).
- **Safety check:** the encoder refuses a stem with stride 1. This was the Milestone 1 bug: a stride has no
  weights, so the wrong model loads without an error (22.6% instead of 56.04%).
- **Sizes:** 14,208,770 parameters; 3,039,938 trainable when the encoder is frozen.
- **Code:** `src/models/colorization_unet.py`. Encoder, decoder and loss are separate, swappable classes;
  the training loop never changes when one of them does (Spec 5.2).

#### 1.2 Pretrained comparison: the same U-Net on an ImageNet ResNet-50

Only the encoder changes: torchvision's ResNet-50 with `ResNet50_Weights.DEFAULT` (the weights Task 1's transfer
learning used), normalized with ImageNet's mean/std. Its maps are 64 x 64x64, 256 x 32x32, 512 x 16x16 and
1024 x 8x8. `layer4` is dropped so the bottleneck is 8x8 like ours. The decoder's widths are fixed
(256, 128, 64, 32), so the decoder stays about the same size: 4,301,506 trainable parameters vs 3,039,938.
The difference comes only from the wider skip inputs. **This run is the pretrained comparison, not a main
result** (team plan, section 7).

#### 1.3 Losses

- **L1 (baseline):** the mean absolute difference between predicted and true ab. When a pixel could be several
  colors, L1 is minimized by the median, which is less washed out than L2's average. It still drifts to
  "safe", dull colors.
- **L1 + perceptual (experiment 3):** L1 + 0.3 x the mean L1 distance between frozen VGG-16 features
  (relu1_2, relu2_2, relu3_3) of the predicted and true RGB images. Both images are rebuilt with
  `lab_to_rgb` (kornia, differentiable). The weight 0.3 makes both terms about equally strong: measured on 32
  validation images, the VGG term was ~3.4x the L1 term. VGG is part of the loss only: it is never trained,
  never saved and not used at prediction time.

### 2. Training setup (identical for every run unless stated)

| Setting | Value | Why |
|---|---|---|
| Data | Member 1's dataset: train 5,088 / validation 899 images (grayscale ones excluded), 128x128 | same split as Task 1 |
| Augmentation | horizontal flip (p 0.5) + random resized crop (scale 0.6–1.0), train only; no color jitter | color jitter would change the target |
| Optimizer | Adam, lr 3e-4 (decoder), 3e-5 (encoder, only when fine-tuned), no weight decay | 10x smaller encoder lr keeps the Task 1 features |
| Schedule | cosine from lr to 0 over the epochs | large steps first, fine steps at the end |
| Epochs, batch | 30, 64 | the baseline's validation loss flattens after ~22 epochs |
| Precision | mixed (float16) on the GPU; Lab conversion always float32 | ~2x faster on a T4 |
| Checkpoints | `last.pt` every epoch (for `--resume`), `best.pt` = lowest validation loss | Colab can disconnect |
| Seed | 42 (`seed_everything`) | reproducible; smoke numbers identical on CPU and GPU |
| Hardware | free Colab T4; ~20 s/epoch for the baseline | Spec 3.2 compute constraint |
| Test split | never loaded during training (the code refuses it) | team plan, section 7 |

### 3. Experiment tracking

All runs are logged with MLflow (experiment `cub200-colorization`, see `DECISIONS.md`) through the project's
tracker (`src/tracking`). Run names follow `colorization/m2/<description>`. Every run logs:
- the full config, git commit, encoder checkpoint SHA-256 (`c9f97ff0...` for the scratch ResNet) and `splits.csv` SHA-256
- input size, seed, batch size, parameter counts and the run folder on Drive
- per-epoch train loss, validation loss, PSNR, SSIM, MAE and colorfulness
- the best epoch's metrics, plus `config.yaml`, `history.csv`, `curves.png` and the validation figures
Tags: `baseline`, `experiment`, `final`, `smoke-test`, plus `benchmark=zhang`.

**Screenshots** (`docs/report/figures/colorization_m2/`, taken on 2026-12-08 with `mlflow ui` from the MLflow logs
saved on Drive and on Kaggle):

| File | Shows |
|---|---|
| `mlflow_runs.png` | every training run with its `type` tag, best validation PSNR and colorfulness |
| `mlflow_params_diff_1.png`, `_2.png` | MLflow's "show diff only" comparison of the 4 runs: exactly one setting differs from the baseline in each experiment, the encoder fingerprint (`c9f97ff0...` vs torchvision ResNet-50) and the code version (`f2e4115` for the baseline, `822ab0a` for the experiments) |
| `mlflow_metrics.png` | best epoch and best validation metrics of the 4 runs |
| `mlflow_val_psnr_curves.png` | validation PSNR per epoch of the 4 runs on one chart |
| `mlflow_test_runs.png` | the 3 test runs: ours (`type=final`) and Zhang's two (`benchmark=zhang`) |

Each run selects its best epoch by validation **loss** (`select_by: val_loss`), not by PSNR, so the best epoch is
not always the epoch with the highest PSNR. Example: the perceptual run has its best loss at epoch 28 (24.12 dB),
but its highest PSNR is at epoch 27 (24.14 dB). Training time per epoch on a T4: ~20 s for the frozen runs,
~24 s fine-tuned, ~37 s with the perceptual loss (VGG runs in float32).

### 4. Experiments (validation, best epoch of each run)

Source: `outputs/colorization/figures/m2_comparison/comparison_validation.md` (notebook section 9).
Each experiment changes ONE setting compared with the baseline.

| Run (MLflow name) | Change vs baseline | PSNR ↑ | SSIM ↑ | MAE ↓ (x255) | Colorfulness (real 38.0) | Best epoch |
|---|---|---:|---:|---:|---:|---:|
| grayscale lower bound (Member 1) | ab = 0 | 22.67 | 0.926 | 14.9 | 0.0 | - |
| `colorization/m2/unet-l1-frozen` (baseline) | - | 23.93 | 0.924 | 12.3 | 19.5 | 28 / 30 |
| `colorization/m2/unet-l1-finetuned` (**final**) | encoder fine-tuned | 24.06 | 0.926 | 12.2 | 18.8 | 25 / 30 |
| `colorization/m2/unet-l1-perceptual-frozen` | L1 + perceptual | 24.12 | 0.930 | 12.2 | 16.9 | 28 / 30 |
| `colorization/m2/unet-l1-resnet50-frozen` (pretrained comparison) | ImageNet ResNet-50 | 24.47 | 0.927 | 11.4 | 21.3 | 19 / 30 |

Figures: `comparison_validation.png` (bars), `comparison_curves_validation.png` (all runs per epoch),
`curves_<run>.png` (train vs validation curves per run), `figures/<run>/triplets_validation.png`.

![Figure 4.1: the four runs and the grayscale lower bound on validation (best epoch of each run).](figures/outputs__colorization__figures__m2_comparison__comparison_validation.png)

*Figure 4.1: the four runs and the grayscale lower bound on validation (best epoch of each run).*

![Figure 4.2: validation metrics per epoch, all runs on one chart.](figures/outputs__colorization__figures__m2_comparison__comparison_curves_validation.png)

*Figure 4.2: validation metrics per epoch, all runs on one chart.*

![Figure 4.3: training vs validation curves of the final model, unet-l1-finetuned.](figures/outputs__colorization__figures__m2_comparison__curves_unet-l1-finetuned.png)

*Figure 4.3: training vs validation curves of the final model, unet-l1-finetuned.*

![Figure 4.4: final model on validation photos: grayscale input, our colorization, ground truth.](figures/outputs__colorization__figures__colorization__m2__unet-l1-finetuned__triplets_va)

*Figure 4.4: final model on validation photos: grayscale input, our colorization, ground truth.*

![Figure 4.5: final model, best and worst validation photos by PSNR.](figures/outputs__colorization__figures__colorization__m2__unet-l1-finetuned__best_worst_)

*Figure 4.5: final model, best and worst validation photos by PSNR.*

**Baseline findings (6 Dec):**
- **Fidelity:** it beats the grayscale bound on PSNR (+1.26 dB) and MAE (12.3 vs 14.9 on 0–255). SSIM is
  about equal, because SSIM mostly measures structure, which the gray image already has.
- **Dull colors:** colorfulness is about half of the real photos' (19.5 vs 38.0). Backgrounds get plausible
  colors (green leaves, blue sky, brown wood); bright bird colors are lost (yellow warblers, the orange Hooded
  Oriole, the Cliff Swallow's orange throat).
- **Why:** this is the expected L1 behavior. Several colors are possible for one gray value, and the safest
  prediction is a brownish average (handoff, section 6: the average color of the data is brownish).
- **Healthy training:** validation loss flattens after ~22 epochs, and the train/validation gap is small
  (0.077 vs 0.081), so there is no overfitting.

**Experiment findings (8 Dec; validation, best epoch of each run, one seed each):**
- **Exp. 1, fine-tuning the encoder: a small gain.**
  - **Question:** does adapting the Task 1 encoder (trained to tell species apart) to colorization help?
  - **Result:** +0.13 dB PSNR and slightly lower MAE (12.2 vs 12.3), with slightly lower colorfulness
    (18.8 vs 19.5). Its validation curve is noisier in the first epochs, because the encoder's features change too.
  - **Why:** the features were learned for classification. Letting them adapt helps a little, but 5,088
    training images limit how much they can learn about color.
- **Exp. 2, ImageNet ResNet-50 (pretrained comparison): the best PSNR, MAE and colorfulness.**
  - **Result:** 24.47 dB, MAE 11.4, and the most colorful (21.3). Its SSIM (0.927) is second to the perceptual
    run's (0.930). It reaches 23.9 dB after 2 epochs, a level our encoder needs ~15 epochs for.
  - **Why:** features learned from 1.3M varied photos carry more knowledge of what color objects usually are.
    This shows our scratch encoder, trained on 5,088 bird images, is the main bottleneck.
  - **Not eligible as the final model:** it is the pretrained comparison (team plan, section 7).
- **Exp. 3, L1 + perceptual loss: better fidelity, but duller colors. What didn't work.**
  - **Question:** does a loss that compares what a network "sees" give more vivid colors?
  - **Result:** the best PSNR (24.12) and SSIM (0.930) of our encoder's runs. Its SSIM is the only one of
    our encoder's runs clearly above the gray image's (0.9255): the fine-tuned run (0.9257) is level with it and the
    frozen baseline (0.9241) is below. But colorfulness went **down** from 19.5 to 16.9: the opposite of the hope.
  - **Why (our reading):** early VGG layers mostly respond to edges and textures. The prediction already gets
    those right, because L is given. The extra term therefore rewards matching structure, which SSIM measures,
    not vivid colors.
  - **What to try next:** a loss aimed at rare colors, i.e. class rebalancing over color bins (Zhang et al.) or
    an adversarial (PatchGAN) term.
- **Noise:** the runs on our encoder differ by 0.06–0.19 dB. A single run's validation PSNR moves by about
  ±0.1 dB from epoch to epoch, so these differences are close to noise. Repeat runs with other seeds would be
  needed to call them significant.

### 5. Benchmark: Zhang et al. (test split)

Source: `outputs/colorization/benchmark/benchmark_test.md` (notebook section 10).

**Method:**
- **Models:** Zhang et al.'s pretrained ECCV16 and SIGGRAPH17 colorizers, from their repository at commit
  `4f6009ed` (BSD-2 license), run by us on **our** 5,790 test images.
- **Same split, same metrics:** every model gets the same L channel, its ab is combined with that same L, and it
  is scored with the same metrics (RGB in [0,1] after `lab_to_rgb`, mean per image).
- **One difference:** their networks expect 256x256, so L is upsampled 128 → 256 (bicubic) for them and their ab
  is resized back to 128 (bilinear). This is stated next to their scores.
- **SIGGRAPH17:** used without user hints, i.e. fully automatic.

Test split, 5,790 images, 2026-12-08 (MLflow runs `colorization/m2/unet-l1-finetuned-test`,
`colorization/m2/zhang-eccv16-test`, `colorization/m2/zhang-siggraph17-test`):

| Model | Trained on | Parameters | Input | PSNR ↑ | SSIM ↑ | MAE ↓ (x255) | Colorfulness (real 37.9) |
|---|---|---:|---|---:|---:|---:|---:|
| grayscale lower bound | - | 0 | 128 | 22.68 | 0.9238 | 14.8 | 0.0 |
| **ours: `unet-l1-finetuned`** | CUB train (5,088 images) | 14.2 M | 128 | **23.92** | 0.9236 | **12.2** | 19.3 |
| Zhang ECCV16 | ImageNet (1.3M images) | 32.2 M | 128 → 256 | 22.00 | 0.9152 | 14.8 | **38.1** |
| Zhang SIGGRAPH17 (no hints) | ImageNet (1.3M images) | 34.2 M | 128 → 256 | 23.73 | **0.9248** | 12.3 | 27.5 |

**Reading the table:**
- **Ours has the best PSNR and MAE**, though SIGGRAPH17 is close (−0.19 dB). SSIM is about equal for every model
  except ECCV16.
- **Ours does not beat the gray image on SSIM** (0.9236 against 0.9238). The gain over the lower bound is in PSNR
  (+1.23 dB), MAE and colorfulness. Image by image, our PSNR is higher on 73% of the test images and lower on 27%.
- **Ours is the least colorful model:** about half as colorful as the real photos.
- **ECCV16 is the most colorful:** as colorful as real photos (38.1 vs 37.9). But it has the worst PSNR, even below
  the gray image.
- **SIGGRAPH17 is the best balance:** almost our PSNR, with 40% more colorfulness.
- **No overfitting to the validation set:** our test PSNR (23.92) is close to our validation PSNR (24.06),
  so choosing the model on validation did not overfit it.

**Where the differences come from** (scoring lower is acceptable, requirements section 7):
- **The metrics reward safe colors.** PSNR and MAE punish a wrong vivid color much more than a dull one. A model
  that predicts dull colors (ours, trained with L1) wins on PSNR. A model that dares to predict vivid colors
  (ECCV16) loses PSNR even when it is often right: in `examples_test.png` it gives the Eastern Towhee its orange
  flank (ours leaves it gray), but it also tints the whole Hooded Merganser scene red. This is the PSNR versus
  colorfulness trade-off Member 1 measured (per image, PSNR correlates −0.94 with the photo's colorfulness).
- **Loss and output:** ECCV16 classifies each pixel into 313 color bins and was trained with class rebalancing,
  which favors rare, vivid colors (its code: softmax over 313 bins, then a 1x1 conv to ab). SIGGRAPH17's
  automatic output is a regression (its code: `out_reg`, a tanh). Ours is a regression trained with L1.
- **Training data:** they saw ~250x more images, of all kinds of scenes. We saw only birds, but the same kind of
  bird photos as the test set. That helps our PSNR on CUB and would hurt us on other photos.
- **Resolution:** their networks run at 256 on our upsampled 128 images, not on real 256 photos. This may cost
  them some detail, and it is the one way their input differs from ours.

**What the examples show** (`examples_test.png`, 6 test images picked with seed 42):
- **ECCV16 commits to vivid colors**, which is often right: the Eastern Towhee's orange flank, the
  Red-breasted Merganser's brown head and blue water, green foliage, a yellow-green Orange-crowned Warbler.
  Sometimes it is wrong: the Hooded Merganser's water turns red, and the White-throated Sparrow gets a yellow cast.
- **Ours stays beige or olive everywhere**, so it is never badly wrong but misses every bright bird color.
- **SIGGRAPH17 is in between:** green foliage and blue water, but mostly brownish birds.

**Process note (the test split was scored three times, always for the same final model):**
1. **Colab, 8 Dec:** the first attempt ran out of GPU memory in SIGGRAPH17, after scoring ours and ECCV16.
   Zhang's networks are now evaluated in chunks of 8 images (commit 5d0f8c4).
2. **Colab, 8 Dec:** the second attempt completed, but the session was disconnected before the results were
   copied to Drive, so the files were lost (the numbers had been recorded).
3. **Kaggle, 8 Dec:** the evaluation was repeated with `--again` to recreate the files (commit 94797ac; T4 GPU;
   the same `best.pt`, copied from Drive). Every score was identical to 4 decimals (ours 23.9156 dB, ECCV16
   22.0012, SIGGRAPH17 23.7269). The evaluation is reproducible on a different machine.
- **Why this is allowed:** the model and the images never changed, and nothing was chosen from the test scores,
  so the test set was not used for selection.
- **MLflow:** the runs of attempts 1–2 were lost with the Colab session. Attempt 3's runs are in the log saved
  from Kaggle (`colorization/m2/*-test`).

Figures: `comparison_test.png` (bars), `examples_test.png` (fixed-seed test images: gray | ours | ECCV16 |
SIGGRAPH17 | ground truth).

![Figure 5.1: test split (5,790 photos): ours, Zhang ECCV16, Zhang SIGGRAPH17 and the grayscale lower bound.](figures/outputs__colorization__benchmark__comparison_test.png)

*Figure 5.1: test split (5,790 photos): ours, Zhang ECCV16, Zhang SIGGRAPH17 and the grayscale lower bound.*

![Figure 5.2: six test photos picked with seed 42: gray | ours | ECCV16 | SIGGRAPH17 | ground truth.](figures/outputs__colorization__benchmark__examples_test.png)

*Figure 5.2: six test photos picked with seed 42: gray | ours | ECCV16 | SIGGRAPH17 | ground truth.*

### 6. Final selection

**Final model: `colorization/m2/unet-l1-finetuned`** (scratch ResNet encoder fine-tuned at lr 3e-5, L1 loss,
best epoch 25 of 30). Recorded in `DECISIONS.md` on 2026-12-08.
- **Rule:** among the main-encoder runs (the ResNet-50 run excluded), the highest validation PSNR; if two are within
  0.1 dB, the more colorful one.
- **When it was set:** the draft of 2026-12-06 (commit 822ab0a, before the experiments ran) gave this wording as an
  example ("for example, ..."). It was recorded as the rule on 2026-12-08, when the validation results were known
  (commit f4befde). The tie-break decided the choice: by PSNR alone, the perceptual run would have won.
- **Applied:** the perceptual run (24.12 dB, colorfulness 16.9) and the fine-tuned run (24.06 dB, 18.8) are
  0.06 dB apart, within the epoch-to-epoch noise, so the more colorful fine-tuned run is chosen.
  - It keeps the simpler L1 loss.
  - It loses less color than the perceptual run.
- **Test:** of our runs, only this one was scored on the test split. It was scored three times, with identical
  results and no choice made from them (process note, section 5). Its scores are in the benchmark table (section 5).
- **Deliverable:** `outputs/colorization/final/unet-l1-finetuned/best.pt` in the repo (Git LFS; epoch 25, validation
  PSNR 24.06 dB, the same numbers as the table in section 4).

### 9. References (Member 2's part; verify each before submission, team plan section 7)

- O. Ronneberger, P. Fischer, T. Brox. "U-Net: Convolutional Networks for Biomedical Image Segmentation." MICCAI 2015.
- R. Zhang, P. Isola, A. A. Efros. "Colorful Image Colorization." ECCV 2016. arXiv:1603.08511.
- R. Zhang, J.-Y. Zhu, P. Isola, X. Geng, A. S. Lin, T. Yu, A. A. Efros. "Real-Time User-Guided Image
  Colorization with Learned Deep Priors." ACM Transactions on Graphics (SIGGRAPH 2017). **Check the volume and
  issue:** the repository README's BibTeX says vol. 9, no. 4, which does not look like TOG's numbering for 2017.
- Code and weights: https://github.com/richzhang/colorization (commit 4f6009ed, BSD-2-Clause).
- J. Johnson, A. Alahi, L. Fei-Fei. "Perceptual Losses for Real-Time Style Transfer and Super-Resolution." ECCV 2016.
- K. Simonyan, A. Zisserman. "Very Deep Convolutional Networks for Large-Scale Image Recognition." ICLR 2015 (VGG-16).
- K. He, X. Zhang, S. Ren, J. Sun. "Deep Residual Learning for Image Recognition." CVPR 2016 (ResNet-50).

## 5. Task 2.2 captioning: data, evaluation and benchmark

*Member 3, captioning data and evaluation. Source: `docs/report/captioning_data.md`.*

Report sections owned by Member 3 (team plan, section 1). Every number below comes from a committed file, named next to it.
Code: `src/data/caption_*.py`, `src/evaluation/caption_*.py`, `src/visualization/caption_*.py`. Tests: `tests/test_caption*.py`.

### 1. Data

#### 1.1 From descriptions to captions

| Step | What | Why |
|---|---|---|
| Split | Images come only from `outputs/eda/splits.csv` (SHA-256 `c16c89bc…`): 5,092 train · 899 validation · 5,794 test. | The same split as Task 1 and colorization, with the 2 removed training duplicates still removed. The split is **by image**, so no caption of a test image is ever seen in training. |
| One caption per row | Each `description` is split on new lines with Task 1.1's `split_description`. Blank lines are dropped. | Every image has exactly **10** captions: 117,850 in total, Task 1.1's 117,880 minus the 3 removed images (`outputs/captioning/eda/findings.md`). |
| Cleaning | Train and validation captions go through Task 1.1's `_clean_caption`: 6 reviewed typo fixes, adjacent repeated words, grey → gray. **Test captions stay raw.** | The same text as Task 1.1's `clean_captions.csv`, with no second cleaning (team plan section 2). The references we are scored against are never edited. Changed: 8,223 train and 1,523 validation captions; 0 test captions. |
| Grayscale photos | The 8 grayscale images are **kept**. | Unlike colorization, their captions are still correct, and the encoder sees them as RGB, exactly as in Task 1. |

The caption table is rebuilt from the Hugging Face `description` column without decoding images (`src/data/caption_source.py`).
- When Task 1.1's `clean_captions.csv` exists, `check_against_task1` compares the two and fails if any caption differs.

#### 1.2 Tokenization and vocabulary (`outputs/captioning/vocab.json`)

![](figures/outputs__captioning__eda__vocab_coverage.png)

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

#### 1.3 Maximum length

![](figures/outputs__captioning__eda__caption_lengths.png)

- **Train captions are 15.3 words on average** (median 14, range 1–66), and 90/95/99% are at most 21/24/32 words.
  - Very few captions are shorter than 10 words, and there is a sharp peak at 12. This suggests the annotators were asked for a minimum length.
- **`max_len` = 26** = the 95th percentile (24 words) + `<start>` + `<end>`.
  - 5.0% of train captions are cut. `<end>` is always kept, so the model still learns to stop.
  - A longer limit would mostly add padding for the other 95%.

#### 1.4 Visual features (frozen encoder, cached)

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
- **Comparison features, cached and checked.** Two more sets of features are cached on Drive, so that only the decoder has to be retrained to compare encoders (team plan: Member 4's experiments):
  - the scratch ResNet at 224 (512 × 14 × 14, `c9f97ff032a5_224`). The encoder was trained at 128, so at 224 objects appear at a scale it never saw. Checked through its own Task 1 head: validation 35.71% and test 35.61%, against 53.39% and 56.02% at 128. The 14 × 14 grid is finer, but the features are much weaker;
  - the ImageNet ResNet-50 at 224 (2048 × 7 × 7, `resnet50-11ad3fa6_224`), labelled **pretrained comparison only**. It has no CUB head, so there is no accuracy check; the extraction checks that its weights did not change.

  **Both give better captions** with Member 4's attention decoder (validation CIDEr, beam 3): 0.714 at 128, 0.734 at 224 and 0.774 with ResNet-50. One run each; details in `docs/report/captioning_models_experiments.md`, section 5.

#### 1.5 Training pairs

`CaptionDataset` offers 3 modes:
- `all_pairs`: each of the 10 captions is its own example, 50,920 per epoch;
- `sample_one`: one random caption per image per epoch;
- `images`: features only, for generation.

The trade-off between the two training modes:
- **`all_pairs`** sees every phrasing of every image in each epoch (50,920 examples), so the decoder learns the full variety of the references. An epoch costs 10× more. Images with many near-identical template captions count 10 times, which may push the decoder further toward the templates (section 2.3).
- **`sample_one`** is 10× cheaper per epoch (5,092 examples), and every image counts once. Each caption is seen only about once every 10 epochs, so it needs more epochs to see the same text, and epoch-to-epoch losses are noisier.

Both see the same data in expectation. **The final choice is Member 4's**, made on validation together with the number of epochs.

### 2. Evaluation

#### 2.1 Protocol

- **One caption per image**, scored against **all 10 references** of that image, with pycocoevalcap (the COCO caption evaluation code).
- **One normalization for every system:** lowercase, the vocabulary tokenizer, grey → gray. It applies to the predictions and the references of our models and of BLIP alike.
  - Without grey → gray, a model trained on cleaned captions (always "gray") would be penalized against raw test references that say "grey". That would measure spelling, not captioning.
- **Splits:** model selection on validation. The test split is used once per final model (`src/evaluation/caption_evaluate.py` refuses it without `--final`).
- **Tracking:** every scored run (baselines, BLIP and our decoders) is logged through the shared tracker (`src/tracking`) to the MLflow experiment **`cub200-captioning`**, named like `cub200-classification` and `cub200-colorization` (`DECISIONS.md`).

#### 2.2 The metrics (all higher is better)

| Metric | What it is | What it measures | Weakness on CUB |
|---|---|---|---|
| BLEU-1…4 | Clipped n-gram **precision** against the references (geometric mean over 1…n-grams) × brevity penalty. Corpus-level. | Right words (BLEU-1) and right short phrases (BLEU-4). | Rewards stock phrases; see 2.3. |
| ROUGE-L | F-score (β = 1.2) of the **longest common subsequence**: precision and recall, each the maximum over the references. | Word order shared with a reference, gaps allowed. Recall-weighted. | Long common prefixes such as "this bird has" are cheap matches. |
| METEOR | Word alignment with exact, stem, synonym and paraphrase matches. Harmonic mean weighted to recall, with a fragmentation penalty. | Meaning-level word overlap: stems, synonyms and paraphrases count as matches, not only identical words. | Needs Java. |
| CIDEr (pycocoevalcap computes CIDEr-D) | TF-IDF weighted 1…4-gram cosine similarity to each reference, × 10, with clipping and a length penalty (σ = 6). IDF comes from the evaluated split's references. | **Distinctive** content: n-grams most images share get little weight. | Still rewards templates partly (2.3). |
| Diagnostics | Unique captions, average length, words used, share copied verbatim from train. | Whether the model says different things for different birds. | Not a similarity score. |

#### 2.3 Reference points, and why BLEU alone misleads on CUB

`outputs/captioning/baselines.json`, `outputs/captioning/runs.csv`, `outputs/captioning/figures/comparison_validation.png`.

| Test split (5,794 images) | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | CIDEr | Unique captions |
|---|---:|---:|---:|---:|---:|---:|
| Constant: "this bird has wings that are brown and has a white belly" for every image | 0.874 | 0.576 | 0.706 | 0.344 | 0.405 | 1 caption |
| Human: caption 1 vs the other 9 of the same image | 0.738 | 0.236 | 0.484 | 0.271 | 0.233 | 99.2% |
| Nearest train image: caption 1 of the train image closest in pooled encoder features (cosine) | 0.714 | 0.209 | 0.465 | 0.253 | 0.173 | 52.7% |

Validation gives the same picture within ±0.01: constant 0.569 BLEU-4 / 0.393 CIDEr, human 0.239 / 0.234, nearest 0.204 / 0.171.

![](figures/outputs__captioning__figures__comparison_validation.png)

**Finding: one fixed sentence scores higher than humans on every metric.** We investigated this before trusting it (team plan section 7). It is a property of the data, not a scoring bug: CUB's captions contain many **template sentences**.
- 11.3% of train captions occur ten or more times word for word. The constant sentence alone occurs 519 times in train, and 80 times in the validation references.
- The 4-gram "this bird has wings" is in the references of **62%** of validation images.

An n-gram metric with 10 references takes the best match over all of them, so a template sentence matches some reference of most images. Human captions describe different parts of each bird, and so overlap less with each other.

Consequences for how we report captioning:
1. **BLEU, ROUGE-L and METEOR cannot be read alone.** Every result table shows the constant baseline and the **unique-caption share**. A model that collapses to a few generic sentences can reach a high BLEU while ignoring the image.
2. **"Human agreement" is not an upper bound on CUB.** It is a reference point for how varied real descriptions are.
3. **The fair bar for "the model uses the image" is the nearest-train-image baseline.** It uses the frozen encoder alone and no language model. Our decoder should beat it on every metric with a high unique-caption share. The per-image best/worst CIDEr figures (`outputs/captioning/figures/<run>/`) show where it fails.

### 3. Benchmark: BLIP zero-shot (`src/evaluation/caption_benchmark.py`)

**Setup** (`outputs/captioning/benchmark/blip-base_test_meta.json`):
- **Model:** `Salesforce/blip-image-captioning-base`, Hugging Face revision `82a37760796d32b1411fe092ab5d4e227313294b`, 223,971,644 parameters (counted), transformers 5.27.0. Pretrained on web-scale image–text data; this checkpoint is fine-tuned on COCO captions (model card).
- **Zero-shot and unconditional:** never trained on CUB, no text prompt.
- **Decoding:** beam search, 3 beams, at most 30 new tokens; other generation settings at the transformers defaults.
- **Input:** BLIP's own preprocessing: the full photo converted to RGB, resized to 384 × 384 (bicubic, no crop), BLIP's mean/std. Our models get the 128 × 128 center crop. Each model gets the input it was trained for.
- **Run:** local CPU, float32, all 5,794 test images (12,097 s).
- **Scoring:** the same raw test references (10 per image), the same tokenizer and normalization (lowercase, vocabulary tokenizer, grey → gray) and the same metrics as every other system in this report.
- Predictions: `outputs/captioning/benchmark/blip-base_test_predictions.json`; per-image scores: `outputs/captioning/scores/benchmark__blip-base-zeroshot/`.

**Result** (`outputs/captioning/runs.csv`, row `benchmark/blip-base-zeroshot`; figures in `outputs/captioning/figures/benchmark__blip-base-zeroshot/` and `comparison_test.png`):

| Test split (5,794 images) | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | CIDEr | Unique captions | Avg. words |
|---|---:|---:|---:|---:|---:|---:|---:|
| BLIP base, zero-shot, unconditional (rev. `82a3776`; 384 × 384 full photo; 3 beams, ≤ 30 tokens; CPU float32) | 0.432 | 0.075 | 0.323 | 0.131 | 0.034 | 25.0% | 8.1 |
| Nearest train image (section 2.3) | 0.714 | 0.209 | 0.465 | 0.253 | 0.173 | 52.7% | 16.2 |
| Constant caption (section 2.3) | 0.874 | 0.576 | 0.706 | 0.344 | 0.405 | 1 caption | 12.0 |

![](figures/outputs__captioning__figures__comparison_test.png)

**Diagnostics** (after the metric normalization):
- 1,449 distinct captions for 5,794 images: **25.0% unique**.
- The most common caption, "a small bird perched on a branch of a tree", is given for **9.3%** of the images (539).
- **8.1 words** on average, against **15.3** for the test references (all 57,940; 16.2 for caption 1 alone).
- **320 distinct words** in total (our train vocabulary has 1,155 tokens). None of its captions is copied word for word from a train caption.

**Why the gap.** BLIP is below every reference point on every metric, for three reasons:
1. **Short captions.** At about half the reference length, BLEU's brevity penalty cuts every BLEU score, before any n-gram is compared.
2. **Scene, not plumage.** BLIP describes where the bird is ("perched on a branch", "flying in the sky", "swimming in a body of water"); CUB references describe parts and colors ("yellow belly", "black crown", "white wingbars"). 95% of its captions say "bird", but only 26% name any color. Its shared words carry no information: "bird" and "a" are in the references of 100% of test images and "small" in 81%, so CIDEr's TF-IDF weighting gives them almost no weight. Its scene words are rarely in the references ("branch" 1.3% of images, "perched" 0.7%, "flying" 1.0%, "sky" 0.4%, "water" 3.2%), so they rarely match at all. Hence the very low CIDEr (0.034).
3. **Never trained on CUB's attribute style.** That is why even the constant CUB-style sentence ("this bird has wings that are brown and has a white belly") scores higher on every metric: it uses CUB's phrasing, which these n-gram metrics reward (section 2.3).

This measures how well an off-the-shelf COCO captioner matches CUB's description style, not how well it sees birds. It is a lower bound for BLIP, not a ceiling for our models. A fair comparison of vision would need BLIP fine-tuned on CUB captions, which is outside Task 2.2.

**Failure example** (sample 9 of 10 drawn with `random.Random(42).sample(sorted(test_image_ids), 10)`, not hand-picked):

| | |
|---|---|
| Image | `Wilson_Warbler_0043_175491.jpg` (test) |
| BLIP | "a branch of a tree" |
| Reference 1 | "this little bird has a yellow green colored body, a small black tipped bill and a black crown." |
| Reference 2 | "this bird has a brown crown, a yellow breast, and a yellow belly." |
| Scores | BLEU-1 0.120, BLEU-4 0.000, METEOR 0.040, CIDEr 0.000 |

BLIP does not mention the bird at all: it describes the perch. The references are entirely about plumage colors (yellow body, black crown), which is the information our task asks for.

### References

- C. Wah, S. Branson, P. Welinder, P. Perona, S. Belongie. *The Caltech-UCSD Birds-200-2011 Dataset.* Caltech technical report CNS-TR-2011-001, 2011.
- S. Reed, Z. Akata, H. Lee, B. Schiele. *Learning Deep Representations of Fine-Grained Visual Descriptions.* CVPR 2016. (The CUB captions.)
- K. Papineni, S. Roukos, T. Ward, W.-J. Zhu. *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL 2002.
- C.-Y. Lin. *ROUGE: A Package for Automatic Evaluation of Summaries.* ACL Workshop 2004.
- S. Banerjee, A. Lavie. *METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments.* ACL Workshop 2005.
- M. Denkowski, A. Lavie. *Meteor Universal: Language Specific Translation Evaluation for Any Target Language.* Proceedings of the Ninth Workshop on Statistical Machine Translation (WMT), 2014. (pycocoevalcap runs `meteor-1.5.jar`, the Meteor 1.5 release this paper describes.)
- R. Vedantam, C. L. Zitnick, D. Parikh. *CIDEr: Consensus-based Image Description Evaluation.* CVPR 2015.
- J. Li, D. Li, C. Xiong, S. Hoi. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.* ICML 2022.
- pycocoevalcap (COCO caption evaluation): https://github.com/salaniz/pycocoevalcap
- BLIP checkpoint: https://huggingface.co/Salesforce/blip-image-captioning-base

## 6. Task 2.2 captioning: models, experiments and final selection

*Member 4, captioning model. Source: `docs/report/captioning_models_experiments.md`.*

> **Status: results in.** Every number below comes from one Colab run of
> `notebooks/captioning_model_launcher.ipynb` at commit `29ff4ef` (T4 GPU). The source of each number is
> `outputs/captioning/runs.csv`, the score folders `outputs/captioning/scores/caption__m4__*/`, and the training
> records `outputs/captioning/training/m4/<run>/` (history.csv, curves.png, summary.json, config.yaml).
> Tracker: experiment `cub200-captioning`, run names in the tables.

Data, vocabulary, features and metrics are Member 3's (`docs/report/captioning_data.md`,
`docs/report/captioning_HANDOFF.md`). This section uses them as they are.

### 1. What the decoder receives

- **Image:** the frozen scratch ResNet's last feature map before pooling, cached once by Member 3:
  512 × 8 × 8 at 128 × 128 (64 grid positions). The encoder is never run during training.
- **Words:** `vocab.json` (1,155 tokens, fingerprint `b8c7177984ad`), captions as 26 token ids:
  `<start>`, up to 24 words, `<end>`, `<pad>`.
- **Training pairs:** every (image, caption) pair once per epoch: 5,092 images × 10 captions = 50,920.

### 2. Models (`src/models/caption_decoder.py`)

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

### 3. Training (`src/training/train_caption.py`)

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

### 4. Decoding

- **Greedy:** the most likely word at each step, until `<end>` or 25 ids.
- **Beam search (k):** keeps the *k* most likely partial captions per image. A caption that has emitted `<end>` keeps
  its score and competes with the unfinished ones. Final ranking: total log-probability / length^α, α = 0 (plain
  log-probability) unless a run says otherwise.
- `<pad>` and `<start>` can never be generated.
- Unit tests check that beam search with k = 1 equals greedy, that a batch gives the same captions as one image at a
  time, and that a beam as wide as the search space finds the same caption as trying every caption.

### 5. Experiments

The "Changes" column gives each run's difference and the run it is compared with. All are chosen and compared on **validation**.

| Run (`caption/m4/...`) | Config | Changes | Purpose |
|---|---|---|---|
| `lstm-baseline` | `caption_lstm.yaml` | (baseline) | the requirement's LSTM baseline |
| `attention` | `caption_attention.yaml` | vs `lstm-baseline`: attention, with its regularizer (λ = 1) | the improved decoder |
| `attention-224` | `caption_attention_224.yaml` | vs `attention`: scratch ResNet features at 224 (14 × 14) | 128 vs 224 grid |
| `attention-resnet50` | `caption_attention_resnet50.yaml` | vs `attention-224`: ImageNet ResNet-50 (2048 × 7 × 7) | **pretrained comparison only** |
| greedy vs beam 3 vs beam 5 | evaluation flag | decoding only | decoding comparison |

#### Results (validation, 899 images)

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

![Figure 5.1: every decoder and decoding setting on validation, with the reference rows.](figures/outputs__captioning__figures__caption__m4__final__comparison_validation.png)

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

![Figure 5.2: LSTM baseline (the final model) per epoch: training vs validation loss, validation BLEU-4 and CIDEr, and the share of distinct captions; dashed line = best epoch.](figures/outputs__captioning__training__m4__lstm-baseline__curves.png)

*Figure 5.2: LSTM baseline (the final model) per epoch: training vs validation loss, validation BLEU-4 and CIDEr, and the share of distinct captions; dashed line = best epoch.*

![Figure 5.3: the same curves for the attention LSTM.](figures/outputs__captioning__training__m4__attention__curves.png)

*Figure 5.3: the same curves for the attention LSTM.*

#### What the results show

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

#### Attention (`outputs/captioning/figures/caption__m4__attention/attention_validation.png`)

- **Attention entropy 0.956** on validation (1.0 = uniform over the 8 × 8 grid): averaged over all words, the
  attention is close to uniform.
- The heatmaps show where it is not: the weight concentrates on the bird's body at the word just before a colour
  ("a" in "a black crown") and on the wing for "wings" / "brown". Function words ("this", "has", "and") get flat
  maps, which is what the gate β is for.
- With a near-uniform average, the attention context is close to the mean feature that the LSTM baseline already
  uses, which is consistent with the small difference between the two decoders.
- The regularizer may contribute. For a caption of a given length, its penalty is smallest when every position gets
  the same total attention, and uniform weights do exactly that. We did not train without it, so we cannot say how much it matters.

![Figure 5.4: attention heatmaps per generated word (attention LSTM, greedy, validation photos).](figures/outputs__captioning__figures__caption__m4__attention__attention_validation.png)

*Figure 5.4: attention heatmaps per generated word (attention LSTM, greedy, validation photos).*

### 6. Final selection rule (written before the runs)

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

![Figure 6.1: final model on test photos picked at random (seed 42): generated caption and reference captions.](figures/outputs__captioning__figures__caption__m4__final__examples_test.png)

*Figure 6.1: final model on test photos picked at random (seed 42): generated caption and reference captions.*

![Figure 6.2: final model, best test photos by per-image CIDEr.](figures/outputs__captioning__figures__caption__m4__final__best_test.png)

*Figure 6.2: final model, best test photos by per-image CIDEr.*

![Figure 6.3: final model, worst test photos by per-image CIDEr.](figures/outputs__captioning__figures__caption__m4__final__worst_test.png)

*Figure 6.3: final model, worst test photos by per-image CIDEr.*

### References

- K. Xu et al., "Show, Attend and Tell: Neural Image Caption Generation with Visual Attention", ICML 2015.
- O. Vinyals et al., "Show and Tell: A Neural Image Caption Generator", CVPR 2015.
- A. Vaswani et al., "Attention Is All You Need", NeurIPS 2017 (the Transformer decoder, not tried here; section 7).
- Metrics (BLEU, ROUGE-L, METEOR, CIDEr), BLIP and pycocoevalcap: references in `docs/report/captioning_data.md`.

## 7. Experiment tracking

*Member 5. Generated from the tracking stores by `notebooks/member5_integration_launcher.ipynb` on 2026-12-16.*

Every run goes through one interface, `src/tracking` (`tracker.log_params / log_metrics / log_artifact`), with three
backends: `none` (logs nothing; the default for smoke checks), `mlflow` (a SQLite store, `mlflow.db`) and `wandb`. No task
calls MLflow or W&B directly, so the tracking backend can change without touching the training code. Run names follow
`<task>/<member>/<description>` (e.g. `colorization/m2/unet-l1-finetuned`), and runs are tagged `baseline`, `experiment`,
`final`, `failed` or `smoke-test`. Each run logs its config, git commit, the encoder's and `splits.csv`'s SHA-256, input size, seed,
per-epoch curves, its final validation metrics and its checkpoint folder. Experiments: `cub200-classification`,
`cub200-colorization`, `cub200-captioning` (named after the classification experiment; DECISIONS.md, 2026-12-05 and 2026-12-08).

Stores read for this report. `committed_results`: every run of the three tasks, logged from the result files committed in the repo (tag `origin=backfilled`). `live_caption_validation_check`: the final caption model scored again on validation during this run (section 8.3):

| store | experiment | runs | finished | types |
|---|---|---|---|---|
| committed_results | cub200-captioning | 18 | 18 | experiment: 10, baseline: 7, final: 1 |
| committed_results | cub200-colorization | 10 | 10 | baseline: 4, experiment: 4, final: 2 |
| committed_results | cub200-classification | 10 | 10 |  |
| live_caption_validation_check | cub200-captioning | 1 | 1 | experiment: 1 |

![MLflow: cub200-captioning (committed_results)](figures/committed_results__cub200-captioning.png)

![MLflow: cub200-captioning (live_caption_validation_check)](figures/live_caption_validation_check__cub200-captioning.png)

Member 2's MLflow screenshots of the colorization runs (2026-12-08):

![mlflow_metrics](figures/colorization_m2__mlflow_metrics.png)

![mlflow_params_diff_1](figures/colorization_m2__mlflow_params_diff_1.png)

![mlflow_params_diff_2](figures/colorization_m2__mlflow_params_diff_2.png)

![mlflow_runs](figures/colorization_m2__mlflow_runs.png)

![mlflow_test_runs](figures/colorization_m2__mlflow_test_runs.png)

![mlflow_val_psnr_curves](figures/colorization_m2__mlflow_val_psnr_curves.png)



## 8. Reproducibility

*Member 5. A fresh Colab session (Tesla T4, Python 3.13.18, torch 2.14.1+cu130) cloned
`main` at commit `9144cae Report figures in the member sections, predict defaults to the final models, tests package, remove duplicate results folder (2026-12-17)` and ran everything below with `notebooks/member5_integration_launcher.ipynb` on
2026-12-16 23:41 UTC. Logs: `Final_evaluation/logs/`.*

### 8.1 Shared assets (team plan, section 2)

| file | what | fingerprint | matches_readme |
|---|---|---|---|
| outputs/baseline/best.pth | Task 1 encoder, epoch 91 (56.04%) | c9f97ff032a5cba2f4f6f3ff01bcbe05fb61a3aaf684775695dd13bead291bdf | True |
| outputs/eda/splits.csv | frozen split (LF or CRLF line endings) | f655f23974d4a0a422195ba3f621cca9e9e13f819448ab267e789b4394dbef40 | True |
| outputs/captioning/vocab.json | caption vocabulary (1155 tokens, max_len 26) | b8c7177984ad | True |

### 8.2 Unit tests and CLI smoke checks

| section | check | status | detail | seconds |
|---|---|---|---|---|
| tests | unit test suite | PASS | 250 tests; OK (skipped=2) | 98.2 |
| smoke: classification | predict (EfficientNet-B3, random weights) | PASS |  | 5.5 |
| smoke: classification | evaluate (scratch ResNet) | PASS |  | 8.0 |
| smoke: classification | evaluate (EfficientNet-B3) | PASS |  | 12.0 |
| smoke: classification | train (scratch ResNet) | PASS |  | 9.5 |
| smoke: classification | train (ResNet-50) | PASS |  | 15.9 |
| smoke: colorization | predict (random weights) | PASS |  | 5.7 |
| smoke: colorization | train (U-Net, fine-tuned encoder) | PASS |  | 20.8 |
| smoke: colorization | evaluate (test pipeline, 2 batches) | PASS |  | 12.2 |
| smoke: caption | train (LSTM, 3 batches) | PASS |  | 12.1 |

### 8.3 Numbers reproduced on this machine

| kind | number | written | measured | source | ok |
|---|---|---|---|---|---|
| reproduced on this machine | scratch ResNet encoder, test accuracy | 0.5604 | 0.560407 | src.cli evaluate (this run) | True |
| reproduced on this machine | final caption model, validation bleu4 | 0.6571 | 0.657078 | src.cli evaluate (this run) vs outputs/captioning/runs.csv | True |
| reproduced on this machine | final caption model, validation cider | 0.7342 | 0.734174 | src.cli evaluate (this run) vs outputs/captioning/runs.csv | True |
| reproduced on this machine | final caption model, validation meteor | 0.3860 | 0.385961 | src.cli evaluate (this run) vs outputs/captioning/runs.csv | True |
| reproduced on this machine | final caption model, validation unique_ratio | 0.0723 | 0.072303 | src.cli evaluate (this run) vs outputs/captioning/runs.csv | True |

The colorization test split was not scored again (it is scored once, for the final model; DECISIONS.md, 2026-12-14).
Its pipeline is covered by the smoke checks and the demo.

### 8.4 Every number in the results table traced to its committed file

| kind | number | written | measured | source | ok |
|---|---|---|---|---|---|
| README vs committed file | colorization final, test PSNR (dB) | 23.92 | 23.91564 | outputs/colorization/benchmark/benchmark_test.csv | True |
| README vs committed file | colorization final, test SSIM | 0.9236 | 0.92362 | outputs/colorization/benchmark/benchmark_test.csv | True |
| README vs committed file | colorization final, colorfulness | 19.3 | 19.26396 | outputs/colorization/benchmark/benchmark_test.csv | True |
| README vs committed file | real photos, colorfulness | 37.9 | 37.88989 | outputs/colorization/benchmark/benchmark_test.csv | True |
| README vs committed file | gray image, test PSNR (dB) | 22.68 | 22.68347 | outputs/colorization/benchmark/benchmark_test.csv | True |
| README vs committed file | gray image, test SSIM | 0.9238 | 0.92384 | outputs/colorization/benchmark/benchmark_test.csv | True |
| README vs committed file | Zhang SIGGRAPH17, test PSNR (dB) | 23.73 | 23.72693 | outputs/colorization/benchmark/benchmark_test.csv | True |
| README vs committed file | Zhang SIGGRAPH17, test SSIM | 0.9248 | 0.92477 | outputs/colorization/benchmark/benchmark_test.csv | True |
| README vs committed file | caption final, test BLEU-4 | 0.669 | 0.66906 | outputs/captioning/scores/caption__m4__final/test_scores.json | True |
| README vs committed file | caption final, test CIDEr | 0.775 | 0.775448 | outputs/captioning/scores/caption__m4__final/test_scores.json | True |
| README vs committed file | caption final, distinct captions (%) | 1.9 | 1.881256 | outputs/captioning/scores/caption__m4__final/test_scores.json | True |
| README vs committed file | constant caption, test BLEU-4 | 0.576 | 0.5756 | outputs/captioning/runs.csv | True |
| README vs committed file | constant caption, test CIDEr | 0.405 | 0.4049 | outputs/captioning/runs.csv | True |
| README vs committed file | BLIP zero-shot, test BLEU-4 | 0.075 | 0.0747 | outputs/captioning/runs.csv | True |
| README vs committed file | BLIP zero-shot, test CIDEr | 0.034 | 0.0342 | outputs/captioning/runs.csv | True |
| README vs committed file | EfficientNet-B3, test accuracy (%) | 70.31 | 70.314118 | outputs/transfer_learning/efficientnet_b3/evaluation_metrics.json | True |

### 8.5 Final checkpoints (committed in the repo)

| task | run | bytes | sha256 |
|---|---|---|---|
| classification | EfficientNet-B3, frozen backbone (Milestone 1 final) | 44566819 | 95a46b1ce69617905e1fdc90063ecb703b96519213cfa5afb5801ba702f24160 |
| colorization | colorization/m2/unet-l1-finetuned | 170678833 | fa3d24563e6fa42ef5a93c88c8990f01bbbf56e819199574c6f1463c4cf14520 |
| caption | caption/m4/lstm-baseline, beam search k = 3 | 17244343 | 883d3f155dc73c7fc793f1e15cb53204879a4b5f0d543d877be8113357039aba |

### 8.6 How to run it

```bash
git clone https://github.com/TokaElsaayed/Deep-project.git && cd Deep-project && git lfs install && git lfs pull
pip install -r requirements.txt
python -m unittest discover -s tests
python -m src.cli predict --config configs/cls_efficientnet_b3.yaml --image bird.jpg
python -m src.cli predict --config configs/colorization_l1_finetuned.yaml --checkpoint outputs/colorization/final/unet-l1-finetuned/best.pt --image bird.jpg
python -m src.cli predict --config configs/caption_lstm.yaml --checkpoint outputs/captioning/final/best.pt --image bird.jpg
```


## 9. Failures and limitations

*Each member's own entries (team plan, section 1).*

### Milestone 1: classification

See the end of section 2 (*Limitations and what was not done*).

### Member 1: Colorization data and evaluation

- **SSIM hardly measures color.** The structure comes from L, which is given: the gray image scores 0.92, and the final
  model does not beat it on test (0.9236 against 0.9238).
- **No metric checks whether a color is right for the species.** Colorfulness only says how much color there is. The
  Chipping Sparrow's gray image scores 41.9 dB although its red cap is lost.
- **The worst scores come from backgrounds:** the 8.5 to 12.3 dB images are mostly birds in green foliage.
- **One nearly gray photo is kept** (`California_Gull_0012_41272`), because the exclusion rule needs R = G = B exactly.
- **Low resolution:** 128 × 128, set by the Task 1 encoder.
- **The grayscale baseline is not in MLflow.** Its scores are in `outputs/colorization/runs.csv` and
  `grayscale_baseline.json`.
- **No best and worst figures for the final model on test.** They exist for validation; the test figures are the
  fixed-seed examples in `outputs/colorization/benchmark/examples_test.png`.

### Member 2: Colorization model

- **Dull colors with L1:** see section 4. The perceptual loss did **not** fix it: colors got duller (16.9 vs 19.5).
  On test, our final model is the least colorful model in the benchmark (19.3, against 27.5 for SIGGRAPH17 and
  38.1 for ECCV16).
- **No SSIM gain on test:** 0.9236, against 0.9238 for the gray image (section 5).
- **PSNR rewards dull predictions:** a gray image already scores 22.7 dB, and our colorful mistakes cost more
  than gray ones. This is why colorfulness and the figures are reported next to PSNR.
- **Ambiguous colors cannot be known from brightness:** the model guessed a blue sky behind the Hooded Oriole
  (really beige) and a dark background behind the White-crowned Sparrow (really green).
- **Small, classification-trained encoder:** our encoder learned from 5,088 images to tell species apart, not
  to colorize.
  - Fine-tuning it helped only a little (+0.13 dB).
  - The ImageNet ResNet-50 was clearly better (+0.54 dB vs the baseline, more colorful), so the encoder is the
    main limit.
- **One seed per run:** no repeat runs, so differences of ~0.05 dB between runs are within noise.
- **No hyperparameter tuning** (optional in Milestone 2): learning rates and the perceptual weight are
  reasoned defaults.
- **Resolution 128x128:** set by Task 1's encoder. Zhang's models were evaluated off their native 256x256.
- **Process:** a `--resume` after a Colab disconnect starts a new MLflow run (tagged `resumed=True`) that
  re-logs the earlier epochs, and the random-number state is not restored.

### Member 3: Captioning data and evaluation

- **The metrics reward templates** (2.3). We mitigate this with diagnostics and baselines, but no automatic metric here measures whether a caption describes *this* bird's species-defining features.
- **The test references keep Task 1.1's known typos** (`bil`, `supercillary`, `larsus`, `beek`, `whtie`, `rectices`: 208 occurrences). They cost every system equally and were deliberately not corrected, because the test set is never edited.
- **Validation references are cleaned while test references are raw.** Validation scores are therefore slightly optimistic relative to test. The baselines show a difference of at most 0.01.
- **Human agreement uses 9 references instead of 10**, so it is slightly pessimistic.
- **Caption 1 for the nearest-train-image baseline is an arbitrary choice.** Another caption of the same image would give slightly different scores.
- **Features are one center crop at 128.** Birds that fill little of the photo are small on the 8 × 8 grid. The 224 comparison tests this, but the encoder's own head loses about 20 points at 224 (test 35.61% vs 56.02%), so a better 224 caption score would be despite weaker features, not because of them.

### Member 4: Captioning model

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

### Member 5: integration

Checks that failed in the reproducibility run (section 8):

- **setup / git lfs install**: exit code 1
- **setup / git lfs pull**: exit code 1


## 10. Team contributions

**Member 1 (Colorization data and evaluation).** Member 1: the encoder checkpoint check; the Lab conversion; the dataset with the grayscale exclusion, augmentation and
image cache; the color EDA; the metrics and the grayscale lower bound; the result figures, built with a stub model; the
Colab launcher; the handoff to Member 2; and the tests for these parts.

**Member 2 (Colorization model).** Member 2: the colorization U-Net, the losses (L1, L1 + perceptual), the config-driven training loop with
checkpoints, resume and tracking, the 4 training configs, the Colab training notebook, the training-curve and
experiment-comparison figures, the test evaluation and Zhang et al. benchmark, and the tests for all of them
(`tests/test_colorization_unet.py`, `_training.py`, `_predict.py`, `_benchmark.py`).

**Member 3 (Captioning data and evaluation).** - Caption table from `splits.csv` with the shared Task 1.1 cleaning.
- Tokenizer and train-only vocabulary, with the cutoff and length analysis.
- Frozen-feature extraction and caching, with the 56.04% check and the frozen-weight test.
- Caption dataset and loaders for Member 4.
- Metrics module (BLEU-1…4, ROUGE-L, METEOR, CIDEr-D) with diagnostics and three reference baselines, including the template finding.
- Caption EDA and figures.
- BLIP zero-shot benchmark.
- Colab launcher and handoff document.

**Member 4 (Captioning model).** Member 4: the projection layer, the LSTM baseline and the attention LSTM; greedy and beam search; the training loop with
validation-CIDEr selection, resume and the frozen-feature check; the 4 decoder configs; the attention heatmaps and
entropy; the single-photo caption predictor; the experiments and the final selection; the Colab launcher; and the tests
(`tests/test_caption_decoder.py`, `tests/test_caption_training.py`).

**Member 5 (integration lead).** TODO (Member 5): write your line: shared encoder loader, task registry and CLI for the 3 tasks, tracker interface and backends, configs, README and requirements, reproducibility check, report, video, zip.

