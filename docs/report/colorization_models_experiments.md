# Task 2.1 colorization: models, experiments, benchmark, final selection (Member 2)

Draft of Member 2's report sections (team plan, section 1). Numbers marked **[fill]** come from the Colab
runs; copy them from the files named next to them, and write each number's MLflow run name next to its table
(team plan, section 6). Data, metrics and their explanations are Member 1's sections
(`docs/report/colorization_HANDOFF.md`, `colorization_decisions.md`).

## 1. Models

### 1.1 Main model: U-Net on our scratch ResNet (Task 1 encoder)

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

### 1.2 Pretrained comparison: the same U-Net on an ImageNet ResNet-50

Only the encoder changes: torchvision's ResNet-50 with `ResNet50_Weights.DEFAULT` (the weights Task 1's transfer
learning used), normalized with ImageNet's mean/std. Its maps are 64 x 64x64, 256 x 32x32, 512 x 16x16 and
1024 x 8x8. `layer4` is dropped so the bottleneck is 8x8 like ours. The decoder's widths are fixed
(256, 128, 64, 32), so the decoder stays about the same size: 4,301,506 trainable parameters vs 3,039,938.
The difference comes only from the wider skip inputs. **This run is the pretrained comparison, not a main
result** (team plan, section 7).

### 1.3 Losses

- **L1 (baseline):** the mean absolute difference between predicted and true ab. When a pixel could be several
  colors, L1 is minimized by the median, which is less washed out than L2's average. It still drifts to
  "safe", dull colors.
- **L1 + perceptual (experiment 3):** L1 + 0.3 x the mean L1 distance between frozen VGG-16 features
  (relu1_2, relu2_2, relu3_3) of the predicted and true RGB images. Both images are rebuilt with
  `lab_to_rgb` (kornia, differentiable). The weight 0.3 makes both terms about equally strong: measured on 32
  validation images, the VGG term was ~3.4x the L1 term. VGG is part of the loss only: it is never trained,
  never saved and not used at prediction time.

## 2. Training setup (identical for every run unless stated)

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

## 3. Experiment tracking

All runs are logged with MLflow (experiment `cub200-colorization`, see `DECISIONS.md`) through the project's
tracker (`src/tracking`). Run names follow `colorization/m2/<description>`. Every run logs:
- the full config, git commit, encoder checkpoint SHA-256 (`c9f97ff0...` for the scratch ResNet) and `splits.csv` SHA-256
- input size, seed, batch size, parameter counts and the run folder on Drive
- per-epoch train loss, validation loss, PSNR, SSIM, MAE and colorfulness
- the best epoch's metrics, plus `config.yaml`, `history.csv`, `curves.png` and the validation figures
Tags: `baseline`, `experiment`, `final`, `smoke-test`, plus `benchmark=zhang`.

**[fill]** Screenshots: the MLflow run list, and one run's metric curves (`mlflow ui --backend-store-uri sqlite:///mlflow.db`
in the tracking folder saved on Drive).

## 4. Experiments (validation, best epoch of each run)

Source: `outputs/colorization/figures/m2_comparison/comparison_validation.md` (notebook section 9).
Each experiment changes ONE setting compared with the baseline.

| Run (MLflow name) | Change vs baseline | PSNR ↑ | SSIM ↑ | MAE ↓ (x255) | Colorfulness (real 38.0) | Best epoch |
|---|---|---:|---:|---:|---:|---:|
| grayscale lower bound (Member 1) | ab = 0 | 22.67 | 0.926 | 14.9 | 0.0 | - |
| `colorization/m2/unet-l1-frozen` (baseline) | - | 23.93 | 0.924 | 12.3 | 19.5 | 28 / 30 |
| `colorization/m2/unet-l1-finetuned` | encoder fine-tuned | [fill] | [fill] | [fill] | [fill] | [fill] |
| `colorization/m2/unet-l1-perceptual-frozen` | L1 + perceptual | [fill] | [fill] | [fill] | [fill] | [fill] |
| `colorization/m2/unet-l1-resnet50-frozen` (pretrained comparison) | ImageNet ResNet-50 | [fill] | [fill] | [fill] | [fill] | [fill] |

Figures: `comparison_validation.png` (bars), `comparison_curves_validation.png` (all runs per epoch),
`curves_<run>.png` (train vs validation curves per run), `figures/<run>/triplets_validation.png`.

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

**[fill] For each experiment:** the question, the result, and why (what worked and what didn't, Spec 7.3/7.4).
- **Exp. 1 (fine-tuning):** does adapting the Task 1 encoder (trained to tell species apart) to colorization
  help? Watch the train/validation gap: more trainable parameters can overfit 5,088 images.
- **Exp. 2 (ResNet-50):** how much does an encoder pretrained on 1.3M ImageNet photos help? If it is much better,
  our scratch encoder (trained on 5,088 images) is the bottleneck.
- **Exp. 3 (perceptual):** does a loss that compares what a network "sees" give more vivid colors? Expect higher
  colorfulness, possibly with a lower PSNR, because PSNR rewards safe, dull colors (Member 1's finding: per image,
  PSNR correlates -0.94 with how colorful the real photo is).

## 5. Benchmark: Zhang et al. (test split)

Source: `outputs/colorization/benchmark/benchmark_test.md` (notebook section 10).

**Method:**
- **Models:** Zhang et al.'s pretrained ECCV16 and SIGGRAPH17 colorizers, from their repository at commit
  `4f6009ed` (BSD-2 license), run by us on **our** 5,790 test images.
- **Same split, same metrics:** every model gets the same L channel, its ab is combined with that same L, and it
  is scored with the same metrics (RGB in [0,1] after `lab_to_rgb`, mean per image).
- **One difference:** their networks expect 256x256, so L is upsampled 128 → 256 (bicubic) for them and their ab
  is resized back to 128 (bilinear). This is stated next to their scores.
- **SIGGRAPH17:** used without user hints, i.e. fully automatic.

| Model | Trained on | Input | PSNR ↑ | SSIM ↑ | MAE ↓ (x255) | Colorfulness (real 37.9) |
|---|---|---|---:|---:|---:|---:|
| grayscale lower bound | - | 128 | 22.68 | 0.924 | 14.8 | 0.0 |
| ours: [fill final run] | CUB train (5,088 images) | 128 | [fill] | [fill] | [fill] | [fill] |
| Zhang ECCV16 | ImageNet (1.3M images) | 128 → 256 | [fill] | [fill] | [fill] | [fill] |
| Zhang SIGGRAPH17 (no hints) | ImageNet (1.3M images) | 128 → 256 | [fill] | [fill] | [fill] | [fill] |

**[fill] Where the differences come from** (scoring lower is acceptable, requirements section 7):
- **Training data:** they trained on ~250x more images and on all kinds of scenes; ours trained on birds only.
- **Loss:** ECCV16 predicts a distribution over 313 color bins with class rebalancing, which makes rare, vivid
  colors more likely. That gives higher colorfulness, but a wrong vivid color costs more PSNR than a dull one.
- **Resolution:** their networks run at 256 on our upsampled 128 images, which is not their native setting.

Figures: `comparison_test.png` (bars), `examples_test.png` (fixed-seed test images: gray | ours | ECCV16 |
SIGGRAPH17 | ground truth).

## 6. Final selection

**[fill]** The final model and why, chosen on **validation** only:
- **Rule (decide BEFORE looking at the test set and record it in `DECISIONS.md`):** for example, "the main-encoder
  run (not ResNet-50) with the highest validation PSNR; if two are within 0.1 dB, the more colorful one".
- **Then:** the test split is used once, for that model only (notebook section 10). Its test scores are the ones
  in the benchmark table.
- **Deliverable:** the model's `best.pt` on the shared Drive: `dl_project/checkpoints/colorization/m2/<run>/best.pt`.

## 7. Failures and limitations (Member 2's entries)

- **Dull colors with L1:** see section 4. [fill] whether the perceptual loss fixed it, partly or not.
- **PSNR rewards dull predictions:** a gray image already scores 22.7 dB, and our colorful mistakes cost more
  than gray ones. This is why colorfulness and the figures are reported next to PSNR.
- **Ambiguous colors cannot be known from brightness:** the model guessed a blue sky behind the Hooded Oriole
  (really beige) and a dark background behind the White-crowned Sparrow (really green).
- **Small, classification-trained encoder:** our encoder learned from 5,088 images to tell species apart, not
  to colorize. [fill] what experiments 1 and 2 showed about this.
- **One seed per run:** no repeat runs, so differences of ~0.05 dB between runs are within noise.
- **No hyperparameter tuning** (optional in Milestone 2): learning rates and the perceptual weight are
  reasoned defaults.
- **Resolution 128x128:** set by Task 1's encoder. Zhang's models were evaluated off their native 256x256.
- **Process:** a `--resume` after a Colab disconnect starts a new MLflow run (tagged `resumed=True`) that
  re-logs the earlier epochs, and the random-number state is not restored.

## 8. Team contributions (Member 2's line)

Member 2: the colorization U-Net, the losses (L1, L1 + perceptual), the config-driven training loop with
checkpoints, resume and tracking, the 4 training configs, the Colab training notebook, the training-curve and
experiment-comparison figures, the test evaluation and Zhang et al. benchmark, and the tests for all of them
(`tests/test_colorization_unet.py`, `_training.py`, `_predict.py`, `_benchmark.py`).

## 9. References (Member 2's part; verify each before submission, team plan section 7)

- O. Ronneberger, P. Fischer, T. Brox. "U-Net: Convolutional Networks for Biomedical Image Segmentation." MICCAI 2015.
- R. Zhang, P. Isola, A. A. Efros. "Colorful Image Colorization." ECCV 2016. arXiv:1603.08511.
- R. Zhang, J.-Y. Zhu, P. Isola, X. Geng, A. S. Lin, T. Yu, A. A. Efros. "Real-Time User-Guided Image
  Colorization with Learned Deep Priors." ACM Transactions on Graphics (SIGGRAPH 2017). **Check the volume and
  issue:** the repository README's BibTeX says vol. 9, no. 4, which does not look like TOG's numbering for 2017.
- Code and weights: https://github.com/richzhang/colorization (commit 4f6009ed, BSD-2-Clause).
- J. Johnson, A. Alahi, L. Fei-Fei. "Perceptual Losses for Real-Time Style Transfer and Super-Resolution." ECCV 2016.
- K. Simonyan, A. Zisserman. "Very Deep Convolutional Networks for Large-Scale Image Recognition." ICLR 2015 (VGG-16).
- K. He, X. Zhang, S. Ren, J. Sun. "Deep Residual Learning for Image Recognition." CVPR 2016 (ResNet-50).

## 10. For Member 5 (README and CLI)

Until colorization is registered in `src/tasks/__init__.py` (2 lines, see the TODO in `src/tasks/colorization.py`):

```
python -m src.training.train_colorization --config configs/colorization.yaml --data-root /content/colorization
python -m src.tasks.colorization --config configs/<final>.yaml --image path/to/bird.jpg --checkpoint <run>/best.pt
python -m src.evaluation.colorization_benchmark --config configs/<final>.yaml --data-root /content/colorization \
    --checkpoint-root <Drive>/checkpoints --zhang-repo /content/zhang
```

After registration: `python -m src.cli train --task colorization --config configs/colorization.yaml` and
`python -m src.cli predict --task colorization --image path/to/bird.jpg`.
No new packages: torchvision already provides ResNet-50 and VGG-16; Zhang's code is cloned, not installed.
