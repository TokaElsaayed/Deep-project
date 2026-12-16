# Task 2.1 colorization: models, experiments, benchmark, final selection (Member 2)

Member 2's report sections (team plan, section 1), for Member 5 to combine into the report. Every number comes
from the MLflow run named next to its table (team plan, section 6) and from the files named next to it
(`outputs/colorization/figures/`, `outputs/colorization/benchmark/`). Data, metrics and their explanations are Member 1's sections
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

## 4. Experiments (validation, best epoch of each run)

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

![Figure 4.1: the four runs and the grayscale lower bound on validation (best epoch of each run).](../../outputs/colorization/figures/m2_comparison/comparison_validation.png)

*Figure 4.1: the four runs and the grayscale lower bound on validation (best epoch of each run).*

![Figure 4.2: validation metrics per epoch, all runs on one chart.](../../outputs/colorization/figures/m2_comparison/comparison_curves_validation.png)

*Figure 4.2: validation metrics per epoch, all runs on one chart.*

![Figure 4.3: training vs validation curves of the final model, unet-l1-finetuned.](../../outputs/colorization/figures/m2_comparison/curves_unet-l1-finetuned.png)

*Figure 4.3: training vs validation curves of the final model, unet-l1-finetuned.*

![Figure 4.4: final model on validation photos: grayscale input, our colorization, ground truth.](../../outputs/colorization/figures/colorization/m2/unet-l1-finetuned/triplets_validation.png)

*Figure 4.4: final model on validation photos: grayscale input, our colorization, ground truth.*

![Figure 4.5: final model, best and worst validation photos by PSNR.](../../outputs/colorization/figures/colorization/m2/unet-l1-finetuned/best_worst_validation.png)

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

![Figure 5.1: test split (5,790 photos): ours, Zhang ECCV16, Zhang SIGGRAPH17 and the grayscale lower bound.](../../outputs/colorization/benchmark/comparison_test.png)

*Figure 5.1: test split (5,790 photos): ours, Zhang ECCV16, Zhang SIGGRAPH17 and the grayscale lower bound.*

![Figure 5.2: six test photos picked with seed 42: gray | ours | ECCV16 | SIGGRAPH17 | ground truth.](../../outputs/colorization/benchmark/examples_test.png)

*Figure 5.2: six test photos picked with seed 42: gray | ours | ECCV16 | SIGGRAPH17 | ground truth.*

## 6. Final selection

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

## 7. Failures and limitations (Member 2's entries)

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

Colorization is registered in `src/tasks/__init__.py`, so the shared CLI runs it:

```
python -m src.cli train   --config configs/colorization.yaml --data-root /content/colorization
python -m src.cli predict --config configs/colorization_l1_finetuned.yaml --checkpoint <run>/best.pt --image path/to/bird.jpg
```

`python -m src.cli evaluate` is the test evaluation. It needs `--final`, and it was already done for the final model.
The direct entry points also take the checkpoint and tracking folders:

```
python -m src.training.train_colorization --config configs/colorization.yaml --data-root /content/colorization
python -m src.tasks.colorization --config configs/<final>.yaml --image path/to/bird.jpg --checkpoint <run>/best.pt
python -m src.evaluation.colorization_benchmark --config configs/<final>.yaml --data-root /content/colorization \
    --checkpoint-root <Drive>/checkpoints --zhang-repo /content/zhang
```

No new packages: torchvision already provides ResNet-50 and VGG-16; Zhang's code is cloned, not installed.
