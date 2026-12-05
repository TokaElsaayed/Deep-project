# Task 2.1 colorization: decisions to defend (Member 1: data and evaluation)

Each entry gives the decision, the reason, and a likely exam question with a short answer.
New entries are added at the end of each step.

---

## Step 0: encoder checkpoint (`outputs/baseline/best.pth`)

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
- **Why:** a stride has no weights, so a stride-1 model loads the same checkpoint without any error. It then sees feature maps twice as large as in training, which caused the 22.6% bug in Milestone 1 (`docs/report/bug_postmortem.md`). The encoder must be loaded with `load_checkpoint()`, which uses stride 2.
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

## Step 2: Lab conversion (`src/data/color.py`)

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

## Step 3: dataset (`src/data/colorization_source.py`, `src/data/colorization_dataset.py`, `scripts/cache_colorization.py`, `configs/colorization_data.yaml`)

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

## Step 4: colorization EDA (`src/visualization/colorization_eda.py`, `outputs/colorization/eda/`)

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

## Step 5: metrics and grayscale baseline (`src/evaluation/colorization_metrics.py`)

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

## Step 6: figures (`src/visualization/colorization_figures.py`, stub `src/models/colorization_stub.py`)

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
