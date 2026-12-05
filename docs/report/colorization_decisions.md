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
