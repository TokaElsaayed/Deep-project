# Task 2.1 colorization: handoff from Member 1 (data + evaluation) to Member 2 (model + training)

Everything below is on `main` and was tested on Colab/Kaggle (53 unit tests, all passing; 1 skipped on purpose). Run it with `notebooks/colorization_launcher.ipynb`.
Reasons behind each choice: `docs/report/colorization_decisions.md`.

## 1. Data in 4 lines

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

### Data flow: L in, ab out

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

## 2. Scaling (do not change; defined once in `src/data/color.py`)

| Channel | Lab range | Model range | Formula |
|---|---|---|---|
| L | 0 … 100 | −1 … 1 | `L / 50 − 1` |
| a, b | about −110 … 110 | −1 … 1 | `ab / 110` |

- **Model interface:** `forward(L [B,1,H,W]) -> ab [B,2,H,W]`, in the same [−1, 1] scale. A final `tanh` fits this range exactly.
- **Back to RGB:** always `lab_to_rgb(L, ab)`, which returns RGB in [0, 1], clipped. It is the only conversion used by the metrics and the figures.
  - With the default kornia backend it is differentiable, so it can also be used for a loss in RGB. The scikit-image fallback is not differentiable.

## 3. Encoder: the scratch ResNet (`outputs/baseline/best.pth`)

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

## 4. Evaluate a model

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

## 5. Rules we agreed on

- **Choices are made on validation only.** Use **test** only once, for the final chosen model: `evaluate_model` on `make_loader("test", cfg)`, and `run_figures(..., "test", ...)` for the report.
- **Never re-split.** Never change `splits.csv`, the exclusion list or the scaling.
- **Every script takes `--smoke`** (a few images, CPU).

## 6. What the data looks like (Step 4 EDA, train only: `outputs/colorization/eda/findings.md`)

- **Most pixels are near gray:** 41% have chroma below 10, and 66% below 20.
- **Colors lean warm:** b has mean +9 and std 19; a has mean −3 and std 10. The "safe" average color is **brownish/sepia**, so an L1/L2 model will drift there.
- **Bird colors are small, rare patches** (orange, red, blue), so a pixel-averaged loss gives them little weight. If outputs look dull, consider **class-rebalanced or classification-style losses** (Zhang et al., ECCV 2016) or a perceptual/GAN term. That is Member 2's choice.

