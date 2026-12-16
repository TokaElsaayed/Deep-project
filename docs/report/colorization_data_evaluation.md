# Task 2.1 colorization: data and evaluation (Member 1)

The reason behind each choice is in `docs/report/colorization_decisions.md` (entry numbers in brackets). The models and
results are in `docs/report/colorization_models_experiments.md`.

## 1. Data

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

![Figure 1.1: eight train photos, each split into L (the model input) and a, b (the color target).](../../outputs/colorization/eda/lab_examples.png)

*Figure 1.1: eight train photos, each split into L (the model input) and a, b (the color target).*

![Figure 1.2: training augmentation, random crop and horizontal flip only; the colors are never changed.](../../outputs/colorization/eda/augmentation_examples.png)

*Figure 1.2: training augmentation, random crop and horizontal flip only; the colors are never changed.*

## 2. What the training colors look like

Train split only, 5,088 images (`outputs/colorization/eda/`).

- **Most pixels are close to gray:** 41% have a chroma below 10, and 66% below 20.
- **Colors lean warm:** b has mean +9.1, and a has mean −2.6. The safe guess for a model is a brownish color, not gray.
- **Strong bird colors are small, rare patches.** A loss averaged over pixels gives them little weight, so dull
  predictions are the expected failure.

![Figure 2.1: the a and b values of all train pixels (log scale), jointly and one channel at a time; most pixels are close to gray.](../../outputs/colorization/eda/ab_histogram.png)

*Figure 2.1: the a and b values of all train pixels (log scale), jointly and one channel at a time; most pixels are close to gray.*

![Figure 2.2: colorfulness (Hasler and Süsstrunk) and mean color strength (chroma) per train photo.](../../outputs/colorization/eda/colorfulness.png)

*Figure 2.2: colorfulness (Hasler and Süsstrunk) and mean color strength (chroma) per train photo.*

## 3. Metrics and the lower bound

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

## 4. Failures and limitations (Member 1's entries)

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

## 5. Team contributions (Member 1's line)

Member 1: the encoder checkpoint check; the Lab conversion; the dataset with the grayscale exclusion, augmentation and
image cache; the color EDA; the metrics and the grayscale lower bound; the result figures, built with a stub model; the
Colab launcher; the handoff to Member 2; and the tests for these parts.

## 6. References

- D. Hasler, S. Süsstrunk. "Measuring Colorfulness in Natural Images." SPIE Human Vision and Electronic Imaging, 2003.
- Z. Wang, A. Bovik, H. Sheikh, E. Simoncelli. "Image Quality Assessment: From Error Visibility to Structural
  Similarity." IEEE Transactions on Image Processing, 2004.
- R. Zhang, P. Isola, A. A. Efros. "Colorful Image Colorization." ECCV 2016.
