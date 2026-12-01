# Milestone 1: bird species classification on CUB-200-2011

## 1. Setup

- **Data.** CUB-200-2011 from the Hugging Face Hub (`Multimodal-Fatima/CUB_train`, `CUB_test`): 200 species, 11,788 images.
- **Split.** `outputs/eda/splits.csv` is fixed once and used by every model:
  - **5,092 train** and **899 validation** images: a stratified 15% of the official training set.
  - **5,794 test** images: the official test set.
- **How the split is used.** The validation set chooses checkpoints, hyperparameters and stages. The test set is evaluated once per final model and is never used for a decision.

## 2. Results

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

## 3. Metrics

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

## 4. Final model: EfficientNet-B3 (frozen backbone)

- **Selection rule.** The model with the highest **validation** accuracy is selected. EfficientNet-B3 feature extraction has the highest validation accuracy of all models: 69.30%, compared with 68.85% for its own fine-tuning stage, 64.29% for ResNet-50, and 53.95% for the best scratch model.
- **Test result.** Its test accuracy of 70.31% was looked at only after the choice was made.
- **Cost.** It is also the cheapest to train: only the 200-class linear head learns (about 0.3 M parameters on top of 1,536 frozen features). The whole run took 35 minutes on a T4.
- **Not compared against.** The CLIP linear probe from the benchmark (80.32% test) is higher. It is an external pretrained model evaluated with our protocol, used as a reference rather than as a candidate. It shows the clearest way to improve: better frozen features (section 7).

## 5. Why the frozen EfficientNet-B3 beats the fine-tuned ResNet-50

Fine-tuning *should* help, and it does help ResNet-50 (feature extraction 60.85% → fine-tuning 64.29% validation). Even so, a frozen EfficientNet-B3 ends 4 points higher. Four reasons, in order of how much evidence we have:

1. **A better starting point.** In torchvision's weight table, the EfficientNet-B3 weights reach 82.0% ImageNet top-1, against 80.9% for the ResNet-50 weights we used. Its frozen features are already more discriminative, and with frozen features the final accuracy is bounded by feature quality.
2. **Higher input resolution: 300 px vs 224 px.** Bird species differ in small details: bill shape, eye ring, wing bars. At 300 px each detail covers about 1.8 times as many pixels.
3. **Fine-tuning on 5,092 images saturates fast.** ResNet-50's best fine-tuning epoch was **2** (of 9, stopped early), and EfficientNet-B3's was **1**. After that, validation accuracy stayed flat or slightly lower, within about 1 point of the best, while training accuracy kept creeping up (to 87% and 92%). With about 25 images per class, updating millions of backbone weights mainly fits the training set. Freezing the backbone acts as strong regularization.
4. **Context helps on CUB.** In the Grad-CAM figures, the frozen EfficientNet-B3 often draws evidence from the background (bark, beach, water), while the fine-tuned ResNet-50 focuses on bird parts (`outputs/gradcam/observations.md`, finding 2). Habitat correlates with species in CUB, so this context is a real signal. It is, however, a shortcut that could fail on unusual photos.

A cleaner test would fine-tune both models at the same resolution and with a longer warm-up. That was not done for this milestone.

## 6. Scratch vs transfer (56% vs 66–70%)

The scratch ResNet learns everything from 5,092 images at 128 px. The transfer models start from features learned on 1.28 M ImageNet images. Regularization (CutMix, label smoothing, weight decay, dropout) and 100 epochs took the scratch model from 10% (basic CNN) to 56%, but it cannot make up for the missing pretraining.

Hyperparameter tuning helped a little. The Optuna setting reached 57.70% test, against 56.96% for the Experiment 9 settings retrained under identical conditions (+0.74 points). Both runs used a stem-stride-1 variant of the network. See `outputs/hyperparameter_tuning/README.md`.

## 7. Explainability and benchmark

- **Grad-CAM** (`outputs/gradcam/`, `src/visualization/gradcam.py`): the module is our own hook-based implementation, tested against a direct autograd computation. Findings: each model has a typical map style; the best model uses context the most; errors are either (a) right region but look-alike species, or (b) wrong-class evidence taken from the background.
- **Benchmark** (`docs/report/benchmark.md`): published methods reach 84–92% on the same test images. The main reasons for our gap are 448 px inputs, full fine-tuning, 15% more training data and part-based architectures.

  On **our** split, CLIP ViT-B/16 reaches **55.32% zero-shot**, with no CUB training: that is level with our scratch ResNet. A **linear probe** on its frozen features reaches **80.32%**, 10 points above our best model with the same frozen-backbone-plus-linear-head recipe. The difference is the pretraining data: web image-text pairs vs ImageNet-1k. This is the strongest evidence that, for 5,092 images, feature quality matters more than anything we tuned. It also makes CLIP the natural backbone for the captioning milestone.

## 8. Reproducibility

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

## 9. Limitations and what was not done

- **One seed per model.** Differences under about 1 point (for example the tuning candidates) are within run-to-run noise.
- **Missing tuning comparison.** The per-method comparison (trials, time, pruning for grid / random / Optuna) was lost with the Kaggle output. Only the final 100-epoch retrains were recovered. It can be regenerated with `python src/training/tune_scratch_resnet.py --method all` (about 2.5 GPU hours).
- **No resume support.** The training scripts don't save per-epoch resume checkpoints (`--resume`). All reported runs completed, so none needed resuming, and changing the original training loops after the fact would have risked their reproducibility.
- **Input sizes differ from the EDA.** The models use 128 / 224 / 300 px instead of the 224 px suggested in the EDA. The scratch model uses 128 px to fit 100 epochs in the GPU budget; the transfer models use the resolution their pretrained weights expect.
- **Grad-CAM is qualitative.** It covers 38 images; no bounding-box overlap was measured.
