# Bug post-mortem: scratch ResNet evaluated at 22.6% instead of 56.04%

## Symptom

The Experiment 9 checkpoint (`outputs/baseline/best.pth`, epoch 91) was reported at **56.04%** test accuracy (`outputs/baseline/README.md`). The visualization script evaluated the same file at **22.63%** (`outputs/scratch_resnet_visualizations/evaluation_summary.json`), with a mean confidence of only 0.11. No script in the repository reproduced 56.04%.

## Cause

The model definition in `src/models/scratch_resnet.py` did not match the model that produced the checkpoint. The original Experiment 9 notebook (`git show 4648d05:notebooks/experiment_9_scratch_resnet.ipynb`) used a first convolution with **stride 2**. The repository's `ScratchResNet` used **stride 1**.

A stride has no weights. So `load_state_dict(..., strict=True)` accepted the checkpoint without any error: every parameter name and shape matched. At run time, though, the stride-1 network passed feature maps twice as large in each direction through every layer (16×16 instead of 8×8 at the last stage for a 128×128 input). The learned filters were applied at a scale they were never trained on, and accuracy collapsed.

Every evaluation path in the repository (training-script evaluation, visualization, tuning) built the model from the same file. So none of them could reproduce the reported number.

## How it was found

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

## Fix

- `ScratchResNet` takes a `stem_stride` argument. It defaults to 2, the Experiment 9 architecture, and rejects any value other than 1 or 2.
- New training runs save `stem_stride` in the checkpoint's `config`. `load_checkpoint()` always uses the recorded value, so a checkpoint can no longer be loaded with the wrong stride. Older checkpoints don't record it; for those, `--stem-stride` selects it.
- The visualization script now uses the same `load_checkpoint()` as training and evaluation instead of its own copy.
- `tests/test_eval_consistency.py` checks:
  - the default stride
  - the last-stage feature-map size (8×8 vs 16×16)
  - that the Experiment 9 checkpoint loads with stride 2
  - that a stride recorded in a checkpoint takes precedence
  - (slow, `RUN_SLOW=1`) that the checkpoint reproduces 56.04% ± 0.2 on test

## Consequences

- **The reported Experiment 9 numbers are correct.** 56.04% test was reproduced. The 56.56% TTA figure was not re-measured by the diagnostic.
- **All outputs in `outputs/scratch_resnet_visualizations/` are invalid** (22.6% run) and must be regenerated: Grad-CAM, per-class accuracy, confusion matrix, prediction examples, confidence histogram.
- **The hyperparameter-tuning runs used a different architecture.** All grid, random and Optuna trials and the 100-epoch final retrains used the stride-1 model, because that was the code at the time. Those results are internally consistent and comparable with each other, but they describe a stride-1 variant (about 4× the compute per image), not Experiment 9 itself. The retrained "Experiment 9 settings" baseline in that study (53.06% val / 56.96% test) is a stride-1 model. `configs/hyperparameter_tuning.yaml` pins `stem_stride: 1` so those runs stay reproducible.

## Lesson

`strict=True` only checks parameter names and shapes, not hyperparameters that have no weights (stride, padding, dilation, pooling). Two safeguards prevent a repeat:
- Store the architecture configuration in the checkpoint and build the model from it.
- Have a test that reproduces a known validation or test number from the saved checkpoint.
