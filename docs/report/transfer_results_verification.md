# Transfer-learning results: which numbers are authoritative

## Problem

The repository contained two slightly different sets of test results for the same transfer-learning models:

| Source | EfficientNet-B3 (feature extraction) | ResNet-50 (fine-tuning) |
|---|---|---|
| `outputs/transfer_learning/<model>/evaluation_metrics.json` | 70.31% acc, loss 1.6243 | 66.29% acc, loss 1.2535 |
| `outputs/transfer_learning/comparison_all_experiments.csv` | 70.37% acc, loss 1.8254 | 66.33% acc, loss 1.2528 |

Neither file said which one was final.

## Where each version came from

- `comparison_all_experiments.csv` was produced at the end of training in the original Colab notebook (`DLproj.ipynb`, commit `1eba7f2`).
- The `evaluation_metrics.json` files (with `per_class_metrics.csv`, `confusion_matrix.csv` and `test_predictions.csv`) were written by the repository's own evaluation command, `python -m src.training.transfer_learning evaluate`, and committed in `502af81` ("Update transfer learning evaluation results").

## Verification (2026-12-01)

The saved checkpoints (`outputs/transfer_learning/<model>/<stage>/best_checkpoint.pth`, Git LFS, commit `078806a`) were checked in two ways:

1. **Metadata.** The model, stage, best epoch, best validation accuracy, best validation loss and training time stored in each checkpoint match `history.csv` and `evaluation_metrics.json` exactly, so these are the checkpoints that produced the reported results.
2. **Re-evaluation.** The selected EfficientNet-B3 feature-extraction checkpoint was re-evaluated on Colab (T4 GPU, mixed precision, current PyTorch) with the unchanged repository command, writing to a separate folder so the committed files were not overwritten:

| EfficientNet-B3, feature extraction | Test accuracy | Correct / 5,794 | Test loss | Macro F1 |
|---|---:|---:|---:|---:|
| Re-evaluation, 2026-12-01 | 70.30% | 4,073 | 1.6533 | 70.29% |
| `evaluation_metrics.json` (committed) | 70.31% | 4,074 | 1.6243 | 70.33% |
| `comparison_all_experiments.csv` | 70.37% | ~4,077 | 1.8254 | 70.36% |

The re-evaluation differs from `evaluation_metrics.json` by one image. This is expected run-to-run noise from mixed-precision arithmetic and a newer PyTorch/torchvision version. It is further from the CSV, especially in test loss.

## Decision

- **Authoritative:** the `evaluation_metrics.json` files. The reported test accuracies are **70.31%** (EfficientNet-B3, feature extraction) and **66.29%** (ResNet-50, fine-tuning). They are the same numbers used in `model_comparison.md` and `comparison.csv`.
- **Superseded:** `comparison_all_experiments.csv`. It is kept as the training-notebook record because it is the only source of test results for the two stages that were *not* selected by validation accuracy (EfficientNet-B3 fine-tuning, ResNet-50 feature extraction). Those two rows should be cited as "notebook evaluation", not as final results.
- **Inference time:** the re-evaluation measured 0.37 s/image, but that time was dominated by CPU image decoding on Colab, not by the model, so it is not used. The committed value (0.099 s/image end-to-end) is kept, with its stated timing method.

## Scope note

Only the selected EfficientNet-B3 checkpoint was re-evaluated. A full re-evaluation of all four checkpoints takes about 40 minutes per model on Colab because of data loading. The ResNet-50 result was not re-run. It is trusted on the same basis: its checkpoint metadata matches exactly and it was produced by the same command.
