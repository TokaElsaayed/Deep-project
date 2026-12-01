# Final training: tuned settings vs. baseline (scratch ResNet)

Every model was trained for 100 epochs with the same seed, data and recipe; only max_lr and weight_decay differ. The selected model has the highest validation accuracy. The test split was used only to report results, not to choose between models.

| Settings from | max_lr | weight_decay | Short-run val acc | Best val acc | Best epoch | Test acc | Test acc (flip TTA) | Training time (min) |
|---|---|---|---|---|---|---|---|---|
| Baseline (Experiment 9 settings) | 0.002 | 0.03 | — | 53.06% | 91 | 56.96% | 57.56% | 60 |
| Grid search | 0.001 | 0.03 | 8.57% | 52.39% | 92 | 55.76% | 55.78% | 61 |
| Random search | 0.001194 | 0.02821 | 8.23% | 52.61% | 89 | 55.92% | 56.04% | 61 |
| Optuna (TPE + pruning) **(selected)** | 0.001681 | 0.08927 | 8.90% | 53.95% | 90 | 57.70% | 58.44% | 60 |

The recorded Experiment 9 run reached 53.39% validation and 56.04% test accuracy (`outputs/baseline/README.md`). The baseline row above retrains those settings on the same hardware as the tuned runs.

Plot: `final_validation_curves.png`.
