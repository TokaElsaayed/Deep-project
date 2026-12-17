# Hyperparameter-tuning results (scratch ResNet)

## Where these files come from

The tuning ran on Kaggle, and its output folders were not kept. The files in `final/` were **recovered from the saved training log** in `notebook0ce43d1600.ipynb` (Kaggle, 2026-11-01, 2 × T4) by running:

```bash
python scripts/extract_tuning_from_notebook.py
```

The script copies each number from a printed log line; nothing is estimated. For every run it also checks that all 100 epochs are present and that the best epoch in `history.csv` equals the checkpoint epoch reported by the evaluation. Precision is limited to what the log printed: two decimals for accuracies in percent and four for losses.

| File | Content |
|---|---|
| `final/<candidate>/history.csv` | Per-epoch train/validation loss and accuracy (100 epochs) |
| `final/<candidate>/evaluation_results.json` | Checkpoint epoch, best validation accuracy, test loss/accuracy, flip-TTA test loss/accuracy |
| `final/<candidate>/training_minutes.txt` | Training time from the notebook's printed summary table |
| `final/final_comparison.csv` | One row per candidate, with `selected` = highest validation accuracy |
| `final/final_comparison.md` | The summary table exactly as the notebook displayed it |
| `final/final_validation_curves.png` | The validation-curve plot, decoded from the notebook output |

**Not recovered:** the checkpoints (`best.pth`), per-epoch learning-rate values, and everything from the tuning searches themselves (`grid_trials.csv`, `random_trials.csv`, `optuna_trials.csv`, `comparison.csv`, `best_score_comparison.png`). Those came from a separate Kaggle notebook (`carolleid/notebook7edfc21ea0`) whose output is no longer available. From the searches, only each method's best setting and its 10-epoch validation accuracy survive, because the final-training log printed them.

## Results: full 100-epoch retraining

| Settings from | max_lr | weight_decay | 10-epoch val acc | Best val acc | Best epoch | Test acc | Test acc (flip TTA) | Minutes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Experiment 9 settings) | 0.002 | 0.03 | — | 53.06% | 91 | 56.96% | 57.56% | 60 |
| Grid search | 0.001 | 0.03 | 8.57% | 52.39% | 92 | 55.76% | 55.78% | 61 |
| Random search | 0.001194 | 0.02821 | 8.23% | 52.61% | 89 | 55.92% | 56.04% | 61 |
| **Optuna (TPE + pruning), selected** | 0.001681 | 0.08927 | 8.90% | **53.95%** | 90 | **57.70%** | **58.44%** | 60 |

The winner is chosen on validation accuracy; the test split was only used for reporting.

## Important: these runs use stem stride 1

All runs here were made from branch `hyperparameter-tuning` (commit `65257bf`), where `ScratchResNet` had stem stride 1. The reported Experiment 9 model (`outputs/baseline/best.pth`, 53.39% val / 56.04% test) used stride 2 (see `docs/PROJECT_NOTES.md`, section 3). Consequences:

- The "Baseline" row is **not** a retrain of the same network as Experiment 9. It uses the same hyperparameters on the stride-1 variant, which keeps 2× larger feature maps (16×16 vs 8×8 in the last stage). That is why it differs from Experiment 9 (53.06% vs 53.39% val, 56.96% vs 56.04% test).
- Within this table the comparison is fair: all four runs share the stride-1 architecture, seed, data and recipe, and differ only in `max_lr` and `weight_decay`.
- `configs/hyperparameter_tuning.yaml` pins `stem_stride: 1` so the runs stay reproducible.

## What the numbers say

- Tuning helped, but only modestly. Optuna's setting beat the baseline setting by 0.89 points on validation and 0.74 on test.
- Grid and random search picked settings that did *worse* than the baseline over 100 epochs, although they had been the best within their own 10-epoch searches. The 10-epoch proxy only weakly predicts 100-epoch results. Optuna's pick also had the highest 10-epoch score (8.90%), but the gaps there are small (8.23–8.90%).
- The clearest difference between the settings is weight decay: Optuna's pick uses about 3× more (0.089 vs 0.03). This is consistent with the model overfitting: train accuracy reaches 70–80% while validation stays around 53%.
- Each 100-epoch run took about 60 minutes on one T4, so the four retrains cost about 4 GPU hours.
