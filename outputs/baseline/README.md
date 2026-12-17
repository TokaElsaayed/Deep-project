# Person 1 — Scratch-Trained CNN Baseline

## Objective
Train a convolutional neural network from random initialization to classify 200 bird species. This experiment is the improved scratch-trained baseline; it does not use pretrained weights.

## Dataset
- Training images: 5,092
- Validation images: 899
- Test images: 5,794
- Classes: 200
- Input resolution: 128 × 128 RGB
- Random seed: 42

## Architecture
- Convolutional stem: 3×3 convolution, 64 output channels, **stride 2** (a 128×128 input reaches the last stage as an 8×8 map)
- Four residual stages with widths 64, 128, 256, and 512
- Two residual blocks per stage
- Adaptive average pooling
- Dropout: 0.3
- Linear classifier: 512 → 200 classes
- Weights initialized from scratch

## Training Configuration
- Epochs: 100
- Optimizer: AdamW
- Maximum learning rate: 0.002
- Weight decay: 0.03
- Learning-rate scheduler: OneCycleLR
- Loss: Cross-entropy with label smoothing (0.1)
- Augmentation: RandomResizedCrop, horizontal flip, ColorJitter, RandomErasing, and CutMix
- Mixed precision when CUDA is available
- Best checkpoint selected using validation accuracy

## Results
- Best validation accuracy: 53.39% (epoch 91)
- Standard test accuracy: 56.04%
- Test accuracy with horizontal-flip test-time augmentation (TTA): 56.56%

TTA averages predictions from the original and horizontally flipped versions of each test image. It is reported separately from standard test accuracy.

Verification (2026-12-01): `scripts/diagnose_scratch_eval.py --split test` reproduced the standard test accuracy exactly (3,247 / 5,794 = 56.04%) with a stride-2 stem. An earlier evaluation that reported 22.6% loaded this checkpoint into a stride-1 model; see `docs/PROJECT_NOTES.md`, section 3.

## Artifacts
- `best.pth`: best model checkpoint
- `history.csv`: training and validation metrics by epoch
- `loss_curves.png`: loss plot
- `accuracy_curves.png`: accuracy plot
- `training_curves.png`: curves of the earlier basic CNN, not of Experiment 9 (see `README_basic_cnn.md`)

## Notes
The first scratch model, a 3-layer basic CNN (10.01% test accuracy), is documented in `README_basic_cnn.md` as a superseded experiment, including why it failed. The results in this README describe Experiment 9.

The test set should be used for final evaluation, not for selecting hyperparameters.

## Reproducing this run

```bash
python src/training/train_scratch_resnet.py --mode train --epochs 100
python src/training/train_scratch_resnet.py --mode evaluate --checkpoint outputs/baseline_reproduced/best.pth --output-dir outputs/baseline_reproduced
```

The defaults match the configuration above (stem stride 2, max_lr 0.002, weight decay 0.03, seed 42). Training writes to `outputs/baseline_reproduced/` so this recorded run is never overwritten. It keeps the checkpoint with the highest validation accuracy and does not load the test set; `--mode evaluate` then evaluates that checkpoint on the test set once. For tuned settings of this model, see `outputs/hyperparameter_tuning/README.md`.

