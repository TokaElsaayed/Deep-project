# Basic CNN: first scratch baseline (superseded)

**Status:** an early experiment that did not work well, kept on purpose to show where the scratch model started. It was replaced by the scratch ResNet (Experiment 9, `README.md` in this folder): **10.01% → 56.04% test accuracy** on the same split.

## Objective
Build a CNN from scratch to classify 200 bird species.

## Dataset
- Training images: 5,092
- Validation images: 899
- Test images: 5,794
- Classes: 200
- Input: RGB images, 224 x 224 pixels
- Training: light data augmentation
- Validation/test: deterministic preprocessing
- Random seed: 42

## Architecture
1. Conv2D 3 -> 32, 3x3 kernel, ReLU, max pooling
2. Conv2D 32 -> 64, 3x3 kernel, ReLU, max pooling
3. Conv2D 64 -> 128, 3x3 kernel, ReLU, max pooling
4. Adaptive average pooling to 1x1
5. Linear classifier 128 -> 200

Trainable parameters: 119,048.
Weights initialized from scratch; no pretrained model used.

## Training configuration
- Optimizer: Adam
- Learning rate: 0.001 (constant, no schedule)
- Loss: Cross-entropy
- Batch size: 32
- Total epochs recorded: 30
- Model selection: highest validation accuracy
- Seed: 42

## Recorded results
- Best validation accuracy: 10.01%
- Test accuracy: 10.01%
- Test loss: 4.9442
- Test images evaluated: 5,794

Chance level for 200 classes is 0.5%, so the model did learn something, but far too little.

**Note on the identical 10.01%.** Validation and test are different sets, so identical values look suspicious. They are, however, arithmetically possible: 90/899 = 10.011% and 580/5,794 = 10.010%. Only the printed numbers survive (no log file, predictions or checkpoint), so the test value cannot be re-checked. The validation value is consistent with the curve below, which ends at about 10% at epoch 30.

## Why it failed

The training curves (`training_curves.png`) show the model was **underfitting**: training accuracy reached only about 17% after 30 epochs, and validation accuracy was still rising when training stopped. The model was too weak for the task, and it was not trained long enough. The causes, and what Experiment 9 changed for each:

| Cause | Basic CNN | Scratch ResNet (Experiment 9) |
|---|---|---|
| **Too little capacity.** 200 visually similar bird species need many distinct features. | 3 conv layers, 119,048 parameters, 128 features before the classifier | 17 conv layers in 4 residual stages, about 11.3 M parameters, 512 features |
| **Too small a receptive field.** Each final feature sees only about 22 × 22 pixels of the 224 × 224 image (three 3×3 convs and three 2×2 poolings), so it cannot see a whole bird or relate parts such as head, wing and tail. Global average pooling then just averages these local features. | ~22 px of 224 px | Covers the whole 128 px input by the last stage |
| **No normalization or skip connections.** Deeper versions of this plain network would be hard to train. | None | BatchNorm after every conv; residual (skip) connections |
| **Short, unscheduled training.** | 30 epochs, constant learning rate, stopped while validation was still improving | 100 epochs, AdamW with OneCycle learning-rate schedule |
| **Weak regularization.** Once the model is large enough to fit, 5,092 training images are few for 200 classes. | Light augmentation only | RandomResizedCrop, ColorJitter, RandomErasing, CutMix, label smoothing 0.1, dropout 0.3, weight decay 0.03 |

The validation loss also rose after about epoch 20, while validation accuracy kept creeping up. The model became more confident on the images it got wrong, an early sign of overfitting. That is why Experiment 9 added stronger regularization at the same time as more capacity.

## Artifacts
- Training curves: `outputs/baseline/training_curves.png`. The graph was recreated from metrics printed in the original notebook.
- The model and training code (`src/models/baseline_cnn.py`, `src/training/train_baseline.py`) were removed from the working tree in commit `4b952ec`. They are still in git history at commit `eb8c0c2`:

  ```bash
  git show eb8c0c2:src/models/baseline_cnn.py
  git show eb8c0c2:src/training/train_baseline.py
  ```

- No checkpoint was saved.
