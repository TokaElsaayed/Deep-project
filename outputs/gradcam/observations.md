# Grad-CAM observations

**Models.** Scratch ResNet (Experiment 9, 56.04% test), EfficientNet-B3 with a frozen backbone (70.31%), and ResNet-50 fine-tuned (66.29%).

**Reproduce:**

```bash
python -m src.visualization.gradcam_report --config configs/gradcam.yaml
```

Run on Colab (T4) on 2026-12-01. The implementation is in `src/visualization/gradcam.py` and the tests are in `tests/test_gradcam*.py`.

## How these figures were made

- **Grad-CAM target.** Grad-CAM explains one class score using the last convolutional stage of each network:
  - scratch `layers[-1]`: 8×8 map at 128 px
  - EfficientNet-B3 `features[-1]`: 10×10 at 300 px
  - ResNet-50 `layer4`: 7×7 at 224 px

  Each map is upsampled to the input size and scaled so its maximum is 1.
- **Example selection.** The 38 images were drawn at random (seed 42) from the saved test predictions, within fixed groups: correct/wrong per model, which models got the image right, and the reference model's most-confused class pairs. `selection.csv` lists every candidate and the reason it was used or skipped.
- **Live check.** Before any image was explained, it was re-predicted with the loaded checkpoint and the evaluation preprocessing. All 112 candidates matched the saved predictions for all three models, with 0 mismatches (`summary.json`). The heatmaps therefore explain the same models that produced the reported test accuracies.
- **How to read a map.** Red means that region of the last feature map pushes the score of the named class up most. Blue means little or no positive contribution. For wrong predictions, the per-model figures show two maps: one for the predicted class ("why this answer") and one for the true class ("where was the evidence for the right answer").

## Observations

### 1. Each model has a recognisable "style" of map

| Model | Typical map | Examples |
|---|---|---|
| Scratch ResNet | One broad, smooth blob, usually over the bird's body | Cedar Waxwing, Yellow-headed Blackbird and Bewick Wren: the whole body is covered and no single part stands out. |
| ResNet-50 (fine-tuned) | One or two small, compact spots on a body part | Song Sparrow: the streaked breast. Gadwall: the flank. In the side-by-side figure, Caspian Tern: the bill tip; Arctic Tern: the legs; Least Tern: the tail tip. |
| EfficientNet-B3 (frozen) | Scattered; often large areas of background in addition to the bird | Red-cockaded Woodpecker (97%): the strongest response is on the tree bark next to the bird. Tropical Kingbird (99%): the yellow breast plus a wide area of sky. Blue Jay (92%) is a counter-example, focused on the wing and body. |

The resolution of the map partly explains the difference in sharpness: 8×8, 10×10 and 7×7 cells. The shape differs too, though. ResNet-50's spots are smaller than the scratch model's blobs even though its map is coarser. A plausible explanation is that fine-tuning `layer4` on CUB made its last-stage features respond to bird *parts*. The scratch model's features were learned from only 5,092 images and respond to "bird-like region" as a whole.

### 2. The frozen EfficientNet-B3 uses context much more than the fine-tuned ResNet-50, yet is more accurate

In 3 of the 8 per-model examples (Red-cockaded Woodpecker, Ruby-throated Hummingbird, Yellow-bellied Flycatcher), EfficientNet-B3's strongest evidence lies mostly *outside* the bird, as does the true-class map of the Yellow Warbler. In the woodpecker case the prediction is correct and very confident. Its backbone was never trained on CUB: it provides fixed ImageNet features, which also encode scene content such as bark, water, sand and foliage. The linear classifier on top can use any of them. In CUB, habitat really does correlate with species (woodpeckers on trunks, terns on beaches), so this context is a genuine signal, and it is one reason a frozen ImageNet model does well here.

This connects to the FE-vs-FT result. Fine-tuning ResNet-50 moved its evidence onto the bird, but ResNet-50 is still 4 points behind EfficientNet-B3. **A map that "looks at the bird" is not the same as a more accurate model.** The difference in backbone quality (EfficientNet-B3 is the stronger ImageNet model and uses 300 px inputs) matters more than where the evidence lies. Using context is also a risk: it is a shortcut that would fail for a bird photographed in an unusual setting.

### 3. Two kinds of error

**(a) Right place, features not discriminative enough.** The maps for the predicted and the true class cover the same region, and the two species really do look alike there:
- ResNet-50, Louisiana Waterthrush → Brown Thrasher: both maps sit on the same spot of the streaked body.
- EfficientNet-B3, Anna's Hummingbird → Ruby-throated Hummingbird (10 test errors): both maps sit on the throat. Both species have a red gorget. The correctly classified Ruby-throated example is also explained by its throat.
- EfficientNet-B3, Common Tern → Arctic Tern (10 errors): the predicted-class map is on the head and bill. These two terns share a black cap and red bill and are hard to separate even for experienced birders.
- Scratch ResNet, Vesper Sparrow → Cactus Wren: both maps are on the streaky brown body.

**(b) Evidence for the wrong class comes from the background.** The predicted-class map lies off the bird, while the true-class map sits on the bird:
- Scratch ResNet, Horned Puffin → Pied-billed Grebe: the evidence for the grebe is the open water to the right. The true-class map is on the puffin's head, but with 0% probability.
- Scratch ResNet, California Gull → Western Grebe: water and reflection again, while the true-class map is on the gull's head. Water alone pushes this model towards a water-bird class.
- EfficientNet-B3, Elegant Tern → Caspian Tern (11 errors, the most frequent confusion): the Caspian evidence is the sandy beach around the bird. The *true-class* map points at the orange bill, which is the feature that separates the two species. On the correct Caspian example, the map is on its red bill. So the model has learned the right cue, but on this image the beach context outweighed it.
- ResNet-50, Fox Sparrow → Sage Thrasher and White-necked Raven → Horned Puffin: the predicted-class evidence is a patch of plain background, while the true-class map is on the bird.

Type (a) errors would need finer features or higher resolution. Type (b) errors are context shortcuts, which stronger augmentation or object-centred crops could reduce.

### 4. Scratch-only correct cases

In the two images only the scratch model got right (Cardinal, Elegant Tern), its map covers the bird as a whole. Both transfer models chose a related species: Summer Tanager for the red Cardinal, Forster's Tern for the Elegant Tern. EfficientNet-B3's Cardinal map is on the black face and red head, which is a sensible region, but it chose the other red bird. These are isolated examples: on the full test set, EfficientNet-B3 is right on 1,353 images the scratch model gets wrong, and the scratch model on only 525 images EfficientNet-B3 gets wrong.

## Limitations

- **The sample is small.** These are 38 images, so the observations are qualitative. Statements like "EfficientNet-B3 uses context more" describe these examples. They are not a measured rate over the test set. A quantitative check would measure the share of each map that falls inside the bird's bounding box (CUB provides boxes), which is not done here.
- **Each map is scaled to its own maximum.** A map for a class at 0–2% probability looks as "hot" as one at 97%, so the probability in each title must be read together with the colours.
- **Grad-CAM shows correlation, not causation.** It shows which last-stage regions raise the class score under a linear approximation. It does not prove the model would change its answer if that region were removed, and it inherits the coarse resolution of the last stage.
