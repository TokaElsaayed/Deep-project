# Benchmarking: our models against published CUB-200-2011 results

## 1. Published results

All rows report top-1 accuracy on the official CUB-200-2011 test split (5,794 images, the same images as our test set). They use no bounding boxes or part annotations at test time.

| Method | Backbone / input | Test accuracy | Source | Status |
|---|---|---:|---|---|
| Bilinear CNN [D, M], fine-tuned | VGG-16 + VGG-M, 448 px | 84.1% | Lin, RoyChowdhury & Maji, *Bilinear CNN Models for Fine-grained Visual Recognition*, ICCV 2015 ([arXiv:1504.07889](https://arxiv.org/abs/1504.07889), later versions; v1 reports lower numbers for other configurations) | verified |
| ResNet-50, fine-tuned (baseline) | ResNet-50, 448 px | 84.5% | reported as the baseline in Yang et al., ECCV 2018, Table 2 ([arXiv:1809.00287](https://arxiv.org/abs/1809.00287)) | verified |
| NTS-Net (K = 4) | ResNet-50, 448 px, learned part crops | 87.5% | Yang et al., *Learning to Navigate for Fine-grained Classification*, ECCV 2018, Table 2 | verified |
| TransFG | ViT-B/16 pretrained on ImageNet-21k, 448 px | 91.7% | He et al., *TransFG: A Transformer Architecture for Fine-grained Recognition*, AAAI 2022 ([arXiv:2103.07976](https://arxiv.org/abs/2103.07976)) | verified |
| CLIP zero-shot | ViT-B/16 | about 50–55% | Values differ between papers depending on prompts and class-name handling. Check the CUB column of Menon & Vondrick, *Visual Classification via Description from Large Language Models*, ICLR 2023 ([arXiv:2210.07183](https://arxiv.org/abs/2210.07183)) | **TO VERIFY** |

"Verified" means the number was checked against the paper text (or, for the ResNet-50 baseline, against the paper that reports it) on 2026-12-01. "TO VERIFY" means no single number could be confirmed. Do not quote it as exact.

## 2. Our results on the same test images

| Model | Training | Input | Test accuracy | Macro F1 |
|---|---|---|---:|---:|
| Basic CNN (superseded) | from scratch | 224 px | 10.01% | – |
| Scratch ResNet (Experiment 9) | from scratch | 128 px | 56.04% (56.56% with flip TTA) | 55.80%¹ |
| ResNet-50 | ImageNet, last stage fine-tuned | 224 px | 66.29% | 66.23% |
| EfficientNet-B3 | ImageNet, frozen backbone + linear head | 300 px | **70.31%** | **70.33%** |
| CLIP ViT-B/16, zero-shot | no training on CUB, class names only | 224 px | 55.32% | 53.47% |
| CLIP ViT-B/16, linear probe | frozen CLIP + logistic regression, C = 30 chosen on validation (80.53%) | 224 px | **80.32%** | **80.39%** |

¹ From the float32 re-evaluation in `outputs/scratch_resnet_visualizations/evaluation_summary.json`, which gives 56.02% accuracy. The reported 56.04% used mixed precision; the difference is 1 image.

The CLIP rows are measured on **our** splits (`outputs/eda/splits.csv`) with the same protocol as our models: train on the 5,092 training images, choose settings on the 899 validation images, and score the test set once.

- **Run:** `python -m src.evaluation.benchmark` on a Colab T4, 2026-12-01. Encoding all 11,785 images took 2 minutes.
- **Results:** `outputs/benchmark/clip_clip-vit-base-patch16.json`, with test predictions in the CSV next to it.
- **Tracking:** logged to MLflow as run `clip_clip-vit-base-patch16`.

Validation accuracy of the linear probe for each regularization strength C:

| C | 0.1 | 0.3 | 1 | 3 | 10 | **30** | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Val acc | 56.5% | 66.2% | 70.0% | 77.8% | 79.9% | **80.5%** | 80.0% |

The selected C lies inside the grid, not at its edge, so a wider grid would not obviously help.

## 3. Why we are 14–21 points below the published fine-grained results

The most direct comparison is ResNet-50: the published fine-tuned baseline reaches **84.5%**, while our ResNet-50 reaches **66.29%**. That is the same backbone and the same test images. The gap comes from the training setup, not the architecture:

1. **Input resolution: 448 px vs our 224 px.** Fine-grained species often differ in small details, such as bill shape, eye rings and wing bars. At 224 px those details cover about a quarter as many pixels. All four published methods use 448 px.
2. **How much of the network is trained.** Published baselines fine-tune *all* layers. We fine-tuned only the last stage (`layer4`), at a backbone learning rate of 1e-5. Early stopping chose epoch 2 of 9: validation accuracy stopped improving almost immediately, a sign that this partial fine-tuning saturates fast on 5,092 images.
3. **Less training data.** Published results train on all 5,994 official training images. We held out 899 of them for validation, so our models saw 15% fewer images (about 25 instead of 30 per class).
4. **Methods built for fine-grained recognition.** NTS-Net learns where the informative parts are and classifies crops of them. TransFG selects discriminative image patches and starts from a model pretrained on ImageNet-21k (14 M images), not ImageNet-1k. Our models are standard classifiers.

Points 1–3 also explain the order of our own models (EfficientNet-B3 > ResNet-50 > scratch): more pretraining and higher resolution help most. The scratch model saw no pretraining data at all and uses 128 px inputs.

## 4. What the CLIP results show

- **Zero-shot (55.32%).** With no bird training data at all, CLIP matches our scratch ResNet (56.04%), which was trained for 100 epochs on 5,092 labelled images. It works only from the class *names*, so it is weakest on large groups of similar species whose names carry little visual information:
- vireos: 23% over 7 species
- sparrows: 33% over 21 species
- gulls: 36%
- flycatchers: 41%

It does best on distinctive groups: buntings 87%, grosbeaks 82%. (These figures are per-group accuracies, computed from `clip_clip-vit-base-patch16_test_predictions.csv` by the last word of the class name.) Our value is consistent with the 50–55% range reported in the literature.
- **Linear probe (80.32%).** A single logistic-regression layer on frozen CLIP features beats **all** our models, including the final EfficientNet-B3 (70.31%) by 10 points. The two set-ups are almost the same: a frozen pretrained backbone plus a linear classifier, trained on the same 5,092 images and selected on the same validation set. The input is even smaller (224 vs 300 px). The difference is the **pretraining data**: CLIP's image encoder was trained on hundreds of millions of image-text pairs, whose captions often name the exact species. ImageNet-1k contains only about 60 bird classes among 1,000. Even this probe stays weakest on terns (62%), flycatchers (63%) and gulls (64%). These are the same look-alike groups that dominate EfficientNet-B3's most-confused pairs in the Grad-CAM analysis.
- **Takeaway.** For a small fine-grained dataset, the quality of the frozen features matters more than anything we tuned. This supports the conclusion of the FE-vs-FT analysis (`milestone1_report.md`, section 5), and it is the strongest candidate backbone for the captioning milestone, which needs image-language features anyway.
- **Not used as our final model.** The CLIP probe serves as a benchmark: an external pretrained model evaluated with our protocol. The milestone's final model is chosen among the models we trained (EfficientNet-B3). It is still below the published fine-grained methods (84–92%), which use 448 px inputs and full fine-tuning.
