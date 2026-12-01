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
| CLIP zero-shot | no training on CUB | 224 px | *pending: run `python -m src.evaluation.benchmark`* | |
| CLIP linear probe | frozen CLIP + logistic regression (C chosen on validation) | 224 px | *pending* | |

¹ From the float32 re-evaluation in `outputs/scratch_resnet_visualizations/evaluation_summary.json`, which gives 56.02% accuracy. The reported 56.04% used mixed precision; the difference is 1 image.

The CLIP rows are measured on **our** splits (`outputs/eda/splits.csv`) with the same protocol as our models: train on the 5,092 training images, choose settings on the 899 validation images, and score the test set once. When the run is done, copy the two accuracies from `outputs/benchmark/clip_clip-vit-base-patch16.json` into this table.

## 3. Why we are 14–21 points below the published fine-grained results

The most direct comparison is ResNet-50: the published fine-tuned baseline reaches **84.5%**, while our ResNet-50 reaches **66.29%**. That is the same backbone and the same test images. The gap comes from the training setup, not the architecture:

1. **Input resolution: 448 px vs our 224 px.** Fine-grained species often differ in small details, such as bill shape, eye rings and wing bars. At 224 px those details cover about a quarter as many pixels. All four published methods use 448 px.
2. **How much of the network is trained.** Published baselines fine-tune *all* layers. We fine-tuned only the last stage (`layer4`), at a backbone learning rate of 1e-5. Early stopping chose epoch 2 of 9: validation accuracy stopped improving almost immediately, a sign that this partial fine-tuning saturates fast on 5,092 images.
3. **Less training data.** Published results train on all 5,994 official training images. We held out 899 of them for validation, so our models saw 15% fewer images (about 25 instead of 30 per class).
4. **Methods built for fine-grained recognition.** NTS-Net learns where the informative parts are and classifies crops of them. TransFG selects discriminative image patches and starts from a model pretrained on ImageNet-21k (14 M images), not ImageNet-1k. Our models are standard classifiers.

Points 1–3 also explain the order of our own models (EfficientNet-B3 > ResNet-50 > scratch): more pretraining and higher resolution help most. The scratch model saw no pretraining data at all and uses 128 px inputs.

**Expected position of CLIP.** CLIP's zero-shot accuracy depends only on the class names; CUB was never used to train it. A linear probe on CLIP features uses our training set like our models do. It tests whether a model pretrained on hundreds of millions of image-text pairs gives better frozen features than ImageNet. This section will be completed with the measured numbers, with no expectation written in advance.
