| run | psnr | ssim | mae | mae_255 | colorfulness_pred | colorfulness_gt | n_images | input_size | trained_on | params | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| grayscale_baseline | 22.6835 | 0.9238 | 0.0582 | 14.834 | 0.003 | 37.8899 | 5790 | 128 | - | 0 | ab = 0; lower bound (Member 1) |
| unet-l1-finetuned | 23.9156 | 0.9236 | 0.0478 | 12.1827 | 19.264 | 37.8899 | 5790 | 128 | CUB train split (5,088 images) | 14208770 | best epoch 25 on validation; /kaggle/working/final/best.pt |
| zhang-eccv16 | 22.0012 | 0.9152 | 0.0581 | 14.8241 | 38.1156 | 37.8899 | 5790 | 128 upsampled to 256 | ImageNet (1.3M images) | 32236011 | pretrained weights from https://github.com/richzhang/colorization (ECCV16 / SIGGRAPH17) |
| zhang-siggraph17 | 23.7269 | 0.9248 | 0.0482 | 12.2815 | 27.53 | 37.8899 | 5790 | 128 upsampled to 256 | ImageNet (1.3M images) | 34187027 | pretrained weights from https://github.com/richzhang/colorization (ECCV16 / SIGGRAPH17) |
