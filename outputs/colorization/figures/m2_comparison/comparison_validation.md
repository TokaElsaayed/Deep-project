| run | split | psnr | ssim | mae | mae_255 | colorfulness_pred | colorfulness_gt | n_images | notes |
|---|---|---|---|---|---|---|---|---|---|
| grayscale_baseline | validation | 22.6746 | 0.9255 | 0.0586 | 14.9462 | 0.0031 | 38.027 | 899 | ab = 0; lower bound (Member 1) |
| colorization/m2/unet-l1-finetuned | validation | 24.0586 | 0.9257 | 0.0477 | 12.1638 | 18.8334 | 38.027 | 899 | scratch_resnet, fine-tuned, l1; best epoch 25 of 30; tag experiment |
| colorization/m2/unet-l1-frozen | validation | 23.9296 | 0.9241 | 0.0482 | 12.2972 | 19.5415 | 38.027 | 899 | scratch_resnet, frozen, l1; best epoch 28 of 30; tag baseline |
| colorization/m2/unet-l1-perceptual-frozen | validation | 24.1214 | 0.9304 | 0.0477 | 12.1716 | 16.8566 | 38.027 | 899 | scratch_resnet, frozen, l1_perceptual (w=0.3); best epoch 28 of 30; tag experiment |
| colorization/m2/unet-l1-resnet50-frozen | validation | 24.4679 | 0.9273 | 0.0447 | 11.4044 | 21.2796 | 38.027 | 899 | resnet50, frozen, l1; best epoch 19 of 30; tag experiment |
