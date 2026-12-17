# Member 5 integration run: summary

- When: 2026-12-16 23:41 UTC, colab, Tesla T4
- Code: https://github.com/TokaElsaayed/Deep-project.git `main` at `9144cae Report figures in the member sections, predict defaults to the final models, tests package, remove duplicate results folder (2026-12-17)`
- Session data folder (no Drive): /tmp/m5_data
- Checks: **78 PASS, 3 FAIL, 0 SKIP**

## Failed or skipped

| section | check | status | detail | log |
|---|---|---|---|---|
| setup | git lfs install | FAIL | exit code 1 | logs/02_setup_git_lfs_install.log |
| setup | git lfs pull | FAIL | exit code 1 | logs/04_setup_git_lfs_pull.log |
| report | Member 5's contribution line | FAIL | still the TODO placeholder: edit MEMBER5_CONTRIBUTION in section 0 |  |

## Every check

| section | check | status | detail | seconds | log |
|---|---|---|---|---|---|
| setup | session data folder | PASS | /tmp/m5_data | nan |  |
| setup | git lfs install | FAIL | exit code 1 | 0.0 | logs/02_setup_git_lfs_install.log |
| setup | clone main | PASS |  | 8.8 | logs/03_setup_clone_main.log |
| setup | git lfs pull | FAIL | exit code 1 | 0.0 | logs/04_setup_git_lfs_pull.log |
| setup | LFS file efficientnet_b3/feature_extraction | PASS | 44,566,819 bytes (expected 44,566,819) | nan |  |
| setup | LFS file efficientnet_b3/fine_tuning | PASS | 44,566,819 bytes (expected 44,566,819) | nan |  |
| setup | LFS file resnet50/feature_extraction | PASS | 95,987,759 bytes (expected 95,987,759) | nan |  |
| setup | LFS file resnet50/fine_tuning | PASS | 95,987,759 bytes (expected 95,987,759) | nan |  |
| setup | LFS file final/unet-l1-finetuned | PASS | 170,678,833 bytes (expected 170,678,833) | nan |  |
| setup | caption file outputs/captioning/final/best.pt | PASS | 17,244,343 bytes (expected 17,244,343) | nan |  |
| setup | encoder file outputs/baseline/best.pth | PASS | 45,158,795 bytes | nan |  |
| setup | pip install -r requirements.txt | PASS |  | 23.8 | logs/12_setup_pip_install_-r_requirements.txt.log |
| setup | java available (METEOR) | PASS |  | 0.3 | logs/13_setup_java_available_METEOR.log |
| setup | headless Chromium (playwright) | PASS |  | 50.3 | logs/14_setup_headless_Chromium_playwright.log |
| shared assets | SHA-256 outputs/baseline/best.pth | PASS | c9f97ff032a5cba2... | nan |  |
| shared assets | SHA-256 outputs/eda/splits.csv | PASS | f655f23974d4a0a4... | nan |  |
| shared assets | vocab.json fingerprint | PASS | b8c7177984ad | nan |  |
| shared assets | split sizes 5,092 / 899 / 5,794 | PASS | {'test': 5794, 'train': 5092, 'validation': 899} | nan |  |
| caption data | captions.csv + tokens (caption_prepare) | PASS |  | 70.1 | logs/19_caption_data_captions.csv_tokens_caption_prepare.log |
| caption data | features train + validation (scratch ResNet, 128 px) | PASS |  | 53.6 | logs/20_caption_data_features_train_validation_scratch_ResNet_128_px.log |
| tests | unit test suite | PASS | 250 tests; OK (skipped=2) | 98.2 | logs/21_tests_unit_test_suite.log |
| smoke: classification | predict (EfficientNet-B3, random weights) | PASS |  | 5.5 | logs/22_smoke_classification_predict_EfficientNet-B3_random_weights.log |
| smoke: classification | evaluate (scratch ResNet) | PASS |  | 8.0 | logs/23_smoke_classification_evaluate_scratch_ResNet.log |
| smoke: classification | evaluate (EfficientNet-B3) | PASS |  | 12.0 | logs/24_smoke_classification_evaluate_EfficientNet-B3.log |
| smoke: classification | train (scratch ResNet) | PASS |  | 9.5 | logs/25_smoke_classification_train_scratch_ResNet.log |
| smoke: classification | train (ResNet-50) | PASS |  | 15.9 | logs/26_smoke_classification_train_ResNet-50.log |
| smoke: colorization | predict (random weights) | PASS |  | 5.7 | logs/27_smoke_colorization_predict_random_weights.log |
| smoke: colorization | train (U-Net, fine-tuned encoder) | PASS |  | 20.8 | logs/28_smoke_colorization_train_U-Net_fine-tuned_encoder.log |
| smoke: colorization | evaluate (test pipeline, 2 batches) | PASS |  | 12.2 | logs/29_smoke_colorization_evaluate_test_pipeline_2_batches.log |
| smoke: caption | train (LSTM, 3 batches) | PASS |  | 12.1 | logs/30_smoke_caption_train_LSTM_3_batches.log |
| final models | classification | PASS | 44.6 MB, sha256 95a46b1ce696 | nan |  |
| final models | colorization | PASS | 170.7 MB, sha256 fa3d24563e6f | nan |  |
| final models | caption | PASS | 17.2 MB, sha256 883d3f155dc7 | nan |  |
| demo | pick validation photos (seed 42) | PASS | Pelagic_Cormorant_0083_23557, Black_Tern_0020_144163, Myrtle_Warbler_0037_166690 | nan |  |
| demo | classification val_Black_Tern_0020_144163.jpg | PASS |  | 5.2 | logs/35_demo_classification_val_Black_Tern_0020_144163.jpg.log |
| demo | colorization val_Black_Tern_0020_144163.jpg | PASS |  | 6.5 | logs/36_demo_colorization_val_Black_Tern_0020_144163.jpg.log |
| demo | caption val_Black_Tern_0020_144163.jpg | PASS |  | 6.9 | logs/37_demo_caption_val_Black_Tern_0020_144163.jpg.log |
| demo | classification val_Myrtle_Warbler_0037_166690.jpg | PASS |  | 5.6 | logs/38_demo_classification_val_Myrtle_Warbler_0037_166690.jpg.log |
| demo | colorization val_Myrtle_Warbler_0037_166690.jpg | PASS |  | 5.9 | logs/39_demo_colorization_val_Myrtle_Warbler_0037_166690.jpg.log |
| demo | caption val_Myrtle_Warbler_0037_166690.jpg | PASS |  | 7.5 | logs/40_demo_caption_val_Myrtle_Warbler_0037_166690.jpg.log |
| demo | classification val_Pelagic_Cormorant_0083_23557.jpg | PASS |  | 5.2 | logs/41_demo_classification_val_Pelagic_Cormorant_0083_23557.jpg.log |
| demo | colorization val_Pelagic_Cormorant_0083_23557.jpg | PASS |  | 6.7 | logs/42_demo_colorization_val_Pelagic_Cormorant_0083_23557.jpg.log |
| demo | caption val_Pelagic_Cormorant_0083_23557.jpg | PASS |  | 6.6 | logs/43_demo_caption_val_Pelagic_Cormorant_0083_23557.jpg.log |
| demo | demo figure | PASS | demo/demo_grid.png | nan |  |
| numbers trace | colorization final, test PSNR (dB) | PASS | README 23.92 vs file 23.916 | nan |  |
| numbers trace | colorization final, test SSIM | PASS | README 0.9236 vs file 0.92362 | nan |  |
| numbers trace | colorization final, colorfulness | PASS | README 19.3 vs file 19.264 | nan |  |
| numbers trace | real photos, colorfulness | PASS | README 37.9 vs file 37.89 | nan |  |
| numbers trace | gray image, test PSNR (dB) | PASS | README 22.68 vs file 22.683 | nan |  |
| numbers trace | gray image, test SSIM | PASS | README 0.9238 vs file 0.92384 | nan |  |
| numbers trace | Zhang SIGGRAPH17, test PSNR (dB) | PASS | README 23.73 vs file 23.727 | nan |  |
| numbers trace | Zhang SIGGRAPH17, test SSIM | PASS | README 0.9248 vs file 0.92477 | nan |  |
| numbers trace | caption final, test BLEU-4 | PASS | README 0.669 vs file 0.66906 | nan |  |
| numbers trace | caption final, test CIDEr | PASS | README 0.775 vs file 0.77545 | nan |  |
| numbers trace | caption final, distinct captions (%) | PASS | README 1.9 vs file 1.8813 | nan |  |
| numbers trace | constant caption, test BLEU-4 | PASS | README 0.576 vs file 0.5756 | nan |  |
| numbers trace | constant caption, test CIDEr | PASS | README 0.405 vs file 0.4049 | nan |  |
| numbers trace | BLIP zero-shot, test BLEU-4 | PASS | README 0.075 vs file 0.0747 | nan |  |
| numbers trace | BLIP zero-shot, test CIDEr | PASS | README 0.034 vs file 0.0342 | nan |  |
| numbers trace | EfficientNet-B3, test accuracy (%) | PASS | README 70.31 vs file 70.314 | nan |  |
| reproduce | scratch ResNet test run | PASS |  | 43.5 | logs/61_reproduce_scratch_ResNet_test_run.log |
| reproduce | encoder 56.04% +/- 0.1 points | PASS | 56.0407% | nan |  |
| reproduce | caption validation run | PASS |  | 35.1 | logs/63_reproduce_caption_validation_run.log |
| reproduce | caption validation bleu4 (+/- 0.002) | PASS | committed 0.6571, now 0.6571 | nan |  |
| reproduce | caption validation cider (+/- 0.002) | PASS | committed 0.7342, now 0.7342 | nan |  |
| reproduce | caption validation meteor (+/- 0.002) | PASS | committed 0.3860, now 0.3860 | nan |  |
| reproduce | caption validation unique_ratio (+/- 0.002) | PASS | committed 0.0723, now 0.0723 | nan |  |
| tracking | backfill Milestone 1 runs | PASS |  | 14.0 | logs/68_tracking_backfill_Milestone_1_runs.log |
| tracking | backfill Milestone 2 run tables | PASS | cub200-colorization: 10 runs, cub200-captioning: 18 runs | nan |  |
| tracking | export committed_results | PASS | 38 runs | nan |  |
| tracking | export live_caption_validation_check | PASS | 1 runs | nan |  |
| tracking | experiment cub200-classification | PASS | 10 runs | nan |  |
| tracking | experiment cub200-colorization | PASS | 10 runs | nan |  |
| tracking | experiment cub200-captioning | PASS | 19 runs | nan |  |
| browser | mlflow screenshots committed_results | PASS |  | 200.9 | logs/75_browser_mlflow_screenshots_committed_results.log |
| browser | mlflow screenshots live_caption_validation_check | PASS |  | 22.0 | logs/76_browser_mlflow_screenshots_live_caption_validation_check.log |
| report | combined Markdown | PASS | TeamXX_Milestones1-2_report.md, 89,322 characters | nan |  |
| report | Member 5's contribution line | FAIL | still the TODO placeholder: edit MEMBER5_CONTRIBUTION in section 0 | nan |  |
| report | HTML | PASS | TeamXX_Milestones1-2_report.html | nan |  |
| browser | report PDF | PASS |  | 7.0 | logs/80_browser_report_PDF.log |
| report | PDF | PASS | 29.9 MB | nan |  |

## Still to do by hand

- Read the combined report (report/*.pdf or .html) from start to end; verify every citation (team plan, section 7).
- Replace MEMBER5_CONTRIBUTION (section 0) with your own line if it still says TODO, and run sections 13-15 again.
- Record the demo video: demo/demo_commands.sh has the exact commands, demo/demo_grid.png the expected output.
- Build the submission TeamXX.zip as the course asks (this zip is the results of the checks, not the submission).

## What is in this folder

| Path | Contents |
|---|---|
| `SUMMARY.md`, `checks.csv` | this summary; every check as a table |
| `logs/` | the full output of every command, numbered in run order |
| `reproducibility/` | environment, pip freeze, shared-asset fingerprints, numbers check, encoder test run |
| `final_models_manifest.json` | path, size and SHA-256 of the 3 final checkpoints |
| `demo/` | demo photos, outputs, `demo_grid.png`, `demo_results.json`, `demo_commands.sh` |
| `tracking/` | the MLflow stores of this run, one CSV per experiment, `experiments.csv`, screenshots, the committed result tables |
| `report/` | the final combined report, `CSE485-CSE488_Deep_Learning_Report.pdf` (from the later run at `f18db71`; this summary's checks are from the run before it) |
