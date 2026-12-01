# Transfer-learning results

See `comparison.csv` and each model's `evaluation_metrics.json`. Checkpoints are selected by validation accuracy; the held-out test split is evaluated only by the explicit evaluate command. The scratch baseline row contains only metrics recorded in its README; precision, recall, F1, predictions, and timing are unavailable for that run. Inference timing is end-to-end across DataLoader iteration, including preprocessing and device transfer.

`comparison_all_experiments.csv` is the end-of-training evaluation from the original Colab notebook and is superseded by the `evaluation_metrics.json` files. It is kept only as the record of the two stages not selected by validation accuracy. See `docs/report/transfer_results_verification.md`.
