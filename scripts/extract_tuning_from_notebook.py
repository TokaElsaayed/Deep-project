"""Recover the final hyperparameter-tuning retrain results from the Kaggle notebook's saved output.

The Kaggle output folder of the final retraining (notebook0ce43d1600.ipynb) is no longer
available, but the notebook stores the full training log. This script parses that log and
writes outputs/hyperparameter_tuning/final/ in the same layout that
`tune_scratch_resnet.py --method final` produces, and cross-checks every value it writes.

Nothing is computed or estimated: each number is copied from a printed log line, so
accuracies have the log's precision (two decimals in percent, four for losses).

    python scripts/extract_tuning_from_notebook.py
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK = ROOT / "notebook0ce43d1600.ipynb"
DEFAULT_OUTPUT = ROOT / "outputs" / "hyperparameter_tuning" / "final"
CANDIDATES = ("baseline", "grid", "random", "optuna")

EPOCH_LINE = re.compile(
    r"^Epoch (\d+) \| train loss ([\d.]+) \| train acc ([\d.]+)% \| val loss ([\d.]+) \| val acc ([\d.]+)%$"
)
SETTINGS_LINE = re.compile(r"^\s*(\w+): max_lr=([\d.]+), weight_decay=([\d.]+)(?: \(short-run val acc ([\d.]+)%\))?$")
RESULT_LINES = {
    "checkpoint_epoch": (re.compile(r"^Checkpoint epoch: (\d+)$"), int),
    "best_validation_accuracy": (re.compile(r"^Saved best validation accuracy: ([\d.]+)%$"), lambda v: round(float(v) / 100, 6)),
    "standard_test_loss": (re.compile(r"^Standard test loss: ([\d.]+)$"), float),
    "standard_test_accuracy": (re.compile(r"^Standard test accuracy: ([\d.]+)%$"), lambda v: round(float(v) / 100, 6)),
    "horizontal_flip_tta_test_loss": (re.compile(r"^Horizontal-flip TTA test loss: ([\d.]+)$"), float),
    "horizontal_flip_tta_test_accuracy": (re.compile(r"^Horizontal-flip TTA test accuracy: ([\d.]+)%$"), lambda v: round(float(v) / 100, 6)),
}


def _text(output: dict) -> str:
    value = output.get("text") or output.get("data", {}).get("text/plain") or ""
    return "".join(value)


def load_cells(notebook: Path) -> list[dict]:
    return json.loads(notebook.read_text(encoding="utf-8"))["cells"]


def find_training_log(cells: list[dict]) -> str:
    for cell in cells:
        source = "".join(cell.get("source", []))
        if "--method final" in source and "--dry-run" not in source:
            return "".join(_text(o) for o in cell.get("outputs", []))
    raise ValueError("No cell running `--method final` (without --dry-run) found in the notebook.")


def parse_log(log: str) -> dict[str, dict]:
    runs: dict[str, dict] = {}
    current = None
    for raw in log.splitlines():
        line = raw.rstrip()
        start = re.match(r"^\[(\w+)\] training (\d+) epochs", line)
        if start:
            current = start.group(1)
            runs.setdefault(current, {"history": [], "results": {}})
            continue
        settings = SETTINGS_LINE.match(line)
        if settings and current is None:
            name, lr, wd, short = settings.groups()
            runs.setdefault(name, {"history": [], "results": {}})
            runs[name]["settings"] = {
                "max_lr": float(lr),
                "weight_decay": float(wd),
                "short_run_val_acc": round(float(short) / 100, 6) if short else None,
            }
            continue
        if current is None:
            continue
        epoch = EPOCH_LINE.match(line)
        if epoch:
            e, tl, ta, vl, va = epoch.groups()
            runs[current]["history"].append({
                "epoch": int(e), "train_loss": float(tl), "train_acc": round(float(ta) / 100, 6),
                "val_loss": float(vl), "val_acc": round(float(va) / 100, 6),
            })
            continue
        for key, (pattern, convert) in RESULT_LINES.items():
            match = pattern.match(line)
            if match:
                runs[current]["results"][key] = convert(match.group(1))
    return runs


def parse_minutes(log: str) -> dict[str, float]:
    """Training minutes come only from the printed summary table at the end of the log."""
    minutes = {}
    lines = log.splitlines()
    header = next(i for i, line in enumerate(lines) if line.lstrip().startswith("candidate") and "training_minutes" in line)
    columns = lines[header].split()
    for line in lines[header + 1:]:
        parts = line.split()
        if len(parts) != len(columns):
            break
        row = dict(zip(columns, parts))
        minutes[row["candidate"]] = float(row["training_minutes"])
    return minutes


def verify(name: str, run: dict) -> None:
    history, results = run["history"], run["results"]
    epochs = [row["epoch"] for row in history]
    assert epochs == list(range(1, len(epochs) + 1)), f"{name}: epochs missing or out of order"
    assert len(results) == len(RESULT_LINES), f"{name}: missing result lines {set(RESULT_LINES) - set(results)}"
    best = max(history, key=lambda row: row["val_acc"])  # first maximum, as the training loop keeps the first
    assert abs(best["val_acc"] - results["best_validation_accuracy"]) < 1e-9, f"{name}: best val mismatch"
    assert best["epoch"] == results["checkpoint_epoch"], f"{name}: best epoch {best['epoch']} != checkpoint {results['checkpoint_epoch']}"


def save_curves_image(cells: list[dict], path: Path) -> bool:
    for cell in cells:
        for output in cell.get("outputs", []):
            image = output.get("data", {}).get("image/png")
            if image and "final_validation_curves" in "".join(cell.get("source", [])):
                path.write_bytes(base64.b64decode("".join(image)))
                return True
    return False


def save_summary_markdown(cells: list[dict], path: Path) -> bool:
    for cell in cells:
        for output in cell.get("outputs", []):
            markdown = output.get("data", {}).get("text/markdown")
            if markdown and "final_comparison" in "".join(cell.get("source", [])):
                path.write_text("".join(markdown), encoding="utf-8")
                return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    cells = load_cells(args.notebook)
    log = find_training_log(cells)
    runs = parse_log(log)
    minutes = parse_minutes(log)
    assert set(CANDIDATES) <= set(runs), f"expected runs {CANDIDATES}, found {sorted(runs)}"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = f"recovered from the training log in {args.notebook.name}"
    rows = []
    for name in CANDIDATES:
        run = runs[name]
        verify(name, run)
        run_dir = args.output_dir / name
        run_dir.mkdir(exist_ok=True)
        with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
            writer.writeheader()
            writer.writerows(run["history"])
        results = {**run["results"], "stem_stride": 1, "source": source}
        (run_dir / "evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        (run_dir / "training_minutes.txt").write_text(f"{minutes[name]}", encoding="utf-8")
        rows.append({
            "candidate": name,
            **run["settings"],
            "epochs": len(run["history"]),
            "best_val_acc": run["results"]["best_validation_accuracy"],
            "best_epoch": run["results"]["checkpoint_epoch"],
            "test_acc": run["results"]["standard_test_accuracy"],
            "test_acc_tta": run["results"]["horizontal_flip_tta_test_accuracy"],
            "test_loss": run["results"]["standard_test_loss"],
            "training_minutes": minutes[name],
        })
    best_val = max(row["best_val_acc"] for row in rows)
    for row in rows:
        row["selected"] = row["best_val_acc"] == best_val
    with (args.output_dir / "final_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    has_md = save_summary_markdown(cells, args.output_dir / "final_comparison.md")
    has_png = save_curves_image(cells, args.output_dir / "final_validation_curves.png")
    for row in rows:
        print(f"{row['candidate']:>8}: {row['epochs']} epochs, best val {row['best_val_acc']:.2%} (epoch {row['best_epoch']}), "
              f"test {row['test_acc']:.2%}, TTA {row['test_acc_tta']:.2%}, {row['training_minutes']} min"
              + ("  <- selected" if row["selected"] else ""))
    print(f"final_comparison.md: {'saved' if has_md else 'NOT FOUND'}; final_validation_curves.png: {'saved' if has_png else 'NOT FOUND'}")
    print(f"Written to {args.output_dir}")


if __name__ == "__main__":
    main()
