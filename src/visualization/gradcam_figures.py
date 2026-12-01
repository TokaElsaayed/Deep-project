"""Drawing only: turns rows of panels (image, Grad-CAM overlay or note) into a saved figure.
Which images and classes to show is decided in gradcam_report.py."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CORRECT_COLOR = "darkgreen"
WRONG_COLOR = "darkred"
HEATMAP_ALPHA = 0.45


@dataclass
class Panel:
    image: np.ndarray | None = None      # H x W x 3 in [0, 1]
    heatmap: np.ndarray | None = None    # H x W in [0, 1]; None = plain image
    title: str = ""
    color: str = "black"
    note: str = ""                       # shown instead of an image when image is None


def draw_panel(axis, panel: Panel) -> None:
    axis.axis("off")
    if panel.image is None:
        axis.text(0.5, 0.5, panel.note, ha="center", va="center", fontsize=9, color="gray", wrap=True)
    else:
        axis.imshow(panel.image)
        if panel.heatmap is not None:
            axis.imshow(panel.heatmap, cmap="jet", alpha=HEATMAP_ALPHA, vmin=0, vmax=1,
                        extent=(-0.5, panel.image.shape[1] - 0.5, panel.image.shape[0] - 0.5, -0.5))
    axis.set_title(panel.title, fontsize=8, color=panel.color)


def save_panel_grid(rows: list[list[Panel]], column_titles: list[str], title: str, path: Path,
                    cell_size: float = 2.9) -> Path | None:
    if not rows:
        return None
    n_cols = max(len(row) for row in rows)
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(cell_size * n_cols, cell_size * 1.15 * len(rows)),
                             squeeze=False)
    for r, row in enumerate(rows):
        for c in range(n_cols):
            if c < len(row):
                draw_panel(axes[r, c], row[c])
            else:
                axes[r, c].axis("off")
    for c, column_title in enumerate(column_titles[:n_cols]):
        axes[0, c].annotate(column_title, xy=(0.5, 1.32), xycoords="axes fraction", ha="center",
                            fontsize=10, fontweight="bold")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path
