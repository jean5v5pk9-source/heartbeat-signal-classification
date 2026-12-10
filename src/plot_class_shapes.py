#!/usr/bin/env python3
"""Plot the characteristic waveform shape for each heartbeat class."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from data import ROOT, load


COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
INK = "#243A44"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.16,
    "grid.linewidth": 0.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
})


def class_summary(signals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the mean and central 80% pointwise interval."""
    return (
        signals.mean(axis=0),
        np.quantile(signals, 0.10, axis=0),
        np.quantile(signals, 0.90, axis=0),
    )


def draw_shape(ax: plt.Axes, signals: np.ndarray, class_id: int) -> None:
    mean, lower, upper = class_summary(signals)
    sample_index = np.arange(signals.shape[1])
    color = COLORS[class_id]
    ax.fill_between(
        sample_index,
        lower,
        upper,
        color=color,
        alpha=0.18,
        linewidth=0,
        label="10th-90th percentile",
    )
    ax.plot(sample_index, mean, color=color, linewidth=2.1, label="Mean waveform")
    ax.set(
        xlim=(0, signals.shape[1] - 1),
        ylim=(-0.02, 1.03),
        xlabel="Sample index",
        ylabel="Normalized amplitude",
        title=f"Class {class_id} (n={len(signals):,})",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")


def main() -> None:
    _, signals, labels = load("train")
    output_dir = ROOT / "figures" / "class_shapes"
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = [np.asarray(signals[labels == class_id]) for class_id in range(4)]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True, sharey=True)
    for class_id, (ax, group) in enumerate(zip(axes.flat, groups)):
        draw_shape(ax, group, class_id)
    fig.suptitle("Heartbeat waveform shapes by class", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig4_class_waveform_shapes.png")
    fig.savefig(ROOT / "figures" / "fig4_class_waveform_shapes.pdf")
    plt.close(fig)

    for class_id, group in enumerate(groups):
        fig, ax = plt.subplots(figsize=(4.4, 3.0))
        draw_shape(ax, group, class_id)
        fig.tight_layout()
        fig.savefig(output_dir / f"class_{class_id}_shape.png")
        fig.savefig(output_dir / f"class_{class_id}_shape.pdf")
        plt.close(fig)

    print(ROOT / "figures" / "fig4_class_waveform_shapes.png")
    print(output_dir)


if __name__ == "__main__":
    main()
