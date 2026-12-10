#!/usr/bin/env python3
"""Generate three concise result figures for the heartbeat experiments."""
import json

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from data import ROOT, load


COLORS = ["#4ECDC4", "#FF6B6B", "#45B7D1", "#F7A072"]
INK = "#243A44"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK})


def data_overview():
    _, signals, labels = load("train")
    counts = np.bincount(labels, minlength=4)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.8]})
    bars = axes[0].bar(range(4), counts, color=COLORS)
    axes[0].bar_label(bars, labels=[f"{n:,}\n({n/len(labels):.1%})" for n in counts], fontsize=9)
    axes[0].set(xticks=range(4), xticklabels=[f"Class {i}" for i in range(4)], ylabel="Training records",
                title="Class imbalance")
    axes[0].spines[["top", "right"]].set_visible(False)
    for cls, color in enumerate(COLORS):
        group = np.asarray(signals[labels == cls])
        mean = group.mean(0); std = group.std(0)
        axes[1].plot(mean, color=color, lw=1.5, label=f"Class {cls}")
        axes[1].fill_between(np.arange(signals.shape[1]), mean - .35 * std, mean + .35 * std,
                             color=color, alpha=.12, linewidth=0)
    axes[1].set(xlabel="Sample index", ylabel="Amplitude", title="Class mean waveforms (band = 0.35 SD)")
    axes[1].legend(frameon=False, ncol=2); axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig1_data_overview.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def experiment_comparison():
    representation = json.loads((ROOT / "results" / "representation_screen.json").read_text())
    models = json.loads((ROOT / "results" / "model_screen.json").read_text())
    cnn = json.loads((ROOT / "results" / "cnn.json").read_text())
    blend = json.loads((ROOT / "results" / "blend_validation.json").read_text())["selected"]
    labels = ["Raw + Logistic", "Shape + Logistic", "DWT db6 + Logistic", "Shape+DWT + Logistic",
              "Extra Trees", "LightGBM", "1D CNN", "CNN+LightGBM"]
    values = [
        representation["representation"]["raw"]["macro_f1"],
        representation["representation"]["shape"]["macro_f1"],
        representation["representation"]["dwt_db6_4"]["macro_f1"],
        representation["representation"]["shape_dwt_db4_4"]["macro_f1"],
        max(row["macro_f1"] for row in models if row["family"] == "Extra Trees"),
        max(row["macro_f1"] for row in models if row["family"] == "LightGBM"),
        cnn["validation"]["macro_f1"], blend["macro_f1"],
    ]
    colors = ["#AFC6C8"] * 4 + ["#45B7D1", "#4ECDC4", "#FF8A80", "#FF6B6B"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    y = np.arange(len(labels)); bars = ax.barh(y, values, color=colors)
    ax.set(yticks=y, yticklabels=labels, xlabel="Validation Macro F1", xlim=(.60, 1.0),
           title="Representation and model screening")
    ax.invert_yaxis(); ax.grid(axis="x", alpha=.2); ax.spines[["top", "right"]].set_visible(False)
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in values], padding=3, fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig2_experiment_comparison.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def final_validation():
    selected = json.loads((ROOT / "results" / "blend_validation.json").read_text())["selected"]
    cm = np.asarray(selected["confusion_matrix"]); recall = np.asarray(selected["per_class_recall"])
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
    cmap = LinearSegmentedColormap.from_list("teal", ["#F5FBFA", "#9DDED8", "#168B8D"])
    axes[0].imshow(cm, cmap=cmap)
    for i in range(4):
        for j in range(4):
            axes[0].text(j, i, f"{cm[i,j]}", ha="center", va="center",
                         color="white" if cm[i,j] > cm.max() * .45 else INK)
    axes[0].set(xticks=range(4), yticks=range(4), xticklabels=range(4), yticklabels=range(4),
                xlabel="Predicted class", ylabel="True class", title="Validation confusion matrix")
    bars = axes[1].bar(range(4), recall * 100, color=COLORS)
    axes[1].bar_label(bars, labels=[f"{v:.2f}%" for v in recall * 100], fontsize=9)
    axes[1].set(xticks=range(4), xticklabels=[f"Class {i}" for i in range(4)], ylabel="Recall (%)",
                ylim=(85, 101), title="Recall by class")
    axes[1].spines[["top", "right"]].set_visible(False); axes[1].grid(axis="y", alpha=.2)
    fig.suptitle(f"Selected blend: Macro F1={selected['macro_f1']:.4f}, Accuracy={selected['accuracy']:.4f}", y=1.02)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig3_final_validation.png", dpi=220, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    data_overview(); experiment_comparison(); final_validation()
    print(ROOT / "figures")
