"""Classifier evaluation: metrics, confusion matrices, feature importance."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)

from pvfd.plotting import CATEGORICAL, INK, apply_style


def metrics(y_true, y_pred, class_names) -> dict:
    """Accuracy, macro F1 and the per-class report as a dict."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "per_class": classification_report(y_true, y_pred, labels=range(len(class_names)),
                                           target_names=class_names, output_dict=True,
                                           zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred,
                                             labels=range(len(class_names))).tolist(),
    }


def episode_vote(episodes, y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Majority vote of the row predictions inside each episode."""
    d = pd.DataFrame({"ep": episodes, "t": y_true, "p": y_pred})
    g = d.groupby("ep")
    return g.t.first().to_numpy(), g.p.agg(lambda s: s.value_counts().idxmax()).to_numpy()


def plot_confusion(cm, class_names, title, path: Path) -> None:
    apply_style()
    cm = np.asarray(cm, float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center",
                    fontsize=8, color="white" if norm[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def plot_importance(importances: dict[str, pd.Series], path: Path, top: int = 15) -> None:
    """Horizontal bars, one panel per model, normalised to sum to 1."""
    apply_style()
    fig, axes = plt.subplots(1, len(importances), figsize=(5.5 * len(importances), 5.5))
    for ax, (name, s), color in zip(np.atleast_1d(axes), importances.items(), CATEGORICAL):
        s = (s / s.sum()).sort_values().tail(top)
        ax.barh(s.index, s.values, color=color)
        ax.set_title(name)
        ax.set_xlabel("Relative importance")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
