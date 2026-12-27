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


def run_vote(episodes, y_true, y_pred, last: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Majority vote over the last `last` minutes of each run, against the label at
    its end. Unlike episode_vote it is valid when a fault starts mid-run."""
    d = pd.DataFrame({"ep": episodes, "t": y_true, "p": y_pred}).groupby("ep").tail(last)
    g = d.groupby("ep")
    return g.t.last().to_numpy(), g.p.agg(lambda s: s.value_counts().idxmax()).to_numpy()


def detection_delay(episodes, y_true, y_pred, confirm: int = 3) -> dict:
    """For runs whose fault starts mid-run: minutes from the start of the fault to
    an alarm, where an alarm is `confirm` consecutive minutes with the CORRECT class
    after the onset (so the smallest possible delay is confirm - 1)."""
    d = pd.DataFrame({"ep": episodes, "t": y_true, "p": y_pred})
    delays = []
    for _, r in d.groupby("ep"):
        t, p = r.t.to_numpy(), r.p.to_numpy()
        if t[0] != 0 or t[-1] == 0:
            continue
        onset = int(np.argmax(t != 0))
        hit = (p[onset:] == t[-1]).astype(int)
        full = np.flatnonzero(np.convolve(hit, np.ones(confirm, int), "valid") == confirm)
        delays.append(full[0] + confirm - 1 if len(full) else np.nan)
    a = np.array(delays, float)
    found = a[~np.isnan(a)]
    return {"runs": len(a), "detected": int(len(found)),
            "median_delay_min": float(np.median(found)) if len(found) else None,
            "p90_delay_min": float(np.percentile(found, 90)) if len(found) else None}


def false_alarm_rate(y_true, y_pred) -> float:
    """Share of healthy minutes that are given a fault class."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_pred[y_true == 0] != 0).mean())


def confidence_table(y_true, proba, thresholds=(0.0, 0.5, 0.6, 0.7, 0.8, 0.9)) -> list[dict]:
    """Accuracy on the minutes a model is sure about, if it says "uncertain" below
    a probability threshold, and the share of minutes it still answers."""
    conf, pred = proba.max(axis=1), proba.argmax(axis=1)
    rows = []
    for th in thresholds:
        keep = conf >= th
        rows.append({"threshold": th, "answered": float(keep.mean()),
                     "accuracy_when_answered":
                         float((pred[keep] == y_true[keep]).mean()) if keep.any() else None})
    return rows


def bootstrap_f1(episodes, y_true, preds: dict[str, np.ndarray], n_classes: int,
                 n_boot: int = 2000, seed: int = 42) -> dict[str, np.ndarray]:
    """Macro F1 of each model on resampled TEST RUNS (not rows: rows of one run are
    correlated). All models see the same resamples, so differences are paired."""
    eps, idx = np.unique(episodes, return_inverse=True)
    draws = np.random.default_rng(seed).multinomial(len(eps), np.full(len(eps), 1 / len(eps)), n_boot)
    out = {}
    for name, p in preds.items():
        cms = np.zeros((len(eps), n_classes, n_classes))
        np.add.at(cms, (idx, y_true, p), 1)
        cm = np.tensordot(draws, cms, axes=1)               # (n_boot, true, predicted)
        tp = np.einsum("bii->bi", cm)
        out[name] = (2 * tp / np.maximum(cm.sum(1) + cm.sum(2), 1)).mean(axis=1)
    return out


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
