"""Metrics + plots for Module A (single-label and multi-label)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def single_label_metrics(y_true, y_pred, classes) -> dict:
    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def plot_confusion_matrix(cm, classes, path, title="Confusion matrix (row-normalised)"):
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(classes), 1 + 0.65 * len(classes)))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tune_thresholds(y_true: np.ndarray, probs: np.ndarray, grid=None) -> np.ndarray:
    """Per-class threshold that maximises F1 on validation data."""
    grid = np.linspace(0.05, 0.95, 19) if grid is None else grid
    th = np.full(y_true.shape[1], 0.5)
    for c in range(y_true.shape[1]):
        if y_true[:, c].sum() == 0:
            continue
        scores = [f1_score(y_true[:, c], probs[:, c] >= t, zero_division=0) for t in grid]
        th[c] = grid[int(np.argmax(scores))]
    return th


def multilabel_metrics(y_true: np.ndarray, probs: np.ndarray, thresholds, classes) -> dict:
    pred = (probs >= np.asarray(thresholds)[None, :]).astype(int)
    present = [c for c in range(len(classes)) if y_true[:, c].sum() > 0]
    ap = {classes[c]: float(average_precision_score(y_true[:, c], probs[:, c])) for c in present}
    p, r, f, s = precision_recall_fscore_support(y_true, pred, average=None, zero_division=0)
    return {
        "micro_f1": float(f1_score(y_true, pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "mAP": float(np.mean(list(ap.values()))) if ap else 0.0,
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "AP": ap.get(c), "support": int(s[i]), "threshold": float(np.asarray(thresholds)[i])}
                      for i, c in enumerate(classes)},
    }
