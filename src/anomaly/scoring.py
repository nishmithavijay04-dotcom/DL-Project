"""How to turn per-frame reconstruction errors [N, T] into one anomaly score per clip."""
from __future__ import annotations

import numpy as np

MODES = ("mean", "top5pct", "max")


def aggregate(frame_errors: np.ndarray, mode: str = "mean") -> np.ndarray:
    fe = np.asarray(frame_errors)
    if mode == "mean":
        return fe.mean(axis=1)
    if mode == "max":
        return fe.max(axis=1)
    if mode == "top5pct":
        k = max(1, int(0.05 * fe.shape[1]))
        return np.sort(fe, axis=1)[:, -k:].mean(axis=1)
    raise ValueError(f"unknown score mode {mode!r}; choose from {MODES}")
