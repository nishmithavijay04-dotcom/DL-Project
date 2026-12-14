"""Loading, resampling, padding and windowing of audio.

IMPORTANT: the noise module needs the RAW level of the recording, so `load_audio`
never normalises. Normalisation (`peak_normalize`) is applied only on the path that
feeds the neural networks.
"""
from __future__ import annotations

import librosa
import numpy as np
import soundfile as sf


def load_audio(path, sr: int) -> np.ndarray:
    """Load any audio file as mono float32 at `sr` Hz (no level normalisation)."""
    try:
        y, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
    except Exception:  # e.g. formats libsndfile cannot read -> fall back to audioread
        y, file_sr = librosa.load(str(path), sr=None, mono=True)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return np.ascontiguousarray(y, dtype=np.float32)


def fix_length(y: np.ndarray, n: int) -> np.ndarray:
    """Zero-pad or trim to exactly n samples."""
    if len(y) >= n:
        return y[:n]
    return np.pad(y, (0, n - len(y)))


def peak_normalize(y: np.ndarray, peak: float = 0.95) -> np.ndarray:
    m = float(np.max(np.abs(y))) if len(y) else 0.0
    return y if m < 1e-8 else (y / m * peak).astype(np.float32)


def segment_windows(y: np.ndarray, sr: int, window_s: float, hop_s: float):
    """Cut `y` into fixed-length windows.

    Returns (windows [N, L], starts [N] in samples, ends [N] in samples).
    * Audio shorter than one window -> a single zero-padded window.
    * If the last regular window does not reach the end, one extra window aligned
      to the end of the file is added, so the tail is never lost or zero-padded.
    `ends` is the end of the REAL audio inside each window (used for level maths).
    """
    L = int(round(window_s * sr))
    H = int(round(hop_s * sr))
    n = len(y)
    if n <= L:
        return fix_length(y, L)[None, :], np.array([0]), np.array([n])
    starts = list(range(0, n - L + 1, H))
    if starts[-1] + L < n:
        starts.append(n - L)
    starts = np.array(starts)
    windows = np.stack([y[s:s + L] for s in starts]).astype(np.float32)
    return windows, starts, starts + L
