"""Sound-level metrics from UPLOADED audio, without any microphone calibration.

Unit: dBFS(A) = 10*log10(mean(x^2)) of the A-weighted signal, where x is the raw waveform
scaled to [-1, 1] (no normalisation). This is a RELATIVE level: it depends on the
microphone, its gain and the file, so it is comparable only between recordings made with
the same device and settings. If you ever measure a reference, set noise.calibration_offset_db
in config.yaml and the same numbers become *estimated* dB(A) (still not legal evidence).

Definitions
  LAeq   energy average of the short-term levels
  LAFmax maximum of the A-weighted, Fast (125 ms) time-weighted level
  L10    level exceeded 10 % of the time  (= 90th percentile of short-term levels)
  L50    median level
  L90    level exceeded 90 % of the time (= 10th percentile)  ~ background noise
"""
from __future__ import annotations

import numpy as np
from scipy import signal

FLOOR_POWER = 1e-12  # -120 dBFS, avoids log(0) on digital silence


def power_to_db(p) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(p, FLOOR_POWER))


def segment_level(y_aw: np.ndarray) -> float:
    """Level (dBFS(A)) of one segment of the A-weighted signal."""
    if len(y_aw) == 0:
        return float(power_to_db(0.0))
    return float(power_to_db(np.mean(np.square(y_aw))))


def interval_levels(y_aw: np.ndarray, sr: int, interval_s: float = 1.0):
    """Short-term levels over consecutive intervals. Returns (times_s, levels_db).
    A trailing partial interval is kept only if it is at least half an interval long."""
    n = max(int(round(sr * interval_s)), 1)
    k = len(y_aw) // n
    levels = [segment_level(y_aw[i * n:(i + 1) * n]) for i in range(k)]
    rest = y_aw[k * n:]
    if len(rest) >= n // 2 and len(rest) > 0:
        levels.append(segment_level(rest))
    if not levels:
        levels = [segment_level(y_aw)]
    levels = np.asarray(levels)
    return np.arange(len(levels)) * interval_s, levels


def leq(levels_db: np.ndarray) -> float:
    return float(10.0 * np.log10(np.mean(10.0 ** (np.asarray(levels_db) / 10.0))))


def fast_level_series(y_aw: np.ndarray, sr: int, tau: float = 0.125) -> np.ndarray:
    """Fast (125 ms) exponentially time-weighted level of every sample, in dBFS(A)."""
    a = np.exp(-1.0 / (sr * tau))
    return power_to_db(signal.lfilter([1.0 - a], [1.0, -a], np.square(y_aw)))


def fast_max_level(y_aw: np.ndarray, sr: int, tau: float = 0.125) -> float:
    """LAFmax: the maximum of the Fast time-weighted level."""
    return float(fast_level_series(y_aw, sr, tau).max())


def summarize_levels(levels_db: np.ndarray, lafmax: float, calibration_offset_db: float | None = None) -> dict:
    off = 0.0 if calibration_offset_db is None else float(calibration_offset_db)
    calibrated = calibration_offset_db is not None
    return {
        "mode": "estimated_dBA" if calibrated else "relative_dBFS_A",
        "unit": "dB(A) estimate" if calibrated else "dBFS(A) (relative)",
        "calibration_offset_db": calibration_offset_db,
        "LAeq": leq(levels_db) + off,
        "LAFmax": lafmax + off,
        "L10": float(np.percentile(levels_db, 90)) + off,
        "L50": float(np.percentile(levels_db, 50)) + off,
        "L90": float(np.percentile(levels_db, 10)) + off,
        "n_intervals": int(len(levels_db)),
    }
