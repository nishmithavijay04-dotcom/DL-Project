"""A-weighting filter (IEC 61672 analogue prototype, bilinear transform to digital)."""
from __future__ import annotations

import numpy as np
from scipy import signal


def a_weighting_sos(fs: float) -> np.ndarray:
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    a1000 = 1.9997  # dB, normalises the gain to 0 dB at 1 kHz
    zeros = [0.0] * 4
    poles = [-2 * np.pi * f1] * 2 + [-2 * np.pi * f2, -2 * np.pi * f3] + [-2 * np.pi * f4] * 2
    gain = (2 * np.pi * f4) ** 2 * 10 ** (a1000 / 20)
    z, p, k = signal.bilinear_zpk(zeros, poles, gain, fs)
    return signal.zpk2sos(z, p, k)


def apply_a_weighting(y: np.ndarray, fs: float) -> np.ndarray:
    return signal.sosfilt(a_weighting_sos(fs), y.astype(np.float64)).astype(np.float64)


def a_weighting_db(freqs_hz, fs: float) -> np.ndarray:
    """Gain of the digital filter in dB at the given frequencies (used by the unit tests)."""
    _, h = signal.sosfreqz(a_weighting_sos(fs), worN=np.asarray(freqs_hz, dtype=float), fs=fs)
    return 20 * np.log10(np.abs(h))
