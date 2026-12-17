"""Find prominent short peaks to guide review of impulsive sounds."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

GUNFIRE = "Gunshot, gunfire"
IMPULSIVE_HAZARDS = {GUNFIRE, "Machine gun", "Fusillade", "Artillery fire", "Explosion"}


def transient_peaks(y: np.ndarray, sr: int, background_ratio: float = 4.0) -> np.ndarray:
    """Return sample positions of sharp peaks above the local background."""
    frame = round(0.02 * sr)
    if len(y) < frame:
        return np.empty(0, dtype=int)
    audio = np.pad(y, (0, -len(y) % frame)).reshape(-1, frame)
    energy = np.sqrt(np.mean(np.square(audio), axis=1))
    background = median_filter(energy, size=51, mode="nearest")
    # The default requires a 12 dB rise above background. Also keep peaks
    # within 24 dB of the recording's loudest 20 ms frame.
    floor = np.maximum(background * background_ratio, max(float(energy.max()) * 0.063, 1e-7))
    peaks, _ = find_peaks(np.r_[0, energy, 0], height=np.r_[np.inf, floor, np.inf], distance=15)
    frames = peaks - 1
    return frames * frame + np.argmax(np.abs(audio[frames]), axis=1)


def review_impulses(alerts: list[dict], peaks_s: np.ndarray) -> list[dict]:
    """Group overlapping impulse labels and add a review point when unambiguous."""
    other = []
    grouped = []
    for alert in sorted(alerts, key=lambda entry: entry["start"]):
        if not IMPULSIVE_HAZARDS.intersection(alert["labels"]):
            other.append(alert)
            continue
        event = grouped[-1] if grouped else None
        overlaps = event is not None and alert["start"] < event["end"]
        # Keep independently verified peaks separate even if their context clips overlap.
        separate_peaks = overlaps and "peak_s" in alert and "peak_s" in event
        if not overlaps or separate_peaks:
            grouped.append({**alert, "labels": list(alert["labels"])})
            continue
        event["end"] = max(event["end"], alert["end"])
        event["labels"] = sorted(set(event["labels"]) | set(alert["labels"]))
        if "peak_s" in alert:
            event["peak_s"] = alert["peak_s"]

    for event in grouped:
        if len(event["labels"]) > 1:
            event["text"] = "Possible " + " / ".join(event["labels"])
        if "peak_s" not in event:
            candidates = peaks_s[(peaks_s >= event["start"]) & (peaks_s <= event["end"])]
            if len(candidates) == 1:
                event["peak_s"] = round(float(candidates[0]), 3)
    return other + grouped
