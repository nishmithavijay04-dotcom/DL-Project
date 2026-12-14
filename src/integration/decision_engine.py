"""Combine classifier + anomaly + loudness into review alerts for each window.

Sound-event alerts and loudness alerts are kept SEPARATE (a quiet glass break matters even
when the average level is low). Alerts are prompts for a human to review, not verdicts.

flags (a window can have several)
  KNOWN_EVENT_ALERT    a configured dangerous class (e.g. gun_shot, siren) is detected
  UNKNOWN_EVENT_ALERT  anomalous sound and no known class is confident
  UNUSUAL_ACTIVITY     anomalous, but a known (non-dangerous) class is confident
  LOUDNESS_ALERT       window level is well above the recording's own background (relative)
"""
from __future__ import annotations

import numpy as np

PRIORITY = ["KNOWN_EVENT_ALERT", "UNKNOWN_EVENT_ALERT", "UNUSUAL_ACTIVITY", "LOUDNESS_ALERT"]


def confirm_consecutive(flags: np.ndarray, k: int) -> np.ndarray:
    """A window is confirmed only if it and the k-1 windows before it are all flagged."""
    flags = np.asarray(flags, dtype=bool)
    if k <= 1:
        return flags
    out = np.zeros_like(flags)
    for i in range(len(flags)):
        if i >= k - 1 and flags[i - k + 1:i + 1].all():
            out[i] = True
    return out


def decide(known_labels: list[str], anomaly_flag: bool, loud_flag: bool, dangerous_classes) -> tuple[str, list[str]]:
    flags = []
    if any(l in set(dangerous_classes) for l in known_labels):
        flags.append("KNOWN_EVENT_ALERT")
    if anomaly_flag:
        flags.append("UNUSUAL_ACTIVITY" if known_labels else "UNKNOWN_EVENT_ALERT")
    if loud_flag:
        flags.append("LOUDNESS_ALERT")
    primary = next((p for p in PRIORITY if p in flags), "NORMAL")
    return primary, flags
