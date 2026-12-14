"""Turn short-term levels into an interpretable noise-pollution report.

Without calibration we can NOT say "this exceeds the 55 dB(A) residential limit".
What we CAN say, reliably, from one recording:
  * how far loud moments rise above the recording's own background (L10 - L90),
  * how much of the time the sound is well above background and in how many episodes,
  * which detected sources coincide with the loud moments.
Legal-limit comparison (CPCB) is available only if a calibration offset is configured.
"""
from __future__ import annotations

import numpy as np


def loud_episodes(levels_db: np.ndarray, interval_s: float, margin_db: float) -> dict:
    """Intervals above (L90 + margin) and their grouping into continuous episodes."""
    l90 = float(np.percentile(levels_db, 10))
    above = levels_db > (l90 + margin_db)
    episodes, run = [], 0
    for flag in above:
        if flag:
            run += 1
        elif run:
            episodes.append(run); run = 0
    if run:
        episodes.append(run)
    return {
        "threshold_level": l90 + margin_db,
        "margin_db": margin_db,
        "fraction_of_time_above": float(above.mean()),
        "n_episodes": len(episodes),
        "longest_episode_s": float(max(episodes) * interval_s) if episodes else 0.0,
        "above_mask": above,
    }


def relative_report(levels_db: np.ndarray, interval_s: float, margin_db: float) -> dict:
    l10, l50, l90 = (float(np.percentile(levels_db, q)) for q in (90, 50, 10))
    ep = loud_episodes(levels_db, interval_s, margin_db)
    spread = l10 - l90
    if spread < 3:
        character = "steady (little variation over time)"
    elif spread < 10:
        character = "moderately fluctuating"
    else:
        character = "highly intermittent (loud events stand out from the background)"
    return {
        "background_L90": l90, "typical_L50": l50, "peak_region_L10": l10,
        "dynamic_spread_L10_minus_L90": spread, "character": character,
        "fraction_of_time_above_background_margin": ep["fraction_of_time_above"],
        "n_loud_episodes": ep["n_episodes"], "longest_loud_episode_s": ep["longest_episode_s"],
        "margin_db": margin_db, "above_mask": ep["above_mask"],
    }


def cpcb_compare(laeq_dba: float, zone: str, is_day: bool, limits: dict) -> dict:
    """Compare an (estimated, calibrated) LAeq with the CPCB 2000 ambient limits."""
    limit = limits[zone]["day" if is_day else "night"]
    return {"zone": zone, "period": "day" if is_day else "night", "limit_dBA": limit,
            "level_dBA": laeq_dba, "exceeds_limit": bool(laeq_dba > limit), "excess_dB": float(laeq_dba - limit)}
