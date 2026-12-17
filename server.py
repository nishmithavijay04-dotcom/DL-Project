"""AcousticGuard API for the React dashboard.   Run from the project root:

    uvicorn server:app --port 8000
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.common import _json_default, load_config  # noqa: E402
from src.integration.inference import AcousticGuardPipeline  # noqa: E402
from src.integration.panns_events import PannsTagger, TrainedPannsTagger, summarize  # noqa: E402
from src.integration.transients import IMPULSIVE_HAZARDS, review_impulses, transient_peaks  # noqa: E402
from src.preprocessing.audio_loader import load_audio, segment_windows  # noqa: E402

cfg = load_config()
cfg["models"]["classifier"] = "models/classifier/_replaced_by_panns.pt"   # old 10-class CNN switched off
pipe = AcousticGuardPipeline(cfg)                                          # noise + anomaly modules
pipe.load_warnings = [w for w in pipe.load_warnings if "Classifier" not in w]
tagger = PannsTagger(device=str(pipe.device))
trained_taggers = {}
for dataset in ("sonyc", "fsd50k"):
    checkpoint = ROOT / f"models/classifier/{dataset}/panns_{dataset}_head.pt"
    if checkpoint.is_file():
        trained_taggers[dataset] = TrainedPannsTagger(tagger, checkpoint)

app = FastAPI(title="AcousticGuard API")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


def _pool(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    a = np.stack([r.mean(0) for r in np.array_split(a, rows, axis=0)])
    return np.stack([c.mean(1) for c in np.array_split(a, min(cols, a.shape[1]), axis=1)], axis=1)


def _envelope(y: np.ndarray, n: int = 800) -> list[float]:
    return [round(float(np.abs(c).max()), 3) if len(c) else 0.0 for c in np.array_split(y, n)]


@app.get("/api/health")
def health():
    return {"ok": True, "modules": {**pipe.modules, "classifier": True,
                                    "sonyc": "sonyc" in trained_taggers, "fsd50k": "fsd50k" in trained_taggers}}


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), threshold: float = Form(0.25),
            margin_db: float = Form(10.0), consecutive: int = Form(1),
            classifier: Literal["panns", "sonyc", "fsd50k"] = Form("panns")):
    selected_tagger = trained_taggers.get(classifier)
    if classifier != "panns" and selected_tagger is None:
        raise HTTPException(503, f"The trained {classifier.upper()} checkpoint is unavailable on this server.")
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file.file.read()); path = tmp.name
    try:
        y = load_audio(path, pipe.sr)
        res = pipe.analyze(y, file.filename or "audio", loud_margin_db=margin_db, consecutive_windows=consecutive)
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        Path(path).unlink(missing_ok=True)

    sr, a = pipe.sr, pipe.cfg["audio"]
    win, starts, ends = segment_windows(y, sr, a["window_seconds"], a["hop_seconds"])   # same windows as analyze()
    if selected_tagger is not None:
        tags = selected_tagger.tag_windows(win, sr)
    else:
        tags = tagger.tag_windows(win, sr, threshold)
    sounds, alerts = summarize(tags, starts / sr, ends / sr)
    if classifier == "fsd50k":
        # A 6 dB rise can trigger a second model check. The original gunfire
        # probability threshold still decides whether there is an alert.
        candidates = transient_peaks(y, sr, background_ratio=2.0)
        alerts.extend(trained_taggers["fsd50k"].review_gunfire(y, sr, candidates, alerts))
    if any(IMPULSIVE_HAZARDS.intersection(a["labels"]) for a in alerts):
        alerts = review_impulses(alerts, transient_peaks(y, sr) / sr)

    df: pd.DataFrame = res["windows"]
    anomaly = None
    if "anomaly_score" in df:
        anomaly = {"threshold": float(pipe.detector.threshold),
                   "windows": [{"t": float((r.start_s + r.end_s) / 2), "score": float(r.anomaly_score),
                                "flag": bool(r.anomaly_confirmed)} for r in df.itertuples()]}
        alerts += [{"kind": "anomaly", "start": round(float(r.start_s), 1), "end": round(float(r.end_s), 1),
                    "text": "Unusual sound: differs from the normal sounds the detector learned"}
                   for r in df.itertuples() if r.anomaly_confirmed]
    alerts += [{"kind": "loud", "start": round(float(r.start_s), 1), "end": round(float(r.end_s), 1),
                "text": f"Much louder than the background (> {margin_db:.0f} dB)"}
               for r in df.itertuples() if r.loud_flag]
    alerts.sort(key=lambda x: x["start"])

    spec = _pool(pipe.full_spectrogram(y), 64, 320)
    spec = (spec - spec.min()) / (np.ptp(spec) or 1.0)
    nz = res["noise"]
    payload = {
        "file": file.filename, "duration": len(y) / sr, "classifier": classifier, "sounds": sounds, "alerts": alerts,
        "noise": {**{k: nz["summary"][k] for k in ("unit", "LAeq", "LAFmax", "L10", "L50", "L90")},
                  "character": nz["report"]["character"], "spread": nz["report"]["dynamic_spread_L10_minus_L90"],
                  "episodes": nz["report"]["n_loud_episodes"], "times": nz["interval_times_s"],
                  "levels": nz["interval_levels"], "above": nz["interval_above_margin"]},
        "anomaly": anomaly, "spectrogram": np.round(spec, 2), "envelope": _envelope(y),
        "notes": res["summary"]["notes"],
    }
    return Response(json.dumps(payload, default=_json_default), media_type="application/json")
