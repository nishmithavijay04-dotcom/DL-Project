"""AcousticGuardPipeline - the end-to-end analysis of an UPLOADED audio file.

   file -> raw mono 22 050 Hz ─┬─> A-weighting -> levels, L10/L50/L90, LAFmax   (Module C, raw level!)
                               └─> 4 s windows (2 s hop) -> peak-normalise -> log-Mel
                                        ├─> CNN classifier        (Module A)
                                        └─> autoencoder error     (Module B)
                        everything -> decision engine -> alerts + report

Models are optional: if a checkpoint is missing the pipeline still runs the noise module
and tells you which modules were unavailable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.anomaly.detector import AnomalyDetector
from src.classification.cnn_model import load_classifier
from src.common import get_device, load_config, resolve, save_json
from src.integration.decision_engine import confirm_consecutive, decide
from src.noise_monitoring.pollution_analysis import cpcb_compare, relative_report
from src.noise_monitoring.sound_metrics import (fast_level_series, interval_levels, segment_level,
                                                summarize_levels)
from src.noise_monitoring.weighting import apply_a_weighting
from src.preprocessing.audio_loader import load_audio, peak_normalize, segment_windows
from src.preprocessing.spectrogram import LogMelExtractor


class AcousticGuardPipeline:
    def __init__(self, cfg: dict | None = None, device=None):
        self.cfg = cfg or load_config()
        self.device = get_device("auto") if device is None else torch.device(device)
        self.sr = self.cfg["audio"]["sample_rate"]
        self.extractor = LogMelExtractor.from_config(self.cfg).to(self.device)
        self.classifier = self.cls_meta = self.detector = None
        self.load_warnings: list[str] = []
        self._load_models()

    # ------------------------------------------------------------------ models
    def _load_models(self):
        m = self.cfg["models"]
        if m.get("classifier"):
            cp = resolve(m["classifier"])
            if cp.is_file():
                self.classifier, self.cls_meta = load_classifier(cp, self.device)
            else:
                self.load_warnings.append(f"Classifier not found ({cp}): sound-event module disabled.")
        ap, tp = resolve(m["anomaly"]), resolve(m["anomaly_threshold"])
        if ap.exists() and tp.exists():
            self.detector = AnomalyDetector.from_files(ap, tp, self.device)
        else:
            self.load_warnings.append("Anomaly model/threshold not found: anomaly module disabled.")

    @property
    def modules(self) -> dict:
        return {"classifier": self.classifier is not None, "anomaly": self.detector is not None, "noise": True}

    # ---------------------------------------------------------------- spectrogram for plots
    def full_spectrogram(self, y_raw: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.extractor(torch.from_numpy(peak_normalize(y_raw)).to(self.device))[0, 0].cpu().numpy()

    # ------------------------------------------------------------------ main entry
    def analyze(self, audio, source_name: str = "audio", *, confidence_threshold: float | None = None,
                loud_margin_db: float | None = None, calibration_offset_db="config",
                consecutive_windows: int | None = None) -> dict:
        cfg, sr = self.cfg, self.sr
        dcfg, ncfg, acfg = cfg["decision"], cfg["noise"], cfg["audio"]
        conf = dcfg["confidence_threshold"] if confidence_threshold is None else confidence_threshold
        margin = ncfg["loud_margin_db"] if loud_margin_db is None else loud_margin_db
        offset = ncfg["calibration_offset_db"] if calibration_offset_db == "config" else calibration_offset_db
        k = dcfg["consecutive_anomaly_windows"] if consecutive_windows is None else consecutive_windows

        y = audio if isinstance(audio, np.ndarray) else load_audio(audio, sr)
        y = y.astype(np.float32)
        if len(y) < sr // 2:
            raise ValueError("Audio is shorter than 0.5 s - nothing meaningful to analyse.")
        duration = len(y) / sr
        win, starts, ends = segment_windows(y, sr, acfg["window_seconds"], acfg["hop_seconds"])
        n = len(win)

        # ---------- Module C: levels from the RAW (un-normalised) signal ----------
        y_aw = apply_a_weighting(y, sr)
        t_int, lev = interval_levels(y_aw, sr, ncfg["interval_seconds"])
        fast_series = fast_level_series(y_aw, sr, ncfg["fast_tau_seconds"])
        lafmax = float(fast_series.max())
        noise_summary = summarize_levels(lev, lafmax, offset)
        report = relative_report(lev, ncfg["interval_seconds"], margin)
        l90_rel = report["background_L90"]
        win_level = np.array([segment_level(y_aw[s:e]) for s, e in zip(starts, ends)])
        win_peak = np.array([fast_series[s:e].max() for s, e in zip(starts, ends)])
        # A 4 s average hides short impulsive events (a gunshot barely moves LAeq), so a window
        # is also 'loud' if its Fast-weighted peak is far above the background.
        loud = (win_level > (l90_rel + margin)) | (win_peak > (l90_rel + ncfg["peak_margin_db"]))
        cpcb = None
        if offset is not None:
            cpcb = [cpcb_compare(noise_summary["LAeq"], ncfg["cpcb_zone"], d, ncfg["cpcb_limits_db"]) for d in (True, False)]

        # ---------- model path (normalised windows -> log-Mel) ----------
        with torch.no_grad():
            wave = torch.from_numpy(np.stack([peak_normalize(w) for w in win]))
            spec = self.extractor(wave.to(self.device))

        df = pd.DataFrame({"window": np.arange(n), "start_s": starts / sr, "end_s": ends / sr,
                           "level": win_level, "peak_level": win_peak})
        known = [[] for _ in range(n)]
        classes: list[str] = []
        if self.classifier is not None:
            classes = list(self.cls_meta["classes"])
            with torch.no_grad():
                logits = self.classifier(spec).cpu()
            if self.cls_meta["mode"] == "single":
                probs = torch.softmax(logits, 1).numpy()
                for i in range(n):
                    j = int(probs[i].argmax())
                    known[i] = [classes[j]] if probs[i, j] >= conf else []
            else:
                probs = torch.sigmoid(logits).numpy()
                th = np.asarray(self.cls_meta.get("thresholds", [0.5] * len(classes)))
                for i in range(n):
                    known[i] = [classes[j] for j in np.where(probs[i] >= th)[0]]
            top = probs.argmax(1)
            df["top_label"] = [classes[j] for j in top]
            df["top_prob"] = probs[np.arange(n), top]
            for j, c in enumerate(classes):
                df[f"p_{c}"] = probs[:, j]
        df["known_labels"] = [", ".join(kn) for kn in known]

        anomaly_raw = np.zeros(n, dtype=bool)
        if self.detector is not None:
            scores, frame_err = self.detector.score(spec)
            anomaly_raw = self.detector.is_anomaly(scores)
            confirmed = confirm_consecutive(anomaly_raw, k if n >= k else 1)
            peak = starts / sr + frame_err.argmax(1) * cfg["audio"]["hop_length"] / sr
            df["anomaly_score"] = scores
            df["anomaly_flag"] = anomaly_raw
            df["anomaly_confirmed"] = confirmed
            df["anomaly_peak_s"] = np.where(confirmed, peak, np.nan)
        else:
            confirmed = anomaly_raw

        df["loud_flag"] = loud
        prim, flags = zip(*[decide(known[i], bool(confirmed[i]), bool(loud[i]), dcfg["dangerous_classes"]) for i in range(n)])
        df["primary_alert"], df["flags"] = list(prim), ["; ".join(f) for f in flags]

        # ---------- summary ----------
        counts = df["primary_alert"].value_counts().to_dict()
        activity = {c: float(np.mean([c in kn for kn in known])) for c in classes} if classes else {}
        by_source = {}
        if classes:
            overall = float(df["level"].mean())
            for c in classes:
                m = np.array([c in kn for kn in known])
                if m.any():
                    by_source[c] = float(df.loc[m, "level"].mean() - overall)
        notes = list(self.load_warnings)
        if offset is None:
            notes.append("No calibration: levels are RELATIVE (dBFS(A)). Legal-limit comparison is not possible; "
                         "compare recordings only if they came from the same device and gain.")
        if n < 2:
            notes.append("Audio is shorter than 2 windows; consecutive-window confirmation is skipped.")
        summary = {"source": source_name, "duration_s": duration, "n_windows": n, "modules": self.modules,
                   "alert_counts": counts, "n_alert_windows": int((df["primary_alert"] != "NORMAL").sum()),
                   "source_activity_fraction_of_windows": activity, "level_vs_average_by_source_db": by_source,
                   "classes": classes, "notes": notes}
        return {"summary": summary, "windows": df,
                "noise": {"summary": noise_summary, "report": {k_: v for k_, v in report.items() if k_ != "above_mask"},
                          "interval_times_s": t_int, "interval_levels": lev,
                          "interval_above_margin": report["above_mask"], "cpcb": cpcb}}


def save_result(result: dict, out_dir, stem: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result["windows"].to_csv(out_dir / f"{stem}_windows.csv", index=False)
    payload = {"summary": result["summary"], "noise": result["noise"],
               "windows": result["windows"].replace({np.nan: None}).to_dict(orient="records")}
    save_json(payload, out_dir / f"{stem}_report.json")
    return out_dir / f"{stem}_report.json", out_dir / f"{stem}_windows.csv"
