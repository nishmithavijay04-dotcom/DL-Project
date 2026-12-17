"""Run a small, reproducible FSD50K audio-upload stress test with local clips."""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.audio_loader import load_audio, peak_normalize, segment_windows  # noqa: E402

GUNFIRE = "Gunshot, gunfire"
BACKGROUNDS = {
    "traffic": "arunangshubanerjee-suburban-alley-traffic-ambience-359577.mp3",
    "rain": "liecio-calming-rain-257596.mp3",
    "crowd": "freesound_community-crowd-shouting-6325.mp3",
    "jackhammer": "freesound_community-jackhammer-01-62270.mp3",
    "horn": "freesound_community-klakson-telolet-indonesian-big-bus-custom-horn-31303.mp3",
    "dog": "dragon-studio-dog-barking-406629.mp3",
}
EFFECTS = ["dragon-studio-gunshot-511311.mp3", "freesound_community-single-gunshot-54-40780.mp3"]
FIELD_CLIPS = {
    "135526-6-8-0.wav": ("UrbanSound8K", "gun shot", True),
    "2-120218-A-30.wav": ("ESC-50", "door_wood_knock", False),
}


def rms(y):
    return float(np.sqrt(np.mean(np.square(y))))


def mix(background, effect, insertion, snr, sr):
    out = background.copy()
    offset = round(insertion * sr)
    effect = effect[:len(out) - offset]
    target = round(0.12 * sr)
    peak = int(np.argmax(np.abs(effect)))
    local = slice(max(peak - target // 2, 0), peak + target // 2)
    signal = effect * (rms(background[offset:offset + len(effect)][local]) / rms(effect[local]))
    out[offset:offset + len(effect)] += signal * 10 ** (snr / 20)
    return peak_normalize(out), round((offset + peak) / sr, 3)


def analyze(client, filename, wav_bytes):
    response = client.post("/api/analyze", files={"file": (filename, wav_bytes, "audio/wav")},
                           data={"classifier": "fsd50k"})
    response.raise_for_status()
    return response.json()


def gunfire_alerts(danger):
    return [a for a in danger if GUNFIRE in a.get("labels", []) or a["text"] == f"Possible {GUNFIRE}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--demo-wav", type=Path)
    parser.add_argument("--field-check", action="store_true",
                        help="Also check the labeled UrbanSound8K and ESC-50 clips")
    args = parser.parse_args()
    torch.set_num_threads(4)
    from server import app, pipe, trained_taggers

    sr = pipe.sr
    tracks = {name: peak_normalize(load_audio(args.audio_dir / file, sr)[:10 * sr], 0.5)
              for name, file in BACKGROUNDS.items()}
    effects = [load_audio(args.audio_dir / file, sr) for file in EFFECTS]
    cases = [(name, audio, None, None, None, None) for name, audio in tracks.items()]
    for index, effect in enumerate(effects):
        peak = round(int(np.argmax(np.abs(effect))) / sr, 3)
        cases.append((f"effect {index + 1} alone", peak_normalize(effect), peak, None, 0, EFFECTS[index]))
    rng = np.random.default_rng(2026)
    t = np.arange(int(0.08 * sr)) / sr
    knock = (rng.normal(size=t.size) * np.exp(-95 * t) + 0.8 * np.sin(2 * np.pi * 190 * t) * np.exp(-38 * t))
    cases.append(("synthetic sharp impact over traffic", mix(tracks["traffic"], knock, 3, 15, sr)[0],
                  None, 15, 3, "synthetic impact"))
    for bg, effect, offset, snr in [
        ("traffic", 0, 2.7, 20), ("traffic", 1, 5.4, 8), ("rain", 0, 5.7, 8),
        ("rain", 1, 2.6, 20), ("crowd", 0, 4.2, 0), ("jackhammer", 1, 3.5, 0),
    ]:
        audio, peak = mix(tracks[bg], effects[effect], offset, snr, sr)
        cases.append((f"{bg} + effect {effect + 1} at {snr:+} dB", audio, peak, snr, offset, EFFECTS[effect]))
        if args.demo_wav and bg == "traffic" and snr == 20:
            sf.write(args.demo_wav, audio, sr)

    results, field_checks = [], []
    with TestClient(app) as client:
        for name, audio, peak, snr, insertion, effect_file in cases:
            wav = io.BytesIO()
            sf.write(wav, audio, sr, format="WAV")
            result = analyze(client, "sample.wav", wav.getvalue())
            danger = [a for a in result["alerts"] if a["kind"] == "danger"]
            gunfire = gunfire_alerts(danger)
            containing = next((a for a in gunfire if peak is not None and a["start"] <= peak <= a["end"]), None)
            row = {
                "case": name, "effect_file": effect_file, "insertion_s": insertion, "local_snr_db": snr,
                "reference_source_peak_s": peak, "gunfire_alert": bool(gunfire),
                "containing_window_s": round(containing["end"] - containing["start"], 3) if containing else None,
                "peak_error_s": round(abs(containing["peak_s"] - peak), 3)
                if containing and "peak_s" in containing else None,
                "danger_alerts": danger, "top_labels": [s["label"] for s in result["sounds"][:5]],
            }
            results.append(row)
            print(json.dumps(row), flush=True)
        if args.field_check:
            settings = pipe.cfg["audio"]
            for filename, (dataset, annotation, expected) in FIELD_CLIPS.items():
                path = args.audio_dir / filename
                audio = load_audio(path, sr)
                windows, _, _ = segment_windows(audio, sr, settings["window_seconds"], settings["hop_seconds"])
                tags = trained_taggers["fsd50k"].tag_windows(windows, sr)
                result = analyze(client, filename, path.read_bytes())
                danger = [a for a in result["alerts"] if a["kind"] == "danger"]
                row = {"filename": filename, "dataset": dataset, "annotation": annotation,
                       "expected_gunfire": expected,
                       "regular_gunfire_alert": any(label == GUNFIRE for hits in tags for label, _ in hits),
                       "updated_gunfire_alert": bool(gunfire_alerts(danger)), "duration_s": result["duration"],
                       "danger_alerts": danger, "top_labels": [s["label"] for s in result["sounds"][:5]]}
                field_checks.append(row)
                print(json.dumps(row), flush=True)
    output = {"background_files": BACKGROUNDS, "cases": results, "field_checks": field_checks}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
