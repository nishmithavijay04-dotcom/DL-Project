"""Generate SYNTHETIC audio so you can test the whole pipeline without any download.

  python scripts/make_demo_data.py                 # tiny UrbanSound8K-shaped dataset + demo files
  python scripts/make_demo_data.py --per-fold 4

Creates
  data/raw/UrbanSound8K_demo/audio/fold1..10/*.wav + metadata/UrbanSound8K.csv  (10 classes, fake sounds)
  data/demo/demo_street.wav       ambient + horn + siren + gunshot-like impulse (for the dashboard)
  data/demo/demo_quiet_ambient.wav steady ambient only
These are NOT real recordings: results on them only prove the code runs.
Use:  python scripts/prepare_urbansound8k.py --root data/raw/UrbanSound8K_demo
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SR = 22050
CLASSES = ["air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
           "engine_idling", "gun_shot", "jackhammer", "siren", "street_music"]


def lowpass_noise(rng, n, fc=400):
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / SR)
    spec[f > fc] = 0
    x = np.fft.irfft(spec, n)
    return x / (np.abs(x).max() + 1e-9)


def tone(f, n, phase=0.0):
    return np.sin(2 * np.pi * f * np.arange(n) / SR + phase)


def synth(cls, rng, n=SR * 4):
    t = np.arange(n) / SR
    if cls == "air_conditioner":
        x = 0.6 * lowpass_noise(rng, n, 600) + 0.1 * tone(120, n)
    elif cls == "car_horn":
        x = np.zeros(n)
        for s in rng.uniform(0, 2.5, 2):
            i = int(s * SR); L = int(0.5 * SR)
            x[i:i + L] = (tone(440, L) + tone(554, L))[: n - i] * 0.5
    elif cls == "children_playing":
        x = rng.standard_normal(n) * 0.05 * (1 + np.sin(2 * np.pi * 3 * t)) + 0.3 * tone(900 + 200 * np.sin(2 * np.pi * 2 * t), n)
    elif cls == "dog_bark":
        x = np.zeros(n)
        for s in rng.uniform(0, 3.0, 3):
            i = int(s * SR); L = int(0.18 * SR)
            env = np.exp(-np.linspace(0, 6, L))
            x[i:i + L] = (tone(500, L) + 0.5 * tone(1000, L) + 0.3 * tone(1500, L))[: n - i] * env[: n - i]
    elif cls == "drilling":
        x = 0.5 * np.sign(tone(150, n)) * (0.6 + 0.4 * tone(6, n)) + 0.2 * rng.standard_normal(n)
    elif cls == "engine_idling":
        x = 0.5 * tone(40 + 3 * rng.standard_normal(), n) + 0.3 * tone(80, n) + 0.3 * lowpass_noise(rng, n, 300)
    elif cls == "gun_shot":
        x = np.zeros(n); i = int(rng.uniform(0.3, 2.5) * SR); L = n - i
        x[i:] = rng.standard_normal(L) * np.exp(-np.linspace(0, 12, L))
    elif cls == "jackhammer":
        x = np.zeros(n)
        for i in range(0, n, int(SR / 12)):
            L = min(int(0.04 * SR), n - i)
            x[i:i + L] = rng.standard_normal(L) * np.exp(-np.linspace(0, 6, L))
    elif cls == "siren":
        f = 700 + 500 * np.sin(2 * np.pi * 0.7 * t)
        x = 0.6 * np.sin(2 * np.pi * np.cumsum(f) / SR)
    else:  # street_music
        x = sum(tone(f, n) for f in (261.6, 329.6, 392.0)) / 3 * (0.7 + 0.3 * tone(2, n))
    x = x + 0.01 * rng.standard_normal(n)
    return (x / (np.abs(x).max() + 1e-9) * 0.8).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-fold", type=int, default=3, help="clips per class per fold")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    base = ROOT / "data" / "raw" / "UrbanSound8K_demo"
    rows = []
    for fold in range(1, 11):
        d = base / "audio" / f"fold{fold}"
        d.mkdir(parents=True, exist_ok=True)
        for ci, c in enumerate(CLASSES):
            for k in range(args.per_fold):
                name = f"demo{fold}-{ci}-{k}.wav"
                sf.write(d / name, synth(c, rng), SR)
                rows.append({"slice_file_name": name, "fsID": 0, "start": 0, "end": 4, "salience": 1,
                             "fold": fold, "classID": ci, "class": c})
    (base / "metadata").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(base / "metadata" / "UrbanSound8K.csv", index=False)

    demo = ROOT / "data" / "demo"
    demo.mkdir(parents=True, exist_ok=True)
    amb = lambda n: 0.08 * lowpass_noise(rng, n, 500) + 0.02 * rng.standard_normal(n)
    n = SR * 24
    street = amb(n) + 0.05 * tone(60, n)
    def put(sig, start_s, gain):
        i = int(start_s * SR); street[i:i + len(sig)] += gain * sig[: n - i]
    put(synth("car_horn", rng, SR * 3), 5, 0.5)
    put(synth("siren", rng, SR * 5), 11, 0.5)
    put(synth("gun_shot", rng, SR * 3), 19, 0.9)
    sf.write(demo / "demo_street.wav", (street / np.abs(street).max() * 0.9).astype(np.float32), SR)
    sf.write(demo / "demo_quiet_ambient.wav", (amb(SR * 20) / 0.1 * 0.5).astype(np.float32), SR)
    print(f"Wrote {len(rows)} synthetic clips to {base} and demo files to {demo}")


if __name__ == "__main__":
    main()
