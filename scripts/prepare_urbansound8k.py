"""Phase 2 - convert UrbanSound8K into the cached format used for training.

For every clip: load -> mono -> 22 050 Hz -> pad/trim to 4 s -> peak-normalise -> float16 .npy
Writes  data/processed/classification/urbansound8k/{waves/*.npy, manifest.csv}

  python scripts/prepare_urbansound8k.py
  python scripts/prepare_urbansound8k.py --root path/to/UrbanSound8K --out some/dir
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import load_config, resolve  # noqa: E402
from src.preprocessing.audio_loader import fix_length, load_audio, peak_normalize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config()
    sr = cfg["audio"]["sample_rate"]
    n = int(round(cfg["audio"]["window_seconds"] * sr))
    root = resolve(args.root or cfg["urbansound8k"]["root"])
    out = resolve(args.out or cfg["urbansound8k"]["processed"])
    meta = pd.read_csv(root / "metadata" / "UrbanSound8K.csv")
    (out / "waves").mkdir(parents=True, exist_ok=True)

    rows, short = [], 0
    for r in tqdm(meta.itertuples(), total=len(meta), desc="preparing"):
        wav = root / "audio" / f"fold{r.fold}" / r.slice_file_name
        try:
            y = load_audio(wav, sr)
        except Exception as e:  # keep going, report at the end
            print(f"skip {wav.name}: {e}")
            continue
        short += len(y) < n
        y = peak_normalize(fix_length(y, n))
        name = Path(r.slice_file_name).stem + ".npy"
        np.save(out / "waves" / name, y.astype(np.float16))
        rows.append({"slice_file_name": r.slice_file_name, "fold": int(r.fold), "classID": int(r.classID),
                     "class": meta.at[r.Index, "class"], "wave_file": name})
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    print(f"Done: {len(rows)} clips ({short} were shorter than 4 s and zero-padded) -> {out}")


if __name__ == "__main__":
    main()
