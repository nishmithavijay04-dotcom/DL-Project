"""Phase 4 prep - cache SONYC-UST v2.x as uint8 log-Mel images + multi-hot labels.

Expected input: data/raw/SONYC_UST/ containing annotations.csv and the (unzipped) audio folders.
Download from https://zenodo.org/record/3966543 (v2.3).

Labels: for each recording use the verified row (annotator_id == 0) if present, otherwise
the volunteers' vote (fraction of volunteers who tagged the class >= volunteer_vote_threshold).
Labels are CLIP-LEVEL (10 s): there are no timestamps in SONYC-UST.

Writes data/processed/classification/sonyc/{mels.npy, labels.npy, manifest.csv, meta.json}
  python scripts/prepare_sonyc.py [--limit 200]
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import load_config, resolve, save_json  # noqa: E402
from src.preprocessing.audio_loader import fix_length, load_audio, peak_normalize  # noqa: E402
from src.preprocessing.spectrogram import LogMelExtractor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="recordings per split (smoke tests)")
    ap.add_argument("--root", default=None, help="override sonyc.root from config.yaml")
    ap.add_argument("--out", default=None, help="override sonyc.processed from config.yaml")
    args = ap.parse_args()
    cfg = load_config()
    sc, sr = cfg["sonyc"], cfg["audio"]["sample_rate"]
    root, out = resolve(args.root or sc["root"]), resolve(args.out or sc["processed"])
    out.mkdir(parents=True, exist_ok=True)

    ann = pd.read_csv(root / "annotations.csv")
    coarse = [c for c in ann.columns if re.fullmatch(r"\d+_[A-Za-z\-]+_presence", c)]
    fine = [c for c in ann.columns if re.fullmatch(r"\d+-\d+_.+_presence", c)]
    cols = coarse if sc["label_level"] == "coarse" else fine
    names = [re.sub(r"^[\d\-]+_", "", c).replace("_presence", "") for c in cols]
    print(f"{sc['label_level']} level: {len(cols)} classes -> {names}")

    files = {p.name: p for p in root.rglob("*.wav")}
    print(f"found {len(files)} wav files under {root}")

    recs = []
    for fname, g in ann.groupby("audio_filename"):
        if fname not in files:
            continue
        gt = g[g["annotator_id"] == 0]
        vol = g[g["annotator_id"] > 0]
        if len(gt):
            lab = (gt[cols].mean().values >= 0.5).astype(np.float32)
        elif len(vol):
            lab = (vol[cols].mean().values >= sc["volunteer_vote_threshold"]).astype(np.float32)
        else:
            continue
        recs.append((fname, g["split"].iloc[0], g["sensor_id"].iloc[0], lab))
    manifest = pd.DataFrame([(a, b, c) for a, b, c, _ in recs], columns=["audio_filename", "split", "sensor_id"])
    labels = np.stack([r[3] for r in recs])
    if args.limit:
        keep = np.concatenate([np.where(manifest.split.values == s)[0][:args.limit] for s in ("train", "validate", "test")])
        manifest, labels = manifest.iloc[keep].reset_index(drop=True), labels[keep]
    print(manifest.split.value_counts().to_dict())

    extractor = LogMelExtractor.from_config(cfg)
    n = int(round(sc["clip_seconds"] * sr))
    frames = extractor.n_frames(n)
    mels = np.lib.format.open_memmap(out / "mels.npy", mode="w+", dtype=np.uint8,
                                     shape=(len(manifest), cfg["audio"]["n_mels"], frames))
    for i, fname in enumerate(tqdm(manifest.audio_filename, desc="log-Mel")):
        y = peak_normalize(fix_length(load_audio(files[fname], sr), n))
        with torch.no_grad():
            mels[i] = (extractor(torch.from_numpy(y))[0, 0].numpy() * 255).round().astype(np.uint8)
    mels.flush()
    np.save(out / "labels.npy", labels)
    manifest.to_csv(out / "manifest.csv", index=False)
    save_json({"classes": names, "label_level": sc["label_level"], "frames": frames}, out / "meta.json")
    print("Done ->", out)


if __name__ == "__main__":
    main()
