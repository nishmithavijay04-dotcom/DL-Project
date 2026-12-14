"""PANNs (CNN14, pretrained on AudioSet, 527 sound classes) as AcousticGuard's sound-event classifier.

Replaces the 10-class UrbanSound8K CNN. It is still a plain CNN, and it is multi-label
(sigmoid), so overlapping street sounds can be reported together.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np

PANN_SR = 32000  # PANNs checkpoints expect 32 kHz audio

# Very generic parent labels add noise to the result list, so they are hidden.
GENERIC = {"Animal", "Domestic animals, pets", "Vehicle", "Music", "Sound effect", "Noise",
           "Inside, small room", "Inside, large room or hall", "Outside, urban or manmade",
           "Outside, rural or natural", "Silence", "Environmental noise", "Mechanisms", "Engine"}

# AudioSet label names that always raise a review alert.
DANGEROUS = {"Gunshot, gunfire", "Machine gun", "Fusillade", "Artillery fire", "Explosion",
             "Siren", "Civil defense siren", "Police car (siren)", "Ambulance (siren)",
             "Fire engine, fire truck (siren)", "Fire alarm", "Smoke detector, smoke alarm",
             "Car alarm", "Screaming", "Shatter"}


DATA_DIR = Path.home() / "panns_data"
LABELS_URL = "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"
CKPT_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
CKPT_MIN_BYTES = 3e8   # the real checkpoint is about 327 MB


def _fetch(url: str, dest: Path, min_bytes: int = 1) -> None:
    """Download with plain Python (panns_inference itself needs `wget`, which Windows lacks)."""
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    # Some servers (Zenodo) answer 403 to certain User-Agents, so try a few in turn.
    for ua in (None, "curl/8.4.0", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"):
        try:
            print(f"Downloading {dest.name} ... (one-time, please wait)", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": ua} if ua else {})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if tmp.stat().st_size < min_bytes:
                raise RuntimeError("download looks incomplete")
            os.replace(tmp, dest)
            return
        except Exception as e:   # noqa: BLE001
            last_err = e
            tmp.unlink(missing_ok=True)
    raise RuntimeError(
        f"Could not download {dest.name} ({last_err}).\n"
        f"Manual fix: open this link in your browser, then save the file as\n  {dest}\n  {url}")


def ensure_panns_files() -> None:
    _fetch(LABELS_URL, DATA_DIR / "class_labels_indices.csv")
    _fetch(CKPT_URL, DATA_DIR / "Cnn14_mAP=0.431.pth", int(CKPT_MIN_BYTES))


class PannsTagger:
    def __init__(self, device: str = "cpu"):
        ensure_panns_files()                                # must run BEFORE importing panns_inference
        from panns_inference import AudioTagging, labels
        self.at = AudioTagging(checkpoint_path=None, device=device)
        self.labels = list(labels)

    def tag_windows(self, windows: np.ndarray, sr: int, threshold: float = 0.25,
                    top_k: int = 3, batch: int = 16) -> list[list[tuple[str, float]]]:
        import librosa
        from src.preprocessing.audio_loader import peak_normalize
        out = []
        for i in range(0, len(windows), batch):
            x = np.stack([librosa.resample(peak_normalize(w), orig_sr=sr, target_sr=PANN_SR)
                          for w in windows[i:i + batch]]).astype(np.float32)
            probs, _ = self.at.inference(x)
            for p in probs:
                hits = [(self.labels[j], float(p[j])) for j in np.argsort(-p)[:15]
                        if p[j] >= threshold and self.labels[j] not in GENERIC]
                out.append(hits[:top_k])
        return out


def summarize(tags, starts_s, ends_s, max_sounds: int = 12):
    """Window-level tags -> one entry per detected sound (merged time ranges) + danger alerts."""
    per: dict[str, dict] = {}
    for i, hits in enumerate(tags):
        for lab, p in hits:
            d = per.setdefault(lab, {"idx": [], "probs": []})
            d["idx"].append(i); d["probs"].append(p)
    sounds, alerts = [], []
    for lab, d in per.items():
        runs, run = [], [d["idx"][0]]
        for i in d["idx"][1:]:
            if i == run[-1] + 1:
                run.append(i)
            else:
                runs.append(run); run = [i]
        runs.append(run)
        ranges = [[round(float(starts_s[r[0]]), 1), round(float(ends_s[r[-1]]), 1)] for r in runs]
        danger = lab in DANGEROUS
        sounds.append({"label": lab, "confidence": round(max(d["probs"]), 3), "windows": len(d["idx"]),
                       "ranges": ranges, "danger": danger})
        if danger:
            alerts += [{"kind": "danger", "start": a, "end": b, "text": f"Possible {lab}"} for a, b in ranges]
    sounds.sort(key=lambda s: -s["confidence"])
    return sounds[:max_sounds], alerts
