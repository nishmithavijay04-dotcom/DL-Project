"""Train a multi-label SONYC head on frozen PANNs CNN14 embeddings in Kaggle."""
from pathlib import Path
import copy
import json
import re
import subprocess
import sys
import tarfile

import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Start with up to 128 clips per official split. Set SMOKE=False for the full run.
SMOKE = True
ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
DATA = ROOT / "sonyc_data"
OUTPUT = ROOT / ("sonyc_smoke" if SMOKE else "sonyc_full")
BASE = "https://zenodo.org/records/3966543/files"
SPLITS = ("train", "validate", "test")
SECONDS = 10
SAMPLE_RATE = 32000


def download(url, target):
    if target.exists():
        return
    pending = target.with_suffix(target.suffix + ".part")
    subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(pending), url], check=True)
    pending.replace(target)


def prepare_data():
    DATA.mkdir(parents=True, exist_ok=True)
    download(f"{BASE}/annotations.csv", DATA / "annotations.csv")
    annotations = pd.read_csv(DATA / "annotations.csv")
    split_by_name = annotations.drop_duplicates("audio_filename").set_index("audio_filename")["split"]
    for index in (0, 18, *range(1, 18)):
        name = f"audio-{index}.tar.gz"
        marker = DATA / f".audio-{index}.complete"
        if not marker.exists():
            archive = DATA / name
            download(f"{BASE}/{name}", archive)
            with tarfile.open(archive) as source:
                source.extractall(DATA, filter="data")
            marker.touch()
            archive.unlink()
        if SMOKE:
            names = {path.name for path in DATA.rglob("*.wav")}
            counts = split_by_name[split_by_name.index.isin(names)].value_counts()
            if all(counts.get(split, 0) >= 128 for split in SPLITS):
                break


def read_labels():
    annotations = pd.read_csv(DATA / "annotations.csv")
    columns = [c for c in annotations if re.fullmatch(r"\d+_[\w-]+_presence", c)]
    if len(columns) != 8:
        raise ValueError(f"Expected eight SONYC coarse labels, found {columns}")
    classes = [c.split("_", 1)[1].removesuffix("_presence") for c in columns]
    audio = {path.name: path for path in DATA.rglob("*.wav")}
    records = {split: [] for split in SPLITS}
    for name, group in annotations.groupby("audio_filename"):
        split = group["split"].iloc[0]
        if split not in records:
            continue
        if name not in audio:
            if SMOKE:
                continue
            raise FileNotFoundError(name)
        verified = group[group["annotator_id"] == 0]
        votes = verified if len(verified) else group[group["annotator_id"] > 0]
        if votes.empty:
            raise ValueError(f"No annotations for {name}")
        labels = (votes[columns].mean().to_numpy() >= 0.5).astype(np.float32)
        records[split].append((audio[name], labels))
    if SMOKE:
        rng = np.random.default_rng(42)
        for split, rows in records.items():
            records[split] = [rows[i] for i in rng.permutation(len(rows))[:128]]
    if any(not rows for rows in records.values()):
        raise ValueError(f"Missing official splits: { {s: len(r) for s, r in records.items()} }")
    return classes, records


def load_wave(path):
    wave, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    wave = librosa.util.fix_length(wave, size=SECONDS * SAMPLE_RATE)
    peak = np.max(np.abs(wave))
    return wave * (0.95 / peak) if peak > 1e-8 else wave


def embeddings_for(split, rows, tagger):
    cache = OUTPUT / f"{split}_embeddings.npz"
    names = [path.name for path, _ in rows]
    if cache.exists():
        with np.load(cache) as stored:
            features = stored["features"] if stored["names"].tolist() == names else None
    else:
        features = None
    if features is None:
        batches = []
        for start in range(0, len(rows), 4):
            waves = np.stack([load_wave(path) for path, _ in rows[start:start + 4]])
            _, embeddings = tagger.inference(waves)
            batches.append(embeddings)
            if start % 400 == 0:
                print(f"{split}: embedded {min(start + 4, len(rows))}/{len(rows)}", flush=True)
        features = np.concatenate(batches)
        pending = cache.with_suffix(".tmp.npz")
        np.savez(pending, features=features, names=names)
        pending.replace(cache)
    return torch.from_numpy(features).float(), torch.from_numpy(np.stack([y for _, y in rows]))


def evaluate(head, data):
    x, y = data
    with torch.no_grad():
        head.eval()
        probabilities = head(x.cuda()).sigmoid().cpu().numpy()
    return y.numpy(), probabilities


def average_precision(y, probabilities):
    return [float(average_precision_score(y[:, i], probabilities[:, i])) if y[:, i].any() else None
            for i in range(y.shape[1])]


def train(datasets, classes):
    x, y = datasets["train"]
    head = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(256, len(classes))).cuda()
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)
    positives = y.sum(0)
    weight = ((len(y) - positives) / positives.clamp(min=1)).clamp(1, 20)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight.cuda())
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    best_ap = -1
    for epoch in range(2 if SMOKE else 20):
        head.train()
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(head(inputs.cuda()), targets.cuda())
            loss.backward()
            optimizer.step()
        val_y, val_p = evaluate(head, datasets["validate"])
        scores = [score for score in average_precision(val_y, val_p) if score is not None]
        score = float(np.mean(scores)) if scores else 0.0
        print(f"Epoch {epoch + 1}: validation mAP {score:.3f}", flush=True)
        if score > best_ap:
            best_ap, best_state = score, copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    val_y, val_p = evaluate(head, datasets["validate"])
    grid = np.linspace(0.05, 0.95, 19)
    thresholds = np.full(len(classes), 0.5)
    for i in range(len(classes)):
        if not positives[i]:
            thresholds[i] = 1.1
        elif val_y[:, i].any():
            scores = [
                precision_recall_fscore_support(val_y[:, i], val_p[:, i] >= t,
                                                average="binary", zero_division=0)[2]
                for t in grid
            ]
            thresholds[i] = grid[np.argmax(scores)]
    test_y, test_p = evaluate(head, datasets["test"])
    precision, recall, f1, support = precision_recall_fscore_support(
        test_y, test_p >= thresholds, average=None, zero_division=0)
    test_ap = average_precision(test_y, test_p)
    scores = [score for score in test_ap if score is not None]
    report = {
        "smoke_run": SMOKE, "validation_mAP": best_ap,
        "test_mAP": float(np.mean(scores)) if scores else None,
        "test_macro_f1": float(f1.mean()),
        "split_sizes": {split: len(data[1]) for split, data in datasets.items()},
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                   "f1": float(f1[i]), "AP": test_ap[i], "test_support": int(support[i]),
                   "train_support": int(positives[i]), "threshold": float(thresholds[i])}
            for i, name in enumerate(classes)
        },
    }
    torch.save({"state_dict": head.cpu().state_dict(), "classes": classes,
                "thresholds": thresholds.tolist(), "input_seconds": SECONDS,
                "sample_rate": SAMPLE_RATE, "embedding_dim": x.shape[1],
                "smoke_run": SMOKE}, OUTPUT / "panns_sonyc_head.pt")
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU accelerator in Notebook settings and restart the session.")
    torch.manual_seed(42)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "panns-inference==0.1.1"], check=True)
    checkpoint = Path.home() / "panns_data"
    checkpoint.mkdir(parents=True, exist_ok=True)
    download("https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv",
             checkpoint / "class_labels_indices.csv")
    download("https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth",
             checkpoint / "Cnn14_mAP=0.431.pth")
    prepare_data()
    classes, records = read_labels()
    print({split: len(rows) for split, rows in records.items()}, flush=True)
    from panns_inference import AudioTagging

    tagger = AudioTagging(checkpoint_path=str(checkpoint / "Cnn14_mAP=0.431.pth"), device="cuda")
    datasets = {split: embeddings_for(split, rows, tagger) for split, rows in records.items()}
    train(datasets, classes)


if __name__ == "__main__":
    main()
