"""Experiment 4 - robustness to background noise (SNR sweep).

Clean TEST-fold clips are mixed with noise at 20/10/5/0 dB SNR. Noise types: white, pink,
brown, and 'ambient' (air_conditioner / engine_idling clips from the TRAINING folds, a
stand-in for traffic hum). Results -> experiments/results/robustness_<task>.csv + .png

  python -m src.evaluation.robustness --task classifier --test-fold 10
  python -m src.evaluation.robustness --task anomaly    --test-fold 10
"""
from __future__ import annotations

import argparse
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.anomaly.detector import AnomalyDetector
from src.classification.cnn_model import load_classifier
from src.common import get_device, load_config, resolve, set_seed
from src.evaluation.anomaly_metrics import anomaly_report
from src.evaluation.classification_metrics import single_label_metrics
from src.preprocessing.augmentation import colored_noise, mix_at_snr, peak_normalize_t
from src.preprocessing.spectrogram import LogMelExtractor


def load_waves(df, root):
    return torch.stack([torch.from_numpy(np.load(root / f).astype(np.float32)) for f in df["wave_file"]])


def add_noise(waves, snr_db, kind, pool):
    if snr_db is None:
        return peak_normalize_t(waves)
    out = []
    for w in waves:
        noise = pool[random.randrange(len(pool))] if kind == "ambient" else colored_noise(len(w), kind)
        out.append(peak_normalize_t(mix_at_snr(w, noise, snr_db)))
    return torch.stack(out)


@torch.no_grad()
def batched(fn, x, device, bs=64):
    return torch.cat([fn(x[i:i + bs].to(device)).cpu() for i in range(0, len(x), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["classifier", "anomaly"], required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--test-fold", type=int, default=10)
    ap.add_argument("--snrs", type=float, nargs="+", default=[20, 10, 5, 0])
    ap.add_argument("--noise-types", nargs="+", default=["white", "pink", "brown", "ambient"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    device = get_device(args.device)
    proc = resolve(cfg["urbansound8k"]["processed"])
    root = proc / "waves"
    classes = cfg["urbansound8k"]["classes"]
    manifest = pd.read_csv(proc / "manifest.csv")
    extractor = LogMelExtractor.from_config(cfg).to(device)
    train_df = manifest[manifest.fold != args.test_fold]
    pool_df = train_df[train_df["class"].isin(["air_conditioner", "engine_idling"])].head(60)
    pool = list(load_waves(pool_df, root))
    conditions = [(None, "clean")] + [(s, k) for k in args.noise_types for s in args.snrs]
    rows = []

    if args.task == "classifier":
        ckpt = args.checkpoint or cfg["models"]["classifier"]
        model, meta = load_classifier(resolve(ckpt), device)
        te = manifest[manifest.fold == args.test_fold]
        waves = load_waves(te, root)
        y = np.array([classes.index(c) for c in te["class"]])
        for snr, kind in conditions:
            logits = batched(lambda x: model(extractor(x)), add_noise(waves, snr, kind, pool), device)
            m = single_label_metrics(y, logits.argmax(1).numpy(), classes)
            rows.append({"noise": kind, "snr_db": "clean" if snr is None else snr,
                         "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
            print(rows[-1])
        metric = "macro_f1"
    else:
        an = cfg["anomaly"]
        suffix = args.tag
        det = AnomalyDetector.from_files(resolve(cfg["models"]["anomaly"]).with_name(f"autoencoder{suffix}.pt"),
                                         resolve(cfg["models"]["anomaly_threshold"]).with_name(f"anomaly_threshold{suffix}.json"),
                                         device)
        te = manifest[manifest.fold == args.test_fold]
        normal = load_waves(te[te["class"].isin(an["normal_classes"])], root)
        abn = {c: load_waves(te[te["class"] == c], root) for c in an["abnormal_classes"] if (te["class"] == c).any()}
        score = lambda w: det.score(extractor(w.to(device)))[0]
        for snr, kind in conditions:
            n_s = score(add_noise(normal, snr, kind, pool))
            a_s = {c: score(add_noise(w, snr, kind, pool)) for c, w in abn.items()}
            r = anomaly_report(n_s, a_s, det.threshold, an["windows_per_hour"])
            rows.append({"noise": kind, "snr_db": "clean" if snr is None else snr, "roc_auc": r.get("roc_auc"),
                         "recall": r["recall_overall"], "fpr": r["false_positive_rate"],
                         "est_false_alarms_per_hour": r["est_false_alarms_per_hour"]})
            print(rows[-1])
        metric = "roc_auc"

    res = pd.DataFrame(rows)
    out = resolve("experiments/results")
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"robustness_{args.task}{args.tag}.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    clean = res[res.noise == "clean"][metric].iloc[0]
    for kind in args.noise_types:
        d = res[res.noise == kind]
        ax.plot(d["snr_db"].astype(float), d[metric], marker="o", label=kind)
    ax.axhline(clean, color="gray", ls="--", label="clean")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel(metric); ax.set_title(f"Robustness - {args.task}"); ax.legend()
    ax.invert_xaxis(); fig.tight_layout()
    fig.savefig(out / f"robustness_{args.task}{args.tag}.png", dpi=150)
    print("Saved to", out)


if __name__ == "__main__":
    main()
