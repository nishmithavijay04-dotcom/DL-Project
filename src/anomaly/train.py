"""Phase 5 - train the autoencoder on NORMAL sounds only, choose the threshold, evaluate.

Normal / abnormal class lists come from config.yaml (anomaly.normal_classes / abnormal_classes).
  python -m src.anomaly.train                      # test fold 10, val fold 9
  python -m src.anomaly.train --noise-aug          # ablation: noise augmentation
  python -m src.anomaly.train --limit 20 --epochs 2   # smoke test
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.anomaly.autoencoder import build_autoencoder
from src.anomaly.scoring import aggregate
from src.classification.dataset import UrbanSound8KDataset
from src.classification.engine import train_one_epoch
from src.common import get_device, load_config, resolve, save_json, set_seed
from src.evaluation.anomaly_metrics import anomaly_report
from src.preprocessing.spectrogram import LogMelExtractor


@torch.no_grad()
def scores_for(model, loader, extractor, device, mode="mean"):
    """Clip scores from per-frame reconstruction errors, aggregated with `mode` (see scoring.py)."""
    model.eval()
    out = []
    for x, _ in loader:
        spec = extractor(x.to(device))
        out.append((spec - model(spec)).pow(2).mean(dim=(1, 2)).cpu())      # [B, T]
    return aggregate(torch.cat(out).numpy(), mode) if out else np.array([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--test-fold", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="max clips per class (smoke tests)")
    ap.add_argument("--noise-aug", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _noiseaug")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    device = get_device(args.device)
    an, acfg = cfg["anomaly"], cfg["audio"]
    proc = resolve(cfg["urbansound8k"]["processed"])
    classes = cfg["urbansound8k"]["classes"]
    c2i = {c: i for i, c in enumerate(classes)}
    normal, abnormal = an["normal_classes"], an["abnormal_classes"]
    assert not set(normal) & set(abnormal), "normal and abnormal lists must not overlap"

    manifest = pd.read_csv(proc / "manifest.csv")
    tf, vf = args.test_fold, (args.test_fold - 1 if args.test_fold > 1 else 10)

    def pick(df, cls):
        df = df[df["class"].isin(cls)]
        return df.groupby("class", group_keys=False).apply(lambda g: g.head(args.limit)) if args.limit else df

    tr = pick(manifest[~manifest.fold.isin([tf, vf])], normal)
    va_normal = pick(manifest[manifest.fold == vf], normal)
    te_normal = pick(manifest[manifest.fold == tf], normal)
    te_abn = {c: pick(manifest[manifest.fold == tf], [c]) for c in abnormal}
    print(f"normal train={len(tr)} val={len(va_normal)} | test normal={len(te_normal)} "
          f"abnormal={sum(len(v) for v in te_abn.values())}")

    aug = cfg["classifier"]["augment"] if (args.noise_aug or an["noise_augmentation"]) else None
    wave_root = proc / "waves"
    mk = lambda df, train: DataLoader(
        UrbanSound8KDataset(df, wave_root, c2i, train=train and aug is not None, aug=aug, sample_rate=acfg["sample_rate"]),
        batch_size=an["batch_size"], shuffle=train, num_workers=an["num_workers"])
    tr_loader = mk(tr, True)

    extractor = LogMelExtractor.from_config(cfg).to(device)
    model_cfg = {"channels": an["channels"], "latent_channels": an["latent_channels"]}
    model = build_autoencoder(model_cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=an["lr"])
    step_loss = lambda m, spec, y: torch.nn.functional.mse_loss(m(spec), spec)

    best, best_state, bad, hist = float("inf"), None, 0, []
    va_loader = mk(va_normal, False)
    for epoch in range(1, (args.epochs or an["epochs"]) + 1):
        tr_loss = train_one_epoch(model, tr_loader, lambda x: extractor(x), step_loss, opt, device, None, desc=f"ep{epoch}")
        va_loss = float(scores_for(model, va_loader, extractor, device).mean())
        hist.append({"epoch": epoch, "train_mse": tr_loss, "val_mse": va_loss})
        print(f"  epoch {epoch:02d}  train_mse={tr_loss:.5f}  val_mse(normal)={va_loss:.5f}")
        if va_loss < best:
            best, best_state, bad = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= an["patience"]:
                print("  early stopping"); break
    model.load_state_dict(best_state)

    # ---- threshold from VALIDATION normal clips only ----
    mode = an.get("score_mode", "mean")
    val_err = scores_for(model, va_loader, extractor, device, mode)
    threshold = float(np.percentile(val_err, an["threshold_percentile"]))
    print(f"threshold = {an['threshold_percentile']}th percentile of validation errors = {threshold:.5f}")

    # ---- evaluation on the test fold ----
    n_err = scores_for(model, mk(te_normal, False), extractor, device, mode)
    a_err = {c: scores_for(model, mk(df, False), extractor, device, mode) for c, df in te_abn.items() if len(df)}
    rep = anomaly_report(n_err, a_err, threshold, an["windows_per_hour"])
    rep.update({"history": hist, "normal_classes": normal, "abnormal_classes": abnormal, "test_fold": tf,
                "score_mode": mode, "noise_augmentation": aug is not None, "latent_channels": an["latent_channels"]})
    print(f"TEST ROC-AUC={rep.get('roc_auc', float('nan')):.3f}  recall@thr={rep['recall_overall']:.3f}  "
          f"FPR={rep['false_positive_rate']:.3f}  est. false alarms/hour={rep['est_false_alarms_per_hour']:.1f}")

    torch.save({"state_dict": model.state_dict(), "model_cfg": model_cfg, "audio_cfg": acfg},
               resolve(cfg["models"]["anomaly"]).with_name(f"autoencoder{args.tag}.pt"))
    save_json({"threshold": threshold, "percentile": an["threshold_percentile"], "score_mode": mode,
               "val_error_mean": float(val_err.mean()), "val_error_max": float(val_err.max()),
               "normal_classes": normal, "n_val": int(len(val_err))},
              resolve(cfg["models"]["anomaly_threshold"]).with_name(f"anomaly_threshold{args.tag}.json"))
    save_json(rep, resolve(cfg["paths"]["reports"]) / "evaluation" / f"anomaly_urbansound8k_fold{tf}{args.tag}.json")


if __name__ == "__main__":
    main()
