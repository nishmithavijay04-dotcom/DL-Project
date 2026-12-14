"""Phase 4 - train Module A on SONYC-UST (multi-label: sigmoid + BCE, clip-level labels).

Uses the official splits (train / validate / test). Run scripts/prepare_sonyc.py first.
  python -m src.classification.train_sonyc
  python -m src.classification.train_sonyc --epochs 2 --limit 200     # smoke test
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from src.classification.cnn_model import build_classifier, save_classifier
from src.classification.dataset import SonycDataset
from src.classification.engine import collect_logits, train_one_epoch
from src.common import get_device, load_config, load_json, resolve, save_json, set_seed
from src.evaluation.classification_metrics import multilabel_metrics, tune_thresholds


def macro_ap(y, p):
    aps = [average_precision_score(y[:, c], p[:, c]) for c in range(y.shape[1]) if y[:, c].sum() > 0]
    return float(np.mean(aps)) if aps else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="max recordings per split (smoke tests)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    device = get_device(args.device)
    ccfg, acfg = cfg["classifier"], cfg["audio"]
    proc = resolve(cfg["sonyc"]["processed"])
    meta = load_json(proc / "meta.json")
    classes = meta["classes"]
    manifest = pd.read_csv(proc / "manifest.csv")
    mels = np.load(proc / "mels.npy", mmap_mode="r")
    labels = np.load(proc / "labels.npy")

    def idx(split):
        i = np.where(manifest["split"].values == split)[0]
        return i[: args.limit] if args.limit else i
    tr_i, va_i, te_i = idx("train"), idx("validate"), idx("test")
    print(f"train={len(tr_i)} val={len(va_i)} test={len(te_i)} classes={len(classes)}")

    mk = lambda ii, train: DataLoader(SonycDataset(mels, labels, ii), batch_size=ccfg["batch_size"], shuffle=train,
                                      num_workers=ccfg["num_workers"])
    tr_loader, va_loader, te_loader = mk(tr_i, True), mk(va_i, False), mk(te_i, False)

    model_cfg = {"channels": ccfg["channels"], "hidden": ccfg["hidden"], "dropout": ccfg["dropout"],
                 "pooling": ccfg["sonyc_pooling"]}
    model = build_classifier(len(classes), model_cfg).to(device)

    pos = labels[tr_i].sum(0)
    neg = len(tr_i) - pos
    pos_weight = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1.0, 20.0), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    step_loss = lambda m, spec, y: criterion(m(spec), y)
    to_input = lambda x: x                                   # images are already log-Mel

    opt = torch.optim.AdamW(model.parameters(), lr=ccfg["lr"], weight_decay=ccfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    spec_aug = {"freq_mask": ccfg["augment"]["freq_mask"], "time_mask": ccfg["augment"]["time_mask"],
                "n_masks": ccfg["augment"]["n_masks"]}

    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, (args.epochs or ccfg["epochs"]) + 1):
        tr_loss = train_one_epoch(model, tr_loader, to_input, step_loss, opt, device, spec_aug, desc=f"ep{epoch}")
        logits, y = collect_logits(model, va_loader, to_input, device)
        v_map = macro_ap(y.numpy(), torch.sigmoid(logits).numpy())
        sched.step(v_map)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_mAP": v_map})
        print(f"  epoch {epoch:02d}  train_loss={tr_loss:.3f}  val_mAP={v_map:.3f}")
        if v_map > best:
            best, best_state, bad = v_map, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= ccfg["patience"]:
                print("  early stopping"); break

    model.load_state_dict(best_state)
    v_logits, v_y = collect_logits(model, va_loader, to_input, device)
    thresholds = tune_thresholds(v_y.numpy(), torch.sigmoid(v_logits).numpy())   # tuned on VALIDATION only
    t_logits, t_y = collect_logits(model, te_loader, to_input, device)
    metrics = multilabel_metrics(t_y.numpy(), torch.sigmoid(t_logits).numpy(), thresholds, classes)
    metrics.update({"best_val_mAP": best, "history": history})
    print(f"TEST  mAP={metrics['mAP']:.3f}  macro_F1={metrics['macro_f1']:.3f}  micro_F1={metrics['micro_f1']:.3f}")

    out = resolve("models/classifier/sonyc/best.pt")
    save_classifier(out, model, classes, "multi", model_cfg, acfg,
                    extra={"thresholds": thresholds.tolist(), "input_seconds": cfg["sonyc"]["clip_seconds"]})
    save_json(metrics, resolve(cfg["paths"]["reports"]) / "evaluation" / "classifier_sonyc.json")


if __name__ == "__main__":
    main()
