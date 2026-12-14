"""Phase 3 - train Module A on UrbanSound8K (single-label: softmax + cross-entropy).

Examples
  python -m src.classification.train_urbansound8k                    # test fold 10, val fold 9
  python -m src.classification.train_urbansound8k --test-fold 3
  python -m src.classification.train_urbansound8k --cv               # all 10 folds (official protocol)
  python -m src.classification.train_urbansound8k --limit 20 --epochs 2   # quick smoke test
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.classification.cnn_model import build_classifier, save_classifier
from src.classification.dataset import UrbanSound8KDataset
from src.classification.engine import collect_logits, train_one_epoch
from src.common import get_device, load_config, resolve, save_json, set_seed
from src.evaluation.classification_metrics import plot_confusion_matrix, single_label_metrics
from src.preprocessing.spectrogram import LogMelExtractor


def run_fold(cfg: dict, test_fold: int, device, epochs=None, limit=None) -> dict:
    ccfg, acfg = cfg["classifier"], cfg["audio"]
    proc = resolve(cfg["urbansound8k"]["processed"])
    classes = cfg["urbansound8k"]["classes"]
    c2i = {c: i for i, c in enumerate(classes)}
    manifest = pd.read_csv(proc / "manifest.csv")
    val_fold = test_fold - 1 if test_fold > 1 else 10

    def subset(df):
        if limit:
            df = df.groupby("class", group_keys=False).apply(lambda g: g.head(limit))
        return df

    tr = subset(manifest[~manifest.fold.isin([test_fold, val_fold])])
    va = subset(manifest[manifest.fold == val_fold])
    te = subset(manifest[manifest.fold == test_fold])
    print(f"[fold {test_fold}] train={len(tr)} val={len(va)} (fold {val_fold}) test={len(te)}")

    wave_root = proc / "waves"
    mk = lambda df, train: DataLoader(
        UrbanSound8KDataset(df, wave_root, c2i, train=train, aug=ccfg["augment"] if train else None,
                            sample_rate=acfg["sample_rate"]),
        batch_size=ccfg["batch_size"], shuffle=train, num_workers=ccfg["num_workers"],
        drop_last=train and len(df) > ccfg["batch_size"])
    tr_loader, va_loader, te_loader = mk(tr, True), mk(va, False), mk(te, False)

    extractor = LogMelExtractor.from_config(cfg).to(device)
    to_input = lambda x: extractor(x)
    model_cfg = {"channels": ccfg["channels"], "hidden": ccfg["hidden"], "dropout": ccfg["dropout"], "pooling": "avg"}
    model = build_classifier(len(classes), model_cfg).to(device)

    weight = None
    if ccfg["use_class_weights"]:
        counts = np.bincount([c2i[c] for c in tr["class"]], minlength=len(classes)).astype(float)
        weight = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=ccfg["label_smoothing"])
    step_loss = lambda m, spec, y: criterion(m(spec), y)

    opt = torch.optim.AdamW(model.parameters(), lr=ccfg["lr"], weight_decay=ccfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    spec_aug = {"freq_mask": ccfg["augment"]["freq_mask"], "time_mask": ccfg["augment"]["time_mask"],
                "n_masks": ccfg["augment"]["n_masks"]}

    best_f1, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, (epochs or ccfg["epochs"]) + 1):
        tr_loss = train_one_epoch(model, tr_loader, to_input, step_loss, opt, device, spec_aug, desc=f"ep{epoch}")
        logits, y = collect_logits(model, va_loader, to_input, device)
        m = single_label_metrics(y.numpy(), logits.argmax(1).numpy(), classes)
        va_loss = criterion(logits.to(device), y.to(device)).item()
        sched.step(m["macro_f1"])
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                        "val_acc": m["accuracy"], "val_macro_f1": m["macro_f1"]})
        print(f"  epoch {epoch:02d}  train_loss={tr_loss:.3f}  val_loss={va_loss:.3f}  "
              f"val_acc={m['accuracy']:.3f}  val_macro_f1={m['macro_f1']:.3f}")
        if m["macro_f1"] > best_f1:
            best_f1, best_state, bad = m["macro_f1"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= ccfg["patience"]:
                print("  early stopping")
                break

    model.load_state_dict(best_state)
    logits, y = collect_logits(model, te_loader, to_input, device)
    metrics = single_label_metrics(y.numpy(), logits.argmax(1).numpy(), classes)
    metrics.update({"test_fold": test_fold, "val_fold": val_fold, "best_val_macro_f1": best_f1, "history": history})
    print(f"[fold {test_fold}] TEST accuracy={metrics['accuracy']:.3f} macro_f1={metrics['macro_f1']:.3f}")

    out_dir = resolve("models/classifier/urbansound8k") / f"fold{test_fold}"
    save_classifier(out_dir / "best.pt", model, classes, "single", model_cfg, acfg,
                    extra={"test_metrics": {k: metrics[k] for k in ("accuracy", "macro_f1")}})
    rep = resolve(cfg["paths"]["reports"])
    save_json(metrics, rep / "evaluation" / f"classifier_urbansound8k_fold{test_fold}.json")
    plot_confusion_matrix(metrics["confusion_matrix"], classes, rep / "figures" / f"confusion_urbansound8k_fold{test_fold}.png",
                          title=f"UrbanSound8K - test fold {test_fold}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--test-fold", type=int, default=10)
    ap.add_argument("--cv", action="store_true", help="run all 10 folds")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="max clips per class (smoke tests)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    device = get_device(args.device)
    print("device:", device)
    folds = range(1, 11) if args.cv else [args.test_fold]
    results = [run_fold(cfg, f, device, args.epochs, args.limit) for f in folds]
    if args.cv:
        acc = np.array([r["accuracy"] for r in results]); f1 = np.array([r["macro_f1"] for r in results])
        summary = {"accuracy_mean": acc.mean(), "accuracy_std": acc.std(), "macro_f1_mean": f1.mean(),
                   "macro_f1_std": f1.std(), "per_fold_accuracy": acc.tolist()}
        save_json(summary, resolve(cfg["paths"]["reports"]) / "evaluation" / "classifier_urbansound8k_cv_summary.json")
        print(f"10-fold CV: accuracy {acc.mean():.3f} +/- {acc.std():.3f}, macro-F1 {f1.mean():.3f} +/- {f1.std():.3f}")


if __name__ == "__main__":
    main()
