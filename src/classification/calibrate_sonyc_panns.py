"""Compare SONYC thresholds on cached embeddings without rerunning CNN14."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve
from torch import nn

from src.evaluation.classification_metrics import multilabel_metrics


def load_split(path, annotations, columns, head, expected_split):
    with np.load(path) as cached:
        features = torch.as_tensor(cached["features"], dtype=torch.float32)
        names = cached["names"].tolist()

    selected = annotations[(annotations.split == expected_split) & annotations.audio_filename.isin(names)]
    verified = selected[selected.annotator_id == 0].groupby("audio_filename")[columns].mean()
    volunteer = selected[selected.annotator_id > 0].groupby("audio_filename")[columns].mean()
    votes = volunteer.combine_first(verified)
    votes.update(verified)
    votes = votes.reindex(names)
    if votes.isna().any().any():
        raise ValueError(f"Missing {expected_split} annotations for one or more embeddings")
    with torch.inference_mode():
        probabilities = head(features).sigmoid().numpy()
    return (votes.to_numpy() >= 0.5).astype(int), probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["smoke_run"]:
        raise ValueError("Use the full-run checkpoint.")
    classes = checkpoint["classes"]
    head = nn.Sequential(nn.Linear(checkpoint["embedding_dim"], 256), nn.ReLU(),
                         nn.Dropout(0.3), nn.Linear(256, len(classes)))
    head.load_state_dict(checkpoint["state_dict"])
    head.eval()

    annotations = pd.read_csv(args.annotations)
    columns = [f"{i}_{name}_presence" for i, name in enumerate(classes, start=1)]
    baseline = np.asarray(checkpoint["thresholds"])
    val_y, val_p = load_split(args.validation, annotations, columns, head, "validate")
    test_y, test_p = load_split(args.test, annotations, columns, head, "test")

    candidate = baseline.copy()
    for i in range(len(classes)):
        y, p = val_y[:, i], val_p[:, i]
        original = p >= baseline[i]
        true_positives = int(y[original].sum())
        if not y.any() or not true_positives:
            continue
        precision_floor = true_positives / original.sum() - 0.05
        precision, recall, thresholds = precision_recall_curve(y, p)
        eligible = np.flatnonzero((precision[:-1] >= precision_floor)
                                  & (recall[:-1] > true_positives / y.sum()))
        if eligible.size:
            best = max(eligible, key=lambda j: (recall[j], precision[j]))
            candidate[i] = float(thresholds[best])

    report = {}
    for split, y, p in (("validation", val_y, val_p), ("test", test_y, test_p)):
        report[split] = {}
        for name, thresholds in (("baseline", baseline), ("higher_recall", candidate)):
            metrics = multilabel_metrics(y, p, thresholds, classes)
            predicted = p >= thresholds
            for i, label in enumerate(classes):
                metrics["per_class"][label]["false_positives"] = int((predicted[:, i] & (y[:, i] == 0)).sum())
            report[split][name] = metrics

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
