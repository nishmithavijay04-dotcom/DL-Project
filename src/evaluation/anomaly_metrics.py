"""Metrics for Module B. 'Positive' = anomalous (a class the autoencoder never saw)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def anomaly_report(normal_scores, abnormal_scores_by_class: dict, threshold: float, windows_per_hour: int = 1800) -> dict:
    normal = np.asarray(normal_scores)
    all_abn = np.concatenate([np.asarray(v) for v in abnormal_scores_by_class.values()]) \
        if abnormal_scores_by_class else np.array([])
    rep = {"threshold": float(threshold), "n_normal": int(len(normal)), "n_abnormal": int(len(all_abn))}
    if len(normal) and len(all_abn):
        y = np.r_[np.zeros(len(normal)), np.ones(len(all_abn))]
        s = np.r_[normal, all_abn]
        rep["roc_auc"] = float(roc_auc_score(y, s))
        rep["pr_auc"] = float(average_precision_score(y, s))
    fpr = float((normal > threshold).mean()) if len(normal) else float("nan")
    rep["false_positive_rate"] = fpr
    rep["est_false_alarms_per_hour"] = fpr * windows_per_hour      # assumes the audio is all 'normal'
    rep["recall_overall"] = float((all_abn > threshold).mean()) if len(all_abn) else float("nan")
    rep["per_class"] = {}
    for c, v in abnormal_scores_by_class.items():
        v = np.asarray(v)
        entry = {"n": int(len(v)), "recall_at_threshold": float((v > threshold).mean()), "mean_score": float(v.mean())}
        if len(normal) and len(v):
            entry["roc_auc_vs_normal"] = float(roc_auc_score(np.r_[np.zeros(len(normal)), np.ones(len(v))],
                                                              np.r_[normal, v]))
        rep["per_class"][c] = entry
    return rep
