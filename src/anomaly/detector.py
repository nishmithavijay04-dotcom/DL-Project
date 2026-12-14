"""Inference wrapper: log-Mel image in -> anomaly score + flag out."""
from __future__ import annotations

import numpy as np
import torch

from src.anomaly.autoencoder import build_autoencoder, reconstruction_errors
from src.anomaly.scoring import aggregate
from src.common import load_json


class AnomalyDetector:
    def __init__(self, model, threshold: float, device="cpu", meta: dict | None = None, score_mode: str = "mean"):
        self.model, self.threshold, self.device = model.eval().to(device), float(threshold), device
        self.meta, self.score_mode = meta or {}, score_mode

    @classmethod
    def from_files(cls, checkpoint, threshold_file, device="cpu"):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        model = build_autoencoder(ckpt["model_cfg"])
        model.load_state_dict(ckpt["state_dict"])
        thr = load_json(threshold_file)
        return cls(model, thr["threshold"], device, meta=thr, score_mode=thr.get("score_mode", "mean"))

    @torch.no_grad()
    def frame_errors(self, spec: torch.Tensor, batch_size: int = 32) -> np.ndarray:
        """spec [N,1,F,T] -> per-frame reconstruction errors [N,T]."""
        out = []
        for i in range(0, len(spec), batch_size):
            x = spec[i:i + batch_size].to(self.device)
            out.append(reconstruction_errors(x, self.model(x))[1].cpu())
        return torch.cat(out).numpy()

    def score(self, spec: torch.Tensor, batch_size: int = 32):
        """Returns (clip scores [N] using self.score_mode, frame_errors [N,T])."""
        fe = self.frame_errors(spec, batch_size)
        return aggregate(fe, self.score_mode), fe

    def is_anomaly(self, scores: np.ndarray) -> np.ndarray:
        return scores > self.threshold
