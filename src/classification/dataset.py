"""PyTorch datasets.

UrbanSound8KDataset : returns (waveform [T], class index). Waveforms are cached by
                      scripts/prepare_urbansound8k.py as 4 s float16 .npy files.
SonycDataset        : returns (log-Mel image [1,F,T], multi-hot vector). Images are cached
                      as uint8 by scripts/prepare_sonyc.py (saves ~4x disk space).
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.preprocessing.augmentation import colored_noise, mix_at_snr, peak_normalize_t, time_shift


class UrbanSound8KDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, wave_root, class_to_idx: dict, train: bool = False,
                 aug: dict | None = None, sample_rate: int = 22050):
        self.files = manifest["wave_file"].tolist()
        self.labels = [class_to_idx[c] for c in manifest["class"]]
        self.root = Path(wave_root)
        self.train = train
        self.aug = aug or {}
        self.sr = sample_rate

    def __len__(self):
        return len(self.files)

    def _wave(self, i: int) -> torch.Tensor:
        return torch.from_numpy(np.load(self.root / self.files[i]).astype(np.float32))

    def __getitem__(self, i):
        x = self._wave(i)
        if self.train and self.aug:
            x = time_shift(x, int(self.aug.get("time_shift_s", 0) * self.sr))
            if random.random() < self.aug.get("noise_prob", 0.0):
                lo, hi = self.aug.get("snr_db_range", [0, 20])
                snr = random.uniform(lo, hi)
                kind = random.choice(["white", "pink", "brown", "clip"])
                noise = self._wave(random.randrange(len(self.files))) if kind == "clip" \
                    else colored_noise(len(x), kind)
                x = mix_at_snr(x, noise, snr)
        return peak_normalize_t(x), self.labels[i]


class SonycDataset(Dataset):
    def __init__(self, mels: np.ndarray, labels: np.ndarray, indices):
        self.mels, self.labels, self.idx = mels, labels, np.asarray(indices)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = torch.from_numpy(np.asarray(self.mels[j], dtype=np.float32) / 255.0).unsqueeze(0)
        return x, torch.from_numpy(self.labels[j].astype(np.float32))
