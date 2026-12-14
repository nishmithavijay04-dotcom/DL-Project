"""Waveform -> log-Mel 'image' used by every CNN.

Output shape: [B, 1, n_mels, frames], values scaled to [0, 1].
For 4 s @ 22 050 Hz, hop 256 -> 345 frames, so the image is 1 x 128 x 345.

Scaling: dB relative to the loudest bin of that window, clipped to `top_db`, then
divided into [0, 1]. The reference level is never below `floor_db` (-20 dB = the -100 dB
silence floor + top_db), so a completely silent window maps to an all-zero image.
"""
from __future__ import annotations

import librosa
import torch
import torch.nn as nn


class LogMelExtractor(nn.Module):
    def __init__(self, sample_rate=22050, n_fft=1024, hop_length=256, n_mels=128,
                 fmin=0.0, fmax=None, top_db=80.0, floor_db=-20.0):
        super().__init__()
        self.n_fft, self.hop_length, self.top_db, self.floor_db = n_fft, hop_length, top_db, floor_db
        fb = librosa.filters.mel(sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
        self.register_buffer("mel_fb", torch.from_numpy(fb).float())          # [n_mels, n_fft/2+1]
        self.register_buffer("window", torch.hann_window(n_fft))

    @classmethod
    def from_config(cls, cfg: dict) -> "LogMelExtractor":
        a = cfg["audio"]
        return cls(a["sample_rate"], a["n_fft"], a["hop_length"], a["n_mels"],
                   a["fmin"], a["fmax"], a["top_db"])

    def n_frames(self, n_samples: int) -> int:
        return 1 + n_samples // self.hop_length

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav = wav.float()
        spec = torch.stft(wav, self.n_fft, self.hop_length, window=self.window,
                          center=True, pad_mode="reflect", return_complex=True)
        power = spec.abs().pow(2)                                              # [B, F, T]
        mel = torch.matmul(self.mel_fb, power)                                 # [B, n_mels, T]
        db = 10.0 * torch.log10(mel.clamp_min(1e-10))
        ref = db.amax(dim=(-2, -1), keepdim=True).clamp_min(self.floor_db)
        db = (db - ref).clamp_min(-self.top_db)
        return ((db + self.top_db) / self.top_db).unsqueeze(1)
