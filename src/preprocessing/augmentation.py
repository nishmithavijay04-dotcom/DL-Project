"""Training-time augmentation (waveform level + SpecAugment) and noise mixing."""
from __future__ import annotations

import random

import torch


def peak_normalize_t(x: torch.Tensor, peak: float = 0.95, eps: float = 1e-8) -> torch.Tensor:
    m = x.abs().amax(dim=-1, keepdim=True)
    return torch.where(m > eps, x / m.clamp_min(eps) * peak, x)


def time_shift(x: torch.Tensor, max_shift: int) -> torch.Tensor:
    if max_shift <= 0:
        return x
    return torch.roll(x, random.randint(-max_shift, max_shift), dims=-1)


def colored_noise(n: int, color: str = "white") -> torch.Tensor:
    """white (flat), pink (1/f power) or brown (1/f^2 power) noise."""
    w = torch.randn(n)
    if color == "white":
        return w
    spec = torch.fft.rfft(w)
    f = torch.arange(spec.numel()).clamp_min(1).float()
    exponent = {"pink": 0.5, "brown": 1.0}[color]
    return torch.fft.irfft(spec / f.pow(exponent), n=n)


def mix_at_snr(clean: torch.Tensor, noise: torch.Tensor, snr_db: float) -> torch.Tensor:
    """clean + scaled noise so that 10*log10(P_clean / P_noise) == snr_db."""
    pc = clean.pow(2).mean().clamp_min(1e-12)
    pn = noise.pow(2).mean().clamp_min(1e-12)
    scale = torch.sqrt(pc / (pn * 10.0 ** (snr_db / 10.0)))
    return clean + scale * noise


def spec_augment(spec: torch.Tensor, freq_mask: int = 16, time_mask: int = 40, n_masks: int = 2) -> torch.Tensor:
    """SpecAugment on a batch [B,1,F,T]: random frequency and time stripes set to 0 (silence)."""
    out = spec.clone()
    B, _, F, T = out.shape
    for b in range(B):
        for _ in range(n_masks):
            if freq_mask > 0:
                w = random.randint(0, freq_mask)
                f0 = random.randint(0, max(F - w, 0))
                out[b, :, f0:f0 + w, :] = 0.0
            if time_mask > 0:
                w = random.randint(0, time_mask)
                t0 = random.randint(0, max(T - w, 0))
                out[b, :, :, t0:t0 + w] = 0.0
    return out
