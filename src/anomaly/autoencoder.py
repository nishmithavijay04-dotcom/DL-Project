"""Module B model: convolutional autoencoder with a REAL bottleneck.

Fix compared with the first blueprint: the old design ended the encoder at 256 x 8 x 21
(= 43 008 values) for a 44 160-value input, i.e. no compression, so it could simply copy
the input and would reconstruct anomalies perfectly. Here the encoder ends with a 1x1
convolution down to `latent_channels` (default 8) -> 8 x 8 x 22 = 1 408 values, ~31x smaller.

Any number of frames is accepted: the input is zero-padded to a multiple of 16 and the
output is cropped back, so 345 frames (4 s) work without special handling.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvAutoencoder(nn.Module):
    def __init__(self, channels=(32, 64, 128, 256), latent_channels: int = 8):
        super().__init__()
        self.down = 2 ** len(channels)
        enc, c_in = [], 1
        for c in channels:
            enc += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True), nn.MaxPool2d(2)]
            c_in = c
        self.encoder = nn.Sequential(*enc)
        self.to_latent = nn.Conv2d(c_in, latent_channels, 1)                      # the bottleneck
        self.from_latent = nn.Sequential(nn.Conv2d(latent_channels, c_in, 1), nn.BatchNorm2d(c_in), nn.ReLU(True))
        rev = list(channels[::-1])
        outs = rev[1:] + [1]
        dec = []
        for ci, co in zip(rev, outs):
            dec.append(nn.ConvTranspose2d(ci, co, 2, stride=2))                  # exact x2 upsampling
            if co != 1:
                dec += [nn.BatchNorm2d(co), nn.ReLU(True)]
        dec.append(nn.Sigmoid())                                                  # inputs live in [0, 1]
        self.decoder = nn.Sequential(*dec)

    def encode(self, x):
        T = x.shape[-1]
        pad = (-T) % self.down
        return self.to_latent(self.encoder(F.pad(x, (0, pad)) if pad else x))

    def forward(self, x):
        T = x.shape[-1]
        return self.decoder(self.from_latent(self.encode(x)))[..., :T]


def reconstruction_errors(x: torch.Tensor, x_hat: torch.Tensor):
    """Returns (per-sample MSE [B], per-frame MSE [B, T])."""
    sq = (x - x_hat).pow(2)
    return sq.mean(dim=(1, 2, 3)), sq.mean(dim=(1, 2))


def build_autoencoder(model_cfg: dict) -> ConvAutoencoder:
    return ConvAutoencoder(tuple(model_cfg["channels"]), model_cfg["latent_channels"])
