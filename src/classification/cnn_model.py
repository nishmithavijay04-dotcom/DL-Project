"""Module A model: a compact CNN that works on 1 x 128 x T log-Mel images.

Because of global pooling it accepts ANY number of frames T (4 s clips, 10 s clips...).
It returns raw logits: use softmax (single-label) or sigmoid (multi-label) outside.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, pool: bool):
        super().__init__()
        layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SoundCNN(nn.Module):
    def __init__(self, n_classes: int, channels=(32, 64, 128, 256), hidden: int = 128,
                 dropout: float = 0.4, pooling: str = "avg"):
        super().__init__()
        assert pooling in ("avg", "avgmax")
        blocks, c_in = [], 1
        for i, c in enumerate(channels):
            blocks.append(ConvBlock(c_in, c, pool=i < len(channels) - 1))   # last block: no pool
            c_in = c
        self.features = nn.Sequential(*blocks)
        self.pooling = pooling
        self.head = nn.Sequential(nn.Linear(c_in, hidden), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        v = f.mean(dim=(2, 3))
        if self.pooling == "avgmax":
            v = v + f.amax(dim=(2, 3))
        return self.head(v)


def build_classifier(n_classes: int, model_cfg: dict) -> SoundCNN:
    return SoundCNN(n_classes, tuple(model_cfg["channels"]), model_cfg["hidden"],
                    model_cfg["dropout"], model_cfg.get("pooling", "avg"))


def save_classifier(path, model, classes, mode, model_cfg, audio_cfg, extra=None):
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": list(classes), "mode": mode,
                "model_cfg": model_cfg, "audio_cfg": audio_cfg, **(extra or {})}, path)


def load_classifier(path, device="cpu"):
    """Returns (model.eval(), checkpoint_dict). checkpoint['mode'] is 'single' or 'multi'."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_classifier(len(ckpt["classes"]), ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt
