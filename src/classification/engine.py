"""Tiny training helpers shared by the classifier and the autoencoder."""
from __future__ import annotations

import torch
from tqdm import tqdm

from src.preprocessing.augmentation import spec_augment


def train_one_epoch(model, loader, to_input, step_loss, optimizer, device, spec_aug=None, desc="train"):
    """step_loss(model, spec, y) -> scalar loss tensor."""
    model.train()
    total, n = 0.0, 0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x, y = x.to(device), y.to(device)
        spec = to_input(x)
        if spec_aug:
            spec = spec_augment(spec, **spec_aug)
        optimizer.zero_grad(set_to_none=True)
        loss = step_loss(model, spec, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += loss.item() * len(x)
        n += len(x)
    return total / max(n, 1)


@torch.no_grad()
def collect_logits(model, loader, to_input, device):
    """Run the model over a loader -> (logits [N,C], targets [N,...]) on CPU."""
    model.eval()
    outs, ys = [], []
    for x, y in loader:
        outs.append(model(to_input(x.to(device))).cpu())
        ys.append(y)
    return torch.cat(outs), torch.cat(ys)
