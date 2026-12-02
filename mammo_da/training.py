"""Shared training utilities: seeding, optimiser/schedule, augmentation, selection."""
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import predict
from .metrics import metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def optimiser(model, lr_head, lr_encoder, total_updates):
    """AdamW (weight decay 0) with separate head/encoder rates; cosine decay over all updates."""
    groups = [dict(params=model.head.parameters(), lr=lr_head)]
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    if encoder_params:
        groups.append(dict(params=encoder_params, lr=lr_encoder))
    opt = torch.optim.AdamW(groups, weight_decay=0.)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: .5 * (1 + math.cos(math.pi * min(s, total_updates) / total_updates)))
    return opt, sched


def clip(model, *extra):
    params = [p for p in model.parameters() if p.requires_grad]
    for module in extra:
        params += list(module.parameters())
    torch.nn.utils.clip_grad_norm_(params, 1.0)


def augment(x, rng):
    """Source augmentation (BI-RADS source training only): rotation +-10 deg,
    scale 0.9-1.1, translation <= 5 %, contrast 0.9-1.1, brightness +-0.05."""
    n = len(x)
    ang, sc, tx, ty, con, bri = (torch.tensor(v, device=x.device, dtype=torch.float32) for v in (
        rng.uniform(-10, 10, n), rng.uniform(.9, 1.1, n), rng.uniform(-.05, .05, n),
        rng.uniform(-.05, .05, n), rng.uniform(.9, 1.1, n), rng.uniform(-.05, .05, n)))
    th = torch.deg2rad(ang)
    c, s = torch.cos(th) / sc, torch.sin(th) / sc
    asp = x.shape[-2] / x.shape[-1]
    m = torch.stack([torch.stack([c, -s * asp, -2 * tx], 1), torch.stack([s / asp, c, -2 * ty], 1)], 1)
    y = F.grid_sample(x, F.affine_grid(m, x.shape, align_corners=False), padding_mode='zeros', align_corners=False)
    return ((y - .5) * con[:, None, None, None] + .5 + bri[:, None, None, None]).clamp(0, 1)


def selection_score(model, frame, cache, task, criterion='auroc'):
    """Checkpoint-selection score on SOURCE validation (or target selection for the upper bound).
    Higher is better: AUROC, or negative NLL."""
    units = predict(model, frame, cache, task)
    p = units.filter(regex=r'^p\d+$').to_numpy()
    summary, _ = metrics(units.label.to_numpy(), p)
    return (summary['auroc'] if criterion == 'auroc' else -summary['nll']), units


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=float) + '\n')
