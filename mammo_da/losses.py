"""The four unsupervised domain-adaptation objectives and the matched continuation.

Every method is trained as   loss = w_ce * CE(source) + sum_k w_k * term_k(source, target).
The matched continuation control uses the SAME source loss weight w_ce and the
same schedule, but no target data and no alignment term.

  DeepCORAL : CORAL distance of feature covariances (Sun & Saenko, 2016)
  MMDA      : CORAL + multi-kernel MMD + target conditional entropy (Rahman et al., 2020)
  DSAN      : local MMD with source labels / target soft pseudo-labels (Zhu et al., 2020)
  DANN      : domain discriminator with gradient reversal (Ganin et al., 2016)
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

# Loss weights (fixed; inherited, not tuned on target labels).
SETTINGS = {
    'DeepCORAL': dict(source_ce=0.1013, coral=4.23),
    'MMDA': dict(source_ce=6.13, coral=8.63, mmd=2.37, entropy=7.16),
    'DSAN': dict(source_ce=1.76, lmmd=1.59),
    'DANN': dict(source_ce=9.74, domain=5.43),
}


def coral(source, target):
    """||C_s - C_t||_F^2 / (4 d^2) with unbiased covariances."""
    s, t = source - source.mean(0), target - target.mean(0)
    diff = s.T @ s / (len(s) - 1) - t.T @ t / (len(t) - 1)
    return diff.square().sum() / (4 * source.shape[1] ** 2)


def _kernels(source, target):
    """Sum of five RBF kernels; bandwidth = mean pairwise distance (stop-gradient)."""
    x = torch.cat([source, target])
    d = (x[:, None] - x[None, :]).square().sum(-1)
    bandwidth = (d.detach().sum() / (len(x) * (len(x) - 1))).clamp_min(1e-8)
    return sum(torch.exp(-d / (bandwidth * 2. ** i)) for i in (-2, -1, 0, 1, 2))


def mmd(source, target):
    k, n = _kernels(source, target), len(source)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def lmmd(source, target, source_labels, target_prob):
    """Local MMD over classes present in both the source batch and the target pseudo-labels."""
    c = target_prob.shape[1]
    with torch.no_grad():
        s = F.one_hot(source_labels, c).to(source.dtype)
        t = target_prob.detach().to(source.dtype)
        active = (s.sum(0) > 0) & (F.one_hot(t.argmax(1), c).sum(0) > 0)
        count = max(int(active.sum()), 1)
        s = s / s.sum(0).clamp_min(1) * active
        t = t / t.sum(0).clamp_min(1e-12) * active
        ss, tt, st = s @ s.T / count, t @ t.T / count, s @ t.T / count
    if not active.any():
        return (source.sum() + target.sum()) * 0
    k, n = _kernels(source, target), len(source)
    return (ss * k[:n, :n]).sum() + (tt * k[n:, n:]).sum() - 2 * (st * k[:n, n:]).sum()


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


class Objective(nn.Module):
    """Call with target=None for the source-only continuation control."""

    def __init__(self, method, feature_dim, weights=None):
        super().__init__()
        self.method = method
        self.w = dict(weights or SETTINGS[method])
        if method == 'DANN':
            self.discriminator = nn.Sequential(nn.Linear(feature_dim, 128), nn.ReLU(),
                                               nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, model, source, labels, target=None, progress=0.):
        logits, fs = model(source)
        terms = {'source_ce': F.cross_entropy(logits, labels)}
        if target is not None:
            tl, ft = model(target)
            if self.method in ('DeepCORAL', 'MMDA'):
                terms['coral'] = coral(fs, ft)
            if self.method == 'MMDA':
                terms['mmd'] = mmd(fs, ft)
                terms['entropy'] = -(tl.softmax(1) * tl.log_softmax(1)).sum(1).mean()
            if self.method == 'DSAN':
                terms['lmmd'] = lmmd(fs, ft, labels, tl.softmax(1))
            if self.method == 'DANN':
                alpha = 2 / (1 + math.exp(-10 * progress)) - 1  # progress in [0, 1] over all updates
                ds = self.discriminator(_GradientReversal.apply(fs, alpha))
                dt = self.discriminator(_GradientReversal.apply(ft, alpha))
                terms['domain'] = (F.cross_entropy(ds, torch.ones(len(fs), dtype=torch.long, device=fs.device))
                                   + F.cross_entropy(dt, torch.zeros(len(ft), dtype=torch.long, device=ft.device)))
        loss = sum(self.w[k] * v for k, v in terms.items())
        return loss, {k: float(v.detach()) for k, v in terms.items()}
