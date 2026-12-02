"""Evaluation metrics.

All decisions are argmax; no threshold is fitted on target data.
AUROC: binary -> positive-class AUROC; multiclass -> macro one-vs-rest AUROC
over the classes present in the evaluated set.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, cohen_kappa_score,
                             confusion_matrix, f1_score, roc_auc_score)


def _div(a, b):
    return a / b if b else np.nan


def metrics(y, p, bins=10):
    """y: (n,) int labels; p: (n, k) probabilities. Returns (summary, per_class)."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    k = p.shape[1]
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=np.arange(k))
    support = cm.sum(1)
    present = np.flatnonzero(support)
    conf = p.max(1)

    brier = ((p - np.eye(k)[y]) ** 2).sum(1)
    nll = -np.log(p[np.arange(len(y)), y].clip(1e-12, 1))
    which = np.minimum((conf * bins).astype(int), bins - 1)
    ece = sum((which == b).mean() * abs((pred[which == b] == y[which == b]).mean() - conf[which == b].mean())
              for b in range(bins) if (which == b).any())

    per_class, aucs = [], []
    for j in range(k):
        tp = int(cm[j, j]); fn = int(support[j] - tp); fp = int(cm[:, j].sum() - tp); tn = len(y) - tp - fn - fp
        auc = roc_auc_score(y == j, p[:, j]) if tp + fn and tn + fp else np.nan
        if np.isfinite(auc):
            aucs.append(auc)
        per_class.append(dict(cls=j, support=tp + fn, sensitivity=_div(tp, tp + fn), specificity=_div(tn, tn + fp),
                              precision=_div(tp, tp + fp), npv=_div(tn, tn + fn), auroc=auc,
                              auprc=average_precision_score(y == j, p[:, j]) if tp + fn and tn + fp else np.nan))
    binary = k == 2 and len(present) == 2
    summary = dict(
        n=len(y), classes_present=len(present),
        auroc=roc_auc_score(y, p[:, 1]) if binary else (np.mean(aucs) if aucs else np.nan),
        balanced_accuracy=np.mean([cm[j, j] / support[j] for j in present]),
        accuracy=accuracy_score(y, pred),
        macro_f1=f1_score(y, pred, labels=present, average='macro', zero_division=0),
        brier=brier.mean(), nll=nll.mean(), ece=ece)
    if k == 2:
        summary.update(sensitivity=per_class[1]['sensitivity'], specificity=per_class[1]['specificity'],
                       auprc=per_class[1]['auprc'])
    else:
        summary.update(ordinal_mae=np.abs(y - pred).mean(),
                       quadratic_kappa=cohen_kappa_score(y, pred, labels=np.arange(k), weights='quadratic'))
    return summary, per_class

