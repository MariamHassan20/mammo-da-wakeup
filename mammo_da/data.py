"""Manifests, pixel caches, exam-level aggregation and the class-mixture sampler.

Manifest CSV (one row per image), required columns:
  record_key   unique image id
  patient_key  patient id (keep each patient in a single role)
  exam_key     examination id (BI-RADS / cancer predictions are aggregated per exam)
  dataset      cohort name
  path         image file (DICOM or raster)
  laterality   L / R (empty if unknown)
  role         fit | selection | test | adaptation  (see README)
  label        integer class (BI-RADS 1-5 -> 0-4, cancer 0/1); empty for unlabelled rows
Optional: pixel_aspect (physical row/column pixel ratio for resampled exports).
"""
import numpy as np
import pandas as pd
import torch

LABEL_COLUMNS = {'label', 'birads', 'cancer', 'diagnosis', 'density'}


def read_manifest(path, roles=None, unlabelled=False):
    frame = pd.read_csv(path, dtype={'record_key': str, 'patient_key': str, 'exam_key': str})
    frame['cache_row'] = np.arange(len(frame))
    if roles is not None:
        frame = frame[frame.role.isin(roles)].copy()
    if unlabelled:  # target data used for adaptation never carries labels
        frame = frame.drop(columns=list(LABEL_COLUMNS & set(frame.columns)))
    else:
        frame['label'] = frame.label.astype(int)
    return frame.reset_index(drop=True)


def load_cache(path):
    """uint16 memmap (N, 1024, 768), rows in manifest order (see scripts/build_cache.py)."""
    return np.load(path, mmap_mode='r')


def batch_images(cache, rows, device='cuda'):
    x = np.stack([cache[int(r)] for r in rows])
    return torch.from_numpy(x).to(device).float().div_(65535)[:, None]


def aggregate(frame, prob, task):
    """Exam-level predictions: per-class maximum over the exam's images, renormalised.
    Density is scored per image. Returns one row per unit with p0..p{k-1}."""
    key = 'record_key' if task == 'density' else 'exam_key'
    work = frame[['record_key', 'patient_key', 'exam_key', 'label']].copy()
    cols = [f'p{i}' for i in range(prob.shape[1])]
    work[cols] = prob
    out = work.groupby(key, sort=True).agg({**{c: 'max' for c in cols}, 'label': 'max', 'patient_key': 'first'}).reset_index()
    out[cols] = out[cols].div(out[cols].sum(axis=1), axis=0)
    return out


@torch.no_grad()
def predict(model, frame, cache, task, batch_size=32, device='cuda'):
    model.eval()
    probs = []
    for i in range(0, len(frame), batch_size):
        x = batch_images(cache, frame.cache_row.iloc[i:i + batch_size], device)
        probs.append(model(x)[0].softmax(1).float().cpu().numpy())
    return aggregate(frame, np.concatenate(probs), task)


class FixedClassMixtureSampler:
    """Batches with a fixed class composition (binary cancer task).

    Class weights = alpha * uniform + (1 - alpha) * empirical; each batch holds
    round(weight * batch_size) samples per class drawn cyclically from a
    per-epoch shuffle. Adapted from pytorch-balanced-sampler (khornlund).
    """

    def __init__(self, labels, batch_size=32, n_batches=None, alpha=.3):
        labels = np.asarray(labels)
        self.class_idx = [np.flatnonzero(labels == c) for c in np.unique(labels)]
        for pool in self.class_idx:  # initial shuffle, kept for identical RNG streams
            np.random.shuffle(pool)
        sizes = np.array([len(i) for i in self.class_idx])
        weights = alpha / len(sizes) + (1 - alpha) * sizes / sizes.sum()
        per_batch = np.round(weights * batch_size).astype(int)
        per_batch[np.argmax(per_batch)] += batch_size - per_batch.sum()
        self.per_batch = per_batch
        self.n_batches = n_batches or max(1, len(labels) // batch_size)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for pool in self.class_idx:
            np.random.shuffle(pool)
        start = np.zeros(len(self.class_idx), int)
        for _ in range(self.n_batches):
            batch = []
            for c, (pool, k) in enumerate(zip(self.class_idx, self.per_batch)):
                batch.extend(pool[i % len(pool)] for i in range(start[c], start[c] + k))
            start += self.per_batch
            np.random.shuffle(batch)
            yield np.asarray(batch)
