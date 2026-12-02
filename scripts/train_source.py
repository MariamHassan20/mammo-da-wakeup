"""Lower bound 2: source-only training on preprocessed (P0/P1) images.

    python scripts/train_source.py --manifest data/vindr.csv --cache cache/vindr_P1.npy \
        --task birads --encoder mammo_fm --depth L1 --lr_head 3e-4 --lr_encoder 3e-5 --seed 0 \
        --out runs/source/birads_mammo_fm_P1_L1_s0

Depth L0 trains the linear head only; L1 also updates the last encoder stage.
20 epochs, batch 32, AdamW (wd 0), cosine decay, gradient clipping 1.0.
The checkpoint is the epoch with the best source-selection AUROC (earliest on ties).
BI-RADS: random augmentation, plain shuffling.
Cancer : no augmentation, fixed class-mixture batches (alpha 0.3).
The checkpoint is the starting point of every adaptation and control run.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mammo_da.data import FixedClassMixtureSampler, batch_images, load_cache, read_manifest  # noqa: E402
from mammo_da.encoders import Classifier  # noqa: E402
from mammo_da.training import augment, clip, optimiser, save_json, selection_score, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True, help='source manifest with role fit/selection')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--task', choices=['birads', 'cancer'], required=True)
    ap.add_argument('--encoder', default='mammo_fm')
    ap.add_argument('--depth', choices=['L0', 'L1'], default='L1')
    ap.add_argument('--lr_head', type=float, default=3e-4)
    ap.add_argument('--lr_encoder', type=float, default=3e-5)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fit = read_manifest(args.manifest, roles=['fit'])
    sel = read_manifest(args.manifest, roles=['selection'])
    cache = load_cache(args.cache)
    model = Classifier(args.encoder, 5 if args.task == 'birads' else 2, args.depth).cuda()
    steps = math.ceil(len(fit) / 32) if args.task == 'birads' else max(1, len(fit) // 32)
    opt, sched = optimiser(model, args.lr_head, args.lr_encoder, steps * args.epochs)
    labels = fit.label.to_numpy()
    sampler = FixedClassMixtureSampler(labels, 32, steps, .3) if args.task == 'cancer' else None

    best, history = -np.inf, []
    for epoch in range(args.epochs):
        model.train()
        rng = np.random.default_rng([args.seed, epoch])
        if args.task == 'cancer':
            np.random.seed(args.seed * 100000 + epoch)
            batches = sampler
        else:
            order = rng.permutation(len(fit))
            batches = [order[i * 32:(i + 1) * 32] for i in range(steps)]
        for idx in batches:
            x = batch_images(cache, fit.cache_row.iloc[idx])
            if args.task == 'birads':
                x = augment(x, rng)
            y = torch.as_tensor(labels[idx], device='cuda')
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x)[0], y).backward()
            clip(model)
            opt.step()
            sched.step()
        score, units = selection_score(model, sel, cache, args.task)
        history.append(dict(epoch=epoch, source_selection_auroc=score))
        print(history[-1], flush=True)
        if score > best:
            best = score
            torch.save(model.trainable_state(), out / 'best.pt')
    save_json(out / 'run.json', dict(vars(args), history=history, best_source_selection_auroc=best))


if __name__ == '__main__':
    main()
