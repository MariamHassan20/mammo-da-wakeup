"""Upper bound: target-supervised training (in-distribution reference).

Same encoder, P1 input and L1 scope as adaptation, but starting from the original
pretrained encoder with a fresh head and trained on labelled TARGET images.

1) tune  (seed 0): train on target role=fit, select epoch by lowest NLL on
   target role=selection, for each learning-rate candidate (0 or 1).
       python scripts/train_target.py --phase tune --candidate 0 ... --out runs/upper/dmid_tune0
2) refit (seeds 0-2): train on fit+selection with the chosen rate for the chosen
   number of epochs (pass them explicitly), then evaluate with scripts/evaluate.py.
       python scripts/train_target.py --phase refit --candidate 1 --epochs 7 --seed 2 ... --out runs/upper/dmid_s2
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
from mammo_da.training import clip, optimiser, save_json, selection_score, set_seed  # noqa: E402

LR_CANDIDATES = [dict(head=3e-4, encoder=3e-5), dict(head=1e-3, encoder=3e-5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['tune', 'refit'], required=True)
    ap.add_argument('--candidate', type=int, choices=[0, 1], default=0)
    ap.add_argument('--manifest', required=True, help='target manifest with role fit/selection/test')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--task', choices=['birads', 'cancer'], required=True)
    ap.add_argument('--encoder', default='mammo_fm')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = read_manifest(args.manifest, roles=['fit'] if args.phase == 'tune' else ['fit', 'selection'])
    sel = read_manifest(args.manifest, roles=['selection']) if args.phase == 'tune' else None
    cache = load_cache(args.cache)
    lr = LR_CANDIDATES[args.candidate]
    model = Classifier(args.encoder, 5 if args.task == 'birads' else 2, 'L1').cuda()
    steps = max(1, math.ceil(len(train) / 32))
    opt, sched = optimiser(model, lr['head'], lr['encoder'], 20 * steps)  # cosine always spans 20 epochs
    labels = train.label.to_numpy()
    sampler = FixedClassMixtureSampler(labels, 32, steps, .3) if args.task == 'cancer' else None

    best, history = -np.inf, []
    for epoch in range(args.epochs):
        model.train()
        np.random.seed(args.seed * 100000 + epoch)
        if args.task == 'cancer':
            batches = sampler
        else:
            order = np.random.permutation(len(train))
            batches = [order[i:i + 32] for i in range(0, len(order), 32)]
        for idx in batches:
            x = batch_images(cache, train.cache_row.iloc[idx])
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x)[0], torch.as_tensor(labels[idx], device='cuda')).backward()
            clip(model)
            opt.step()
            sched.step()
        if sel is not None:
            score, _ = selection_score(model, sel, cache, args.task, criterion='nll')
            history.append(dict(epoch=epoch, selection_nll=-score))
            print(history[-1], flush=True)
            if score > best:
                best = score
                torch.save(model.trainable_state(), out / 'best.pt')
    if sel is None:
        torch.save(model.trainable_state(), out / 'best.pt')
    save_json(out / 'run.json', dict(vars(args), lr=lr, history=history))


if __name__ == '__main__':
    main()
