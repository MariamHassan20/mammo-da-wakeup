"""Unsupervised domain adaptation and its matched continuation control.

    # adaptation: source labels + unlabelled target images
    python scripts/train_da.py --arm adaptation --method DeepCORAL --init runs/source/.../best.pt \
        --source_manifest data/vindr.csv --source_cache cache/vindr_P1.npy \
        --target_manifest data/dmid.csv --target_cache cache/dmid_P1.npy \
        --task birads --seed 0 --out runs/da/dmid_DeepCORAL_s0_adaptation

    # matched continuation control: identical except that no target data are used
    python scripts/train_da.py --arm control --method DeepCORAL --init runs/source/.../best.pt \
        --source_manifest data/vindr.csv --source_cache cache/vindr_P1.npy \
        --task birads --seed 0 --out runs/da/DeepCORAL_s0_control

Both arms start from the same source checkpoint and share the encoder scope (L1),
optimiser, learning rates, number of updates, source batches, source-loss weight
and selection rule. The only difference is the target alignment term, so the
paired difference isolates the effect of adaptation from the effect of simply
training longer on the source.
Target images are read from rows with role=adaptation; their labels are never loaded.
Checkpoint selection uses source validation only.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mammo_da.data import FixedClassMixtureSampler, batch_images, load_cache, read_manifest  # noqa: E402
from mammo_da.encoders import Classifier  # noqa: E402
from mammo_da.losses import SETTINGS, Objective  # noqa: E402
from mammo_da.training import clip, optimiser, save_json, selection_score, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['adaptation', 'control'], required=True)
    ap.add_argument('--method', choices=list(SETTINGS), required=True)
    ap.add_argument('--init', required=True, help='source checkpoint from train_source.py')
    ap.add_argument('--source_manifest', required=True)
    ap.add_argument('--source_cache', required=True)
    ap.add_argument('--target_manifest')
    ap.add_argument('--target_cache')
    ap.add_argument('--task', choices=['birads', 'cancer'], required=True)
    ap.add_argument('--encoder', default='mammo_fm')
    ap.add_argument('--lr_head', type=float, default=3e-4)
    ap.add_argument('--lr_encoder', type=float, default=3e-5)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    adapt = args.arm == 'adaptation'
    if adapt and not (args.target_manifest and args.target_cache):
        ap.error('adaptation needs --target_manifest and --target_cache')
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fit = read_manifest(args.source_manifest, roles=['fit'])
    sel = read_manifest(args.source_manifest, roles=['selection'])
    cache = load_cache(args.source_cache)
    if adapt:
        target = read_manifest(args.target_manifest, roles=['adaptation'], unlabelled=True)
        target_cache = load_cache(args.target_cache)

    model = Classifier(args.encoder, 5 if args.task == 'birads' else 2, 'L1').cuda()
    model.load_trainable_state(torch.load(args.init, map_location='cpu', weights_only=True))
    objective = Objective(args.method, model.head.in_features).cuda()
    steps = math.ceil(len(fit) / 32) if args.task == 'birads' else max(1, len(fit) // 32)
    total = steps * args.epochs
    opt, sched = optimiser(model, args.lr_head, args.lr_encoder, total)
    disc_opt = (torch.optim.Adam(objective.parameters(), lr=args.lr_head, betas=(.5, .99))
                if adapt and args.method == 'DANN' else None)
    labels = fit.label.to_numpy()
    sampler = FixedClassMixtureSampler(labels, 32, steps, .3) if args.task == 'cancer' else None

    best, history, update = -np.inf, [], 0
    for epoch in range(args.epochs):
        model.train()
        if args.task == 'cancer':
            np.random.seed(args.seed * 100000 + epoch)
            batches = sampler
        else:
            order = np.random.default_rng([args.seed, epoch, 11]).permutation(len(fit))
            batches = [order[i * 32:(i + 1) * 32] for i in range(steps)]
        for idx in batches:
            x = batch_images(cache, fit.cache_row.iloc[idx])
            y = torch.as_tensor(labels[idx], device='cuda')
            xt = None
            if adapt:  # target batch: uniform sampling without replacement, independent RNG stream
                n = min(len(idx), len(target)) if args.task == 'birads' else 32
                t_idx = np.random.default_rng([args.seed, update, 97]).choice(len(target), n, replace=False)
                xt = batch_images(target_cache, target.cache_row.iloc[t_idx])
            opt.zero_grad(set_to_none=True)
            if disc_opt:
                disc_opt.zero_grad(set_to_none=True)
            loss, terms = objective(model, x, y, xt, update / max(total - 1, 1))
            loss.backward()
            clip(model)
            opt.step()
            if disc_opt:
                torch.nn.utils.clip_grad_norm_(objective.parameters(), 1.)
                disc_opt.step()
            sched.step()
            update += 1
        score, _ = selection_score(model, sel, cache, args.task)
        history.append(dict(epoch=epoch, source_selection_auroc=score, **terms))
        print(history[-1], flush=True)
        if score > best:
            best = score
            torch.save(model.trainable_state(), out / 'best.pt')
    save_json(out / 'run.json', dict(vars(args), weights=objective.w, updates=update, history=history,
                                     best_source_selection_auroc=best))


if __name__ == '__main__':
    main()
