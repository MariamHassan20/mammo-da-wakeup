"""Lower bound 1, step 2: linear head on frozen features, trained on the labelled source.

    python scripts/linear_probe.py --manifest data/all.csv --features features/mammo_fm.npy \
        --task birads --source vindr --seed 0 --out runs/probe/mammo_fm_s0

Trains on source role=fit, selects the epoch on source role=selection
(exam-level AUROC), then writes predictions for every role=test set.
BI-RADS: 20 epochs, patience 8. Cancer: 15 epochs, patience 7, fixed class-mixture batches.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mammo_da.data import FixedClassMixtureSampler, aggregate, read_manifest  # noqa: E402
from mammo_da.metrics import metrics  # noqa: E402
from mammo_da.training import save_json, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--task', choices=['birads', 'cancer'], required=True)
    ap.add_argument('--source', required=True, help='dataset name of the labelled source')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(args.manifest, roles=['fit', 'selection', 'test'])
    feats = np.load(args.features, mmap_mode='r')
    source = manifest[manifest.dataset == args.source]
    fit, sel = source[source.role == 'fit'], source[source.role == 'selection']
    x_fit = torch.tensor(feats[fit.cache_row.to_numpy()], dtype=torch.float32)
    y_fit = torch.tensor(fit.label.to_numpy())
    x_sel = torch.tensor(feats[sel.cache_row.to_numpy()], dtype=torch.float32)
    k = 5 if args.task == 'birads' else 2
    epochs, patience = (20, 8) if args.task == 'birads' else (15, 7)

    head = torch.nn.Linear(x_fit.shape[1], k)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.)
    best, best_auc, best_epoch = None, -np.inf, -1
    sampler = FixedClassMixtureSampler(y_fit.numpy(), 32, max(1, len(fit) // 32), .3) if args.task == 'cancer' else None
    for epoch in range(epochs):
        if sampler is not None:
            batches = sampler
        else:
            order = np.random.permutation(len(fit))
            batches = [order[i:i + 32] for i in range(0, len(order), 32)]
        for b in batches:
            opt.zero_grad()
            torch.nn.functional.cross_entropy(head(x_fit[b]), y_fit[b]).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            opt.step()
        with torch.no_grad():
            units = aggregate(sel, head(x_sel).softmax(1).numpy(), args.task)
        auc = metrics(units.label, units.filter(regex=r'^p\d+$').to_numpy())[0]['auroc']
        if auc > best_auc:
            best_auc, best_epoch, best = auc, epoch, {n: v.clone() for n, v in head.state_dict().items()}
        if epoch - best_epoch >= patience:
            break
    head.load_state_dict(best)
    torch.save(best, out / 'head.pt')

    results = {}
    with torch.no_grad():
        for dataset, test in manifest[manifest.role == 'test'].groupby('dataset'):
            prob = head(torch.tensor(feats[test.cache_row.to_numpy()], dtype=torch.float32)).softmax(1).numpy()
            units = aggregate(test, prob, args.task)
            units.to_csv(out / f'{dataset}_predictions.csv', index=False)
            results[dataset] = metrics(units.label, units.filter(regex=r'^p\d+$').to_numpy())[0]
    save_json(out / 'results.json', dict(selected_epoch=best_epoch, source_selection_auroc=best_auc, test=results))
    print(results)


if __name__ == '__main__':
    main()
