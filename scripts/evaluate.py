"""Score a trained checkpoint on a held-out target test set.

    python scripts/evaluate.py --ckpt runs/da/dmid_DeepCORAL_s0_adaptation/best.pt \
        --manifest data/dmid.csv --cache cache/dmid_P1.npy --task birads \
        --out results/dmid_DeepCORAL_s0_adaptation

Writes predictions.csv (one row per exam: p0..pk, label, patient_key),
metrics.json and per_class.csv. Decisions are argmax; nothing is tuned on the
test set.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mammo_da.data import load_cache, predict, read_manifest  # noqa: E402
from mammo_da.encoders import Classifier  # noqa: E402
from mammo_da.metrics import metrics  # noqa: E402
from mammo_da.training import save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--task', choices=['birads', 'cancer'], required=True)
    ap.add_argument('--encoder', default='mammo_fm')
    ap.add_argument('--role', default='test')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = Classifier(args.encoder, 5 if args.task == 'birads' else 2, 'L1').cuda()
    model.load_trainable_state(torch.load(args.ckpt, map_location='cpu', weights_only=True))
    frame = read_manifest(args.manifest, roles=[args.role])
    units = predict(model, frame, load_cache(args.cache), args.task)
    units.to_csv(out / 'predictions.csv', index=False)

    y, p = units.label.to_numpy(int), units.filter(regex=r'^p\d+$').to_numpy()
    summary, per_class = metrics(y, p)
    pd.DataFrame(per_class).to_csv(out / 'per_class.csv', index=False)
    save_json(out / 'metrics.json', summary)
    print({k: summary[k] for k in ('n', 'auroc', 'balanced_accuracy', 'macro_f1', 'brier', 'ece')})


if __name__ == '__main__':
    main()
