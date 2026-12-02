"""Render every image of a manifest with pipeline P0 or P1 into a uint16 cache.

    python scripts/build_cache.py --manifest data/vindr.csv --pipeline P1 --out cache/vindr_P1.npy

Row i of the cache corresponds to row i of the manifest.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mammo_da.preprocessing import CANVAS, load_image, render  # noqa: E402

ARGS = None


def work(row):
    image, valid, meta = load_image(row['path'])
    laterality = row.get('laterality') if isinstance(row.get('laterality'), str) else meta['laterality']
    aspect = float(row['pixel_aspect']) if 'pixel_aspect' in row and pd.notna(row['pixel_aspect']) else 1.0
    return render(image, valid, laterality, ARGS.pipeline, CANVAS, aspect)


def init(args):
    global ARGS
    ARGS = args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--pipeline', choices=['P0', 'P1'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    rows = pd.read_csv(args.manifest, dtype=str).to_dict('records')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cache = np.lib.format.open_memmap(args.out, mode='w+', dtype=np.uint16, shape=(len(rows), *CANVAS))
    with Pool(args.workers, initializer=init, initargs=(args,)) as pool:
        for i, image in enumerate(pool.imap(work, rows, chunksize=4)):
            cache[i] = image
    cache.flush()
    print(f'wrote {len(rows)} images to {args.out}')


if __name__ == '__main__':
    main()
