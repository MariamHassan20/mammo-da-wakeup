"""Lower bound 1, step 1: frozen features of the original (full, uncropped) images.

    python scripts/extract_features.py --manifest data/all.csv --encoder mammo_fm --out features/mammo_fm.npy

Each image is min-max normalised, resized (aspect kept, Lanczos) to the encoder's
native input size and zero-padded; features are saved in manifest order.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mammo_da.encoders import build_encoder  # noqa: E402
from mammo_da.preprocessing import load_image, render_frozen  # noqa: E402


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--encoder', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch_size', type=int, default=4)
    args = ap.parse_args()
    net, forward, spec = build_encoder(args.encoder, 'L0')
    net.cuda()
    mean = torch.tensor(spec['mean'], device='cuda')[None, :, None, None]
    std = torch.tensor(spec['std'], device='cuda')[None, :, None, None]
    paths = pd.read_csv(args.manifest, dtype=str).path.tolist()
    features = np.zeros((len(paths), spec['dim']), np.float32)
    for i in range(0, len(paths), args.batch_size):
        images = [render_frozen(load_image(p)[0], spec['input_hw']) for p in paths[i:i + args.batch_size]]
        x = torch.from_numpy(np.stack(images)).cuda().float()[:, None].expand(-1, 3, -1, -1) / 255
        with torch.autocast('cuda', dtype=torch.bfloat16):
            features[i:i + len(images)] = forward((x - mean) / std).float().cpu().numpy()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, features)
    print(f'saved {features.shape} to {args.out}')


if __name__ == '__main__':
    main()
