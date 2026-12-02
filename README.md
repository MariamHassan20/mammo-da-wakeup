# A Wake-Up Call for Domain Adaptation Evaluation in Mammogram Classification

Code for the paper. It provides one evaluation protocol for unsupervised domain
adaptation (UDA) in mammography. Every adapted model is compared with a
**lower bound** (source-only), an **upper bound** (target-supervised) and a
**matched continuation control**: the same source model trained for the same
number of updates with the same source loss, but without target data. Only the
difference between an adapted model and its matched control measures the effect
of adaptation.

<p align="center"><img src="assets/method_overview.png" width="420" alt="Overview of the evaluation protocol"></p>

## Protocol

| Stage | Setting | Script |
|---|---|---|
| Data | Labelled source (VinDr-Mammo for BI-RADS, RSNA for cancer); external targets kept separate (never pooled or chained) | `scripts/build_cache.py` |
| 1. Lower bound, original images | 8 frozen encoders + linear head, source labels only | `extract_features.py`, `linear_probe.py` |
| 2. Lower bound, preprocessed images | Breast crop + orientation (P1); frozen (L0) or partial update (L1) | `train_source.py` |
| 3. Upper bound | Mammo-FM trained with target labels (in-distribution) | `train_target.py` |
| 4. Unsupervised DA | Deep CORAL, MMDA, DSAN, DANN, each with a matched continuation control | `train_da.py` |
| Evaluation | AUROC, balanced accuracy, F1, Brier, NLL, ECE, sensitivity/specificity on target test sets | `evaluate.py` |

Rules the code enforces:
* Target labels are never read during adaptation (target rows are loaded with label columns removed).
* Checkpoints are selected on **source** validation only (except the upper bound, which by definition uses target labels).
* Decisions use argmax; no threshold is fitted on target data.
* BI-RADS and cancer predictions are aggregated per examination.

## Installation

```bash
git clone <this repository> && cd mammo-da-wakeup
pip install -r requirements.txt
```

Mammo-FM and Mammo-CLIP use the custom EfficientNet of the
[Mammo-CLIP](https://github.com/batmanlab/Mammo-CLIP) code base. Point
`MAMMOCLIP_CODE` to the folder that contains `efficientnet_custom.py`:

```bash
export MAMMOCLIP_CODE=/path/to/Mammo-CLIP/<folder with efficientnet_custom.py>
```

Weights are downloaded from the Hugging Face Hub (`batmanLab/Mammo-FM`,
`shawn24/Mammo-CLIP`, `facebook/dinov3-vitb16-pretrain-lvd1689m`,
`microsoft/rad-dino`) or `timm`/`torchvision`. Some of these repositories require
accepting their licence on the Hub first.

## Data

The datasets are not redistributed. Download them from their providers and
write one manifest CSV per dataset as described in [`data/README.md`](data/README.md).

| Task | Source | Targets |
|---|---|---|
| BI-RADS (5 classes) | VinDr-Mammo | INbreast, DMID, BMCD, AISS, KAU-BCMD, CDD-CESM |
| Cancer (binary) | RSNA (site 2) | BCDR, CMMD, BMCD |

## Running the protocol

The commands below show one direction (VinDr → DMID, BI-RADS) and one seed.
The paper repeats each run with seeds 0, 1 and 2.

```bash
# 0. Pixel caches (P1 = breast crop + orientation; P0 = original geometry)
python scripts/build_cache.py --manifest data/vindr.csv --pipeline P1 --out cache/vindr_P1.npy
python scripts/build_cache.py --manifest data/dmid.csv  --pipeline P1 --out cache/dmid_P1.npy

# 1. Lower bound on original images: frozen encoder + linear head (repeat for each encoder)
python scripts/extract_features.py --manifest data/all.csv --encoder mammo_fm --out features/mammo_fm.npy
python scripts/linear_probe.py --manifest data/all.csv --features features/mammo_fm.npy \
    --task birads --source vindr --seed 0 --out runs/probe/mammo_fm_s0

# 2. Lower bound on preprocessed images (source model; also the starting point for step 4)
python scripts/train_source.py --manifest data/vindr.csv --cache cache/vindr_P1.npy --task birads \
    --encoder mammo_fm --depth L1 --lr_head 3e-4 --lr_encoder 3e-5 --seed 0 --out runs/source/s0

# 3. Upper bound: target-supervised (tune two learning rates on seed 0, then refit seeds 0-2)
python scripts/train_target.py --phase tune --candidate 0 --manifest data/dmid.csv --cache cache/dmid_P1.npy \
    --task birads --out runs/upper/dmid_tune0

# 4. Domain adaptation and its matched continuation control
for M in DeepCORAL MMDA DSAN DANN; do
  python scripts/train_da.py --arm adaptation --method $M --init runs/source/s0/best.pt --task birads --seed 0 \
      --source_manifest data/vindr.csv --source_cache cache/vindr_P1.npy \
      --target_manifest data/dmid.csv --target_cache cache/dmid_P1.npy --out runs/da/dmid_${M}_s0
  python scripts/train_da.py --arm control --method $M --init runs/source/s0/best.pt --task birads --seed 0 \
      --source_manifest data/vindr.csv --source_cache cache/vindr_P1.npy --out runs/da/control_${M}_s0
done

# 5. Evaluation on the target test set (adapted model and its matched control)
python scripts/evaluate.py --ckpt runs/da/dmid_DeepCORAL_s0/best.pt --manifest data/dmid.csv \
    --cache cache/dmid_P1.npy --task birads --out results/dmid_DeepCORAL_s0
python scripts/evaluate.py --ckpt runs/da/control_DeepCORAL_s0/best.pt --manifest data/dmid.csv \
    --cache cache/dmid_P1.npy --task birads --out results/dmid_control_DeepCORAL_s0
```

For the cancer task, use `--task cancer`, the RSNA manifest as source, and
`BCDR`/`CMMD`/`BMCD` as targets. The cancer runs use fixed class-mixture batches
(α = 0.3) instead of augmentation.

## Settings used in the paper

| | Value |
|---|---|
| Input | P1, 1024 × 768, uint16 cache |
| Backbone for DA, controls and upper bound | Mammo-FM (EfficientNet-B5), L1 partial update, BatchNorm statistics frozen |
| Optimiser | AdamW, weight decay 0, cosine decay over all updates, gradient clipping 1.0 |
| Epochs / batch | 20 / 32 source + 32 target images |
| Learning rates | BI-RADS source: grid {1e-3, 3e-4} (head) × {1e-5, 3e-5} (encoder), chosen on source validation at seed 0; selected 3e-4 / 3e-5. Cancer: 3e-4 / 3e-5 |
| Loss weights (source CE, alignment) | Deep CORAL 0.1013 / CORAL 4.23; MMDA 6.13 / CORAL 8.63, MMD 2.37, entropy 7.16; DSAN 1.76 / LMMD 1.59; DANN 9.74 / domain 5.43 |
| DANN | 3-layer discriminator (128 units), GRL coefficient 2/(1+e^(-10p))-1, Adam (β = 0.5, 0.99) |
| Selection | Best source-validation AUROC over epochs (earliest on ties) |
| Seeds | 0, 1, 2 |
| Frozen benchmark encoders | Mammo-FM, Mammo-CLIP, DINOv3-B, RAD-DINO, ViT-MAE-B, ConvNeXt V2-T, DINOv1-S, ImageNet EfficientNet-B0 |

The loss weights are fixed values inherited from previous work; none of them
were tuned on target labels.

## Repository layout

```
mammo_da/
  preprocessing.py   decoding, breast crop, orientation, P0/P1 rendering
  encoders.py        8 encoders, L1 partial-update scopes, classifier wrapper
  data.py            manifests, caches, exam-level aggregation, class-mixture sampler
  losses.py          Deep CORAL, MMDA, DSAN, DANN objectives and loss weights
  metrics.py         evaluation metrics
  training.py        optimiser, schedule, augmentation, checkpoint selection
scripts/             one script per protocol stage (see table above)
data/README.md       manifest format and dataset roles
```

## Citation

```bibtex
@inproceedings{wakeup_da_mammo,
  title     = {A Wake-Up Call for Domain Adaptation Evaluation in Mammogram Classification},
  author    = {Anonymous},
  year      = {2026}
}
```

## License

Code released under the MIT License (see `LICENSE`). Datasets and pretrained
weights remain under their own licences.
