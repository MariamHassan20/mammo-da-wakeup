# Data

No images, labels or splits are distributed with this repository. Download each
dataset from its provider under its own licence, then write one manifest CSV per
dataset (or one combined CSV for the frozen benchmark).

## Manifest format

One row per image.

| column | meaning |
|---|---|
| `record_key` | unique image identifier |
| `patient_key` | patient identifier (use the exam id if patients are unknown) |
| `exam_key` | examination identifier; BI-RADS and cancer predictions are aggregated per exam |
| `dataset` | cohort name, e.g. `vindr`, `dmid` |
| `path` | image file (DICOM, PNG, JPEG or TIFF) |
| `laterality` | `L` or `R`; empty if unknown (then the DICOM header is used, otherwise no flip) |
| `role` | `fit`, `selection`, `adaptation` or `test` (see below) |
| `label` | BI-RADS 1-5 as 0-4, or cancer 0/1; empty when unlabelled |
| `pixel_aspect` | optional: physical height/width of one pixel for anisotropically resampled exports |

The pixel cache built by `scripts/build_cache.py` follows the row order of the
manifest it was built from, so pass the same manifest and cache to every script.

## Roles

| role | source dataset | target dataset |
|---|---|---|
| `fit` | training images | training images of the upper bound only |
| `selection` | validation for checkpoint selection | validation of the upper bound only |
| `adaptation` | – | unlabelled images seen by DA (labels removed on load) |
| `test` | in-distribution test | held-out evaluation, never used for training or selection |

Keep all images of a patient in one role. For targets, `adaptation` normally
covers the same images as the upper bound's `fit` + `selection`, so that both
use the same target training pool and the same test set.

## Datasets used in the paper

| Dataset | Country | Task | Role |
|---|---|---|---|
| VinDr-Mammo | Vietnam | BI-RADS | source |
| RSNA Screening Mammography (site 2) | Australia | cancer | source |
| INbreast | Portugal | BI-RADS | target |
| DMID | India | BI-RADS | target |
| BMCD | Cyprus | BI-RADS, cancer | target |
| AISS | Egypt | BI-RADS | target |
| KAU-BCMD | Saudi Arabia | BI-RADS | target |
| CDD-CESM (low-energy images) | Egypt | BI-RADS | target |
| BCDR | Portugal | cancer | target |
| CMMD | China | cancer | target |

See the paper for references, inclusion criteria and the split construction.
