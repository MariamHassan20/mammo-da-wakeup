"""Image decoding and the two input pipelines used in the paper.

P0  original images : full released image, per-image min-max intensity,
                      aspect-preserving resize, centred zero padding.
P1  preprocessed    : breast bounding-box crop, min-max recomputed inside the
                      crop, right breasts flipped to the left-breast convention,
                      aspect-preserving resize, top-left anchored zero padding.

Both pipelines write a lossless uint16 canvas of 1024 x 768 (H x W).
The frozen-encoder benchmark (lower bound 1) instead uses the full image at
each encoder's native input size (`render_frozen`).
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CANVAS = (1024, 768)  # (height, width)

PIPELINES = {
    'P0': dict(crop=False, flip=False, pad='centre'),
    'P1': dict(crop=True, flip=True, pad='top_left'),
}


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
def load_image(path):
    """Return (image in [0, 1] float32, valid-pixel mask, metadata dict).

    DICOM: modality LUT / rescale, pixel-padding mask, MONOCHROME1 inversion.
    Raster (PNG/JPEG/TIFF): RGB converted with BT.601 luminance weights.
    Intensities are min-max normalised over valid pixels of each image.
    """
    path = Path(path)
    meta = dict(laterality='', photometric='MONOCHROME2')
    if path.suffix.lower() in ('.dcm', '.dicom', ''):
        import pydicom
        from pydicom.pixels import apply_modality_lut
        ds = pydicom.dcmread(str(path))
        raw = ds.pixel_array
        if raw.ndim == 3:  # RGB secondary capture
            raw = raw[..., 0] if np.array_equal(raw[..., 0], raw[..., 1]) else raw @ np.array([.299, .587, .114])
        valid = np.ones(raw.shape, bool)
        if 'PixelPaddingValue' in ds:
            lo = float(ds.PixelPaddingValue)
            hi = float(ds.get('PixelPaddingRangeLimit', lo))
            valid = ~((raw >= min(lo, hi)) & (raw <= max(lo, hi)))
        image = apply_modality_lut(raw, ds).astype(np.float32)
        meta['photometric'] = str(ds.get('PhotometricInterpretation', 'MONOCHROME2'))
        meta['laterality'] = str(ds.get('ImageLaterality', ds.get('Laterality', '')))
    else:
        with Image.open(path) as im:
            image = np.asarray(im)
        if image.ndim == 3:
            image = image[..., :3].astype(np.float32) @ np.array([.299, .587, .114], np.float32)
        image = image.astype(np.float32)
        valid = np.ones(image.shape, bool)
    return minmax(image, valid, meta['photometric']), valid, meta


def minmax(image, valid, photometric='MONOCHROME2'):
    """Per-image min-max over valid pixels; invalid pixels are set to 0."""
    values = image[valid] if valid.any() else image.ravel()
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        raise ValueError('Constant image')
    out = np.clip((image - lo) / (hi - lo), 0, 1).astype(np.float32)
    if photometric == 'MONOCHROME1':
        out = 1 - out
    out[~valid] = 0
    return out


# --------------------------------------------------------------------------- #
# Breast crop
# --------------------------------------------------------------------------- #
def breast_box(image, max_side=1200):
    """Bounding box (x0, y0, x1, y1) of the largest bright component.

    Half-Otsu threshold clamped to 2-15 %, 3 % border break, 7x7 opening,
    largest connected component, 3 % margin. Raises ValueError on failure,
    in which case the caller keeps the full frame.
    """
    h, w = image.shape
    s = min(1., max_side / max(h, w))
    small = cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(np.rint(small * 255).astype(np.uint8), (5, 5), 0)
    otsu, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = max(.02, min(.15, .5 * otsu / 255))
    mask = (smooth > threshold * 255).astype(np.uint8)
    border = max(1, round(.03 * mask.shape[0]))
    mask[:border] = 0
    mask[-border:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        raise ValueError('No breast component')
    j = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, bw, bh, area = stats[j]
    if area < .02 * small.size:
        raise ValueError('Foreground too small')
    mx, my = .03 * w, .03 * h
    return (max(0, int(x / s - mx)), max(0, int(y / s - my)),
            min(w, int((x + bw) / s + mx)), min(h, int((y + bh) / s + my)))


# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
def render(image, valid, laterality='', pipeline='P1', canvas=CANVAS, pixel_aspect=1.0):
    """Render one decoded image to a uint16 canvas with pipeline P0 or P1.

    `pixel_aspect` = physical height / width of one input pixel. Use it when an
    export has been resampled anisotropically (e.g. a PNG export of a DICOM).
    """
    cfg = PIPELINES[pipeline]
    x, valid = image.copy(), valid.copy()
    if cfg['crop']:
        try:
            x0, y0, x1, y1 = breast_box(x)
            x, valid = x[y0:y1, x0:x1], valid[y0:y1, x0:x1]
            x = minmax(x, valid)
        except ValueError:
            pass  # keep the full frame
    if cfg['flip'] and str(laterality).upper().startswith('R'):
        x, valid = x[:, ::-1], valid[:, ::-1]
    H, W = canvas
    h, w = x.shape
    scale = min(H / (h * pixel_aspect), W / w)
    nh, nw = max(1, round(h * pixel_aspect * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if (nh < h and nw < w) else cv2.INTER_LINEAR
    resized = cv2.resize(np.ascontiguousarray(x, np.float32), (nw, nh), interpolation=interp)
    dy, dx = (0, 0) if cfg['pad'] == 'top_left' else ((H - nh) // 2, (W - nw) // 2)
    out = np.zeros((H, W), np.float32)
    out[dy:dy + nh, dx:dx + nw] = resized
    return np.rint(np.clip(out, 0, 1) * 65535).astype(np.uint16)


def render_frozen(image, size_hw):
    """Frozen-benchmark input: full image, Lanczos aspect-preserving resize to
    the encoder's native input size, centred zero padding, uint8."""
    H, W = size_hw
    h, w = image.shape
    s = min(H / h, W / w)
    nh, nw = round(h * s), round(w * s)
    small = np.asarray(Image.fromarray(np.rint(image * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.LANCZOS))
    out = np.zeros((H, W), np.uint8)
    dy, dx = (H - nh) // 2, (W - nw) // 2
    out[dy:dy + nh, dx:dx + nw] = small
    return out
