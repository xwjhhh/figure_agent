"""Deterministic check that a vectorized shape matches the human figure.

For each example box of the shape in the original figure:
  1. crop the box (with a small margin) and estimate the background color from
     the crop border;
  2. foreground = pixels that differ from the background;
  3. flood-fill the background from the border: whatever the fill cannot reach is
     the shape's solid silhouette (text inside a closed outline is filled in);
  4. a morphological opening removes thin connectors touching the shape;
  5. compare with the silhouette rendered from the shape description (IoU).

No model is involved, so a wrong vectorization is rejected reliably.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..shapes import ShapeDef, iou, silhouette


def crop_silhouette(img: Image.Image, bbox, pad: int = 6, fg_threshold: float = 20.0,
                    open_size: int = 5) -> np.ndarray | None:
    im = img.convert("RGB")
    x, y, w, h = bbox
    x0, y0 = max(0, int(x) - pad), max(0, int(y) - pad)
    x1, y1 = min(im.width, int(x + w) + pad), min(im.height, int(y + h) + pad)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    a = np.asarray(im.crop((x0, y0, x1, y1))).astype(np.float64)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, axis=0)
    fg = np.linalg.norm(a - bg, axis=-1) > fg_threshold
    m = Image.fromarray((fg * 255).astype(np.uint8), "L")
    canvas = Image.new("L", (m.width + 2, m.height + 2), 0)
    canvas.paste(m, (1, 1))
    ImageDraw.floodfill(canvas, (0, 0), 128, thresh=0)
    sil = np.asarray(canvas)[1:-1, 1:-1] != 128
    if open_size > 1:
        s_img = Image.fromarray((sil * 255).astype(np.uint8), "L")
        s_img = s_img.filter(ImageFilter.MinFilter(open_size)).filter(ImageFilter.MaxFilter(open_size))
        sil = np.asarray(s_img) > 127
    ys, xs = np.nonzero(sil)
    if len(xs) < 50:
        return None
    return sil[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]


def _boundary(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, constant_values=False)  # so edges on the crop border count
    img = Image.fromarray((padded * 255).astype(np.uint8), "L")
    inner = np.asarray(img.filter(ImageFilter.MinFilter(3))) > 127
    return (padded & ~inner)[1:-1, 1:-1]


def _dilate(mask: np.ndarray, size: int) -> np.ndarray:
    img = Image.fromarray((mask * 255).astype(np.uint8), "L")
    return np.asarray(img.filter(ImageFilter.MaxFilter(size))) > 127


def boundary_f(a: np.ndarray, b: np.ndarray, tol: int = 2) -> float:
    """F-score of boundary pixels matched within ``tol`` pixels."""
    ba, bb = _boundary(a), _boundary(b)
    if not ba.any() or not bb.any():
        return 0.0
    size = 2 * tol + 1
    prec = (bb & _dilate(ba, size)).sum() / bb.sum()
    rec = (ba & _dilate(bb, size)).sum() / ba.sum()
    return float(2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def strip_iou(a: np.ndarray, b: np.ndarray, frac: float = 0.2) -> float:
    """Worst IoU over the four border strips, where similar shapes differ."""
    h, w = a.shape
    kw, kh = max(2, int(w * frac)), max(2, int(h * frac))
    strips = [(slice(None), slice(0, kw)), (slice(None), slice(w - kw, w)),
              (slice(0, kh), slice(None)), (slice(h - kh, h), slice(None))]
    return float(min(iou(a[sl], b[sl]) for sl in strips))


def _tight(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return mask
    return mask[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]


def reference_silhouette(sd: ShapeDef, w: int, h: int) -> np.ndarray:
    """Shape silhouette normalized like a crop: tight bounds, resized to (w, h)."""
    ref = _tight(silhouette(sd, w, h))
    if ref.shape != (h, w):
        img = Image.fromarray((ref * 255).astype(np.uint8), "L").resize((w, h), Image.NEAREST)
        ref = np.asarray(img) > 127
    return ref


def verify_shape(sd: ShapeDef, img: Image.Image, examples: list) -> dict:
    ious, bfs, sts = [], [], []
    for bb in examples:
        sil = crop_silhouette(img, bb)
        if sil is None:
            continue
        h, w = sil.shape
        rendered = reference_silhouette(sd, w, h)
        ious.append(round(iou(sil, rendered), 4))
        bfs.append(round(boundary_f(sil, rendered), 4))
        sts.append(round(strip_iou(sil, rendered), 4))
    totals = [round(a + b + c, 4) for a, b, c in zip(ious, bfs, sts)]
    return {"ious": ious, "boundary_f": bfs, "strip_iou": sts, "totals": totals,
            "median_total": round(float(np.median(totals)), 4) if totals else 0.0,
            "median_strip": round(float(np.median(sts)), 4) if sts else 0.0,
            "median": round(float(np.median(ious)), 4) if ious else 0.0,
            "median_bf": round(float(np.median(bfs)), 4) if bfs else 0.0}
