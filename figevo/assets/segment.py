"""Segmentation of a human figure into candidate regions (masks).

Segmenters
  SamApiSegmenter     your SAM service (automatic mask generation) over HTTP. The
                      request/response format is documented on the class; adapt
                      ``_request`` / ``_parse`` if your service differs.
  ComponentSegmenter  local fallback without any model: filled regions and regions
                      enclosed by outlines. Good enough for tests and for clean
                      vector-style figures; use SAM for real data.

Masks carry exact pixel extents, so element boxes come from pixels, not from the
vision model's estimate. Results are cached per paper (masks.json + masks.npz).
"""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

from ..extract.colors import srgb_to_lab


@dataclass
class Mask:
    id: int
    bbox: list                      # [x, y, w, h] in original image pixels
    area: int
    score: float = 1.0
    source: str = ""
    mask: np.ndarray | None = field(default=None, repr=False)   # bool, cropped to bbox

    def to_dict(self) -> dict:
        return {"id": self.id, "bbox": [round(v, 1) for v in self.bbox], "area": self.area,
                "score": round(self.score, 4), "source": self.source}


class Segmenter:
    name = "?"

    def segment(self, img: Image.Image) -> list[Mask]:  # pragma: no cover
        raise NotImplementedError


# ---------------------------------------------------------------------------
# SAM over HTTP
# ---------------------------------------------------------------------------
class SamApiSegmenter(Segmenter):
    """Calls an automatic-mask-generation endpoint.

    Request  POST <url>  JSON {"image": "<base64 PNG>", **params}
             header Authorization: Bearer $<api_key_env> (if set)
    Response JSON {"masks": [{"bbox": [x, y, w, h],             # XYWH, pixels
                              "segmentation": <mask>,          # see below
                              "score": 0.97}, ...]}
             <mask> is one of
               {"size": [h, w], "counts": [int, ...]}          uncompressed COCO RLE
               {"size": [h, w], "counts": "<string>"}          compressed COCO RLE
               {"png": "<base64 PNG, full image size>"}        binary mask image
    This matches what SAM's SamAutomaticMaskGenerator returns (output_mode
    "uncompressed_rle" or "coco_rle") when wrapped in a small web service.
    """
    name = "sam_api"

    def __init__(self, url: str, api_key_env: str = "SAM_API_KEY", timeout: float = 300.0,
                 params: dict | None = None):
        self.url = url
        self.key = os.environ.get(api_key_env, "")
        self.timeout = timeout
        self.params = dict(params or {})

    def _request(self, png: bytes) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        r = requests.post(self.url, headers=headers, timeout=self.timeout,
                          json={"image": base64.b64encode(png).decode(), **self.params})
        if r.status_code != 200:
            raise RuntimeError(f"SAM API HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def _parse(self, data: dict, size: tuple[int, int]) -> list[Mask]:
        W, H = size
        out = []
        for i, m in enumerate(data.get("masks", [])):
            full = decode_mask(m.get("segmentation", m), (H, W))
            if full is None or not full.any():
                continue
            ys, xs = np.nonzero(full)
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            out.append(Mask(i + 1, [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                            int(full.sum()), float(m.get("score", m.get("predicted_iou", 1.0))),
                            self.name, full[y0:y1, x0:x1]))
        return out

    def segment(self, img: Image.Image) -> list[Mask]:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return self._parse(self._request(buf.getvalue()), img.size)


def _rle_string_to_counts(s: str) -> list[int]:
    """Decode pycocotools' compressed RLE string."""
    counts, p, m = [], 0, 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if m > 2:
            x += counts[m - 2]
        counts.append(x)
        m += 1
    return counts


def decode_mask(seg: dict, shape: tuple[int, int]) -> np.ndarray | None:
    H, W = shape
    if "png" in seg:
        im = Image.open(io.BytesIO(base64.b64decode(seg["png"]))).convert("L")
        if im.size != (W, H):
            im = im.resize((W, H), Image.NEAREST)
        return np.asarray(im) > 127
    if "counts" in seg:
        h, w = seg.get("size", [H, W])
        counts = seg["counts"]
        if isinstance(counts, str):
            counts = _rle_string_to_counts(counts)
        flat = np.zeros(h * w, dtype=bool)
        pos, val = 0, False
        for c in counts:
            if val:
                flat[pos:pos + c] = True
            pos += c
            val = not val
        m = flat.reshape((w, h)).T          # COCO RLE is column-major
        if (h, w) != (H, W):
            m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
        return m
    return None


# ---------------------------------------------------------------------------
# local fallback
# ---------------------------------------------------------------------------
def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected components via run-length union-find (no SciPy needed)."""
    H, W = mask.shape
    labels = np.zeros((H, W), dtype=np.int32)
    parent = [0]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    prev_runs: list[tuple[int, int, int]] = []
    for y in range(H):
        row = mask[y]
        if not row.any():
            prev_runs = []
            continue
        d = np.diff(np.concatenate(([0], row.view(np.int8), [0])))
        starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        runs = []
        j = 0
        for s, e in zip(starts, ends):
            lab = 0
            while j < len(prev_runs) and prev_runs[j][1] < s:
                j += 1
            k = j
            while k < len(prev_runs) and prev_runs[k][0] <= e:
                pl = find(prev_runs[k][2])
                if lab == 0:
                    lab = pl
                elif pl != lab:
                    a, b = sorted((lab, pl))
                    parent[b] = a
                    lab = a
                k += 1
            if lab == 0:
                lab = len(parent)
                parent.append(lab)
            labels[y, s:e] = lab
            runs.append((s, e, lab))
        prev_runs = runs
    roots = np.array([find(i) for i in range(len(parent))], dtype=np.int32)
    if len(roots) <= 1:
        return labels, 0
    uniq, inv = np.unique(roots[1:], return_inverse=True)
    remap = np.concatenate(([0], inv + 1)).astype(np.int32)
    return remap[labels], len(uniq)


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    out = m.copy()
    for _ in range(r):
        p = np.pad(out, 1)
        out = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] \
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
    return out


def _erode(m: np.ndarray, r: int) -> np.ndarray:
    return ~_dilate(~m, r)


class ComponentSegmenter(Segmenter):
    """Regions without a model: (a) solid parts that survive a small opening (filled
    boxes, pictures, icons), (b) regions enclosed by outlines (outline-only boxes)."""
    name = "components"

    def __init__(self, max_side: int = 1000, sep: float = 12.0, open_r: int = 2, min_px: int = 60):
        self.max_side, self.sep, self.open_r, self.min_px = max_side, sep, open_r, min_px

    def segment(self, img: Image.Image) -> list[Mask]:
        rgb0 = img.convert("RGB")
        r = min(1.0, self.max_side / max(rgb0.size))
        rgb = rgb0.resize((max(1, int(rgb0.width * r)), max(1, int(rgb0.height * r))), Image.LANCZOS) \
            if r < 1 else rgb0
        a = np.asarray(rgb)
        lab = srgb_to_lab(a)
        border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).astype(int)
        vals, cnt = np.unique(border[:, 0] * 65536 + border[:, 1] * 256 + border[:, 2], return_counts=True)
        v = int(vals[np.argmax(cnt)])
        bg = srgb_to_lab(np.array([[[v >> 16, (v >> 8) & 255, v & 255]]], dtype=np.uint8))[0, 0]
        fg = np.linalg.norm(lab - bg, axis=-1) > self.sep
        H, W = fg.shape
        regions: list[np.ndarray] = []
        solid = _dilate(_erode(fg, self.open_r), self.open_r)
        lab_s, n_s = label_components(solid)
        regions += [lab_s == i for i in range(1, n_s + 1)]
        # enclosed background: not reachable from the border without crossing ink
        free = ~_dilate(fg, 1)
        lab_f, n_f = label_components(free)
        edge_labels = set(np.unique(np.concatenate([lab_f[0], lab_f[-1], lab_f[:, 0], lab_f[:, -1]])))
        for i in range(1, n_f + 1):
            if i not in edge_labels:
                regions.append(_dilate(lab_f == i, 3))
        out = []
        for m in regions:
            ys, xs = np.nonzero(m)
            if len(xs) < self.min_px * r * r:
                continue
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            if (x1 - x0) * (y1 - y0) > 0.6 * W * H:
                continue
            crop = m[y0:y1, x0:x1]
            if r < 1:
                ow, oh = max(1, int(round((x1 - x0) / r))), max(1, int(round((y1 - y0) / r)))
                crop = np.asarray(Image.fromarray(crop.astype(np.uint8) * 255).resize((ow, oh), Image.NEAREST)) > 127
            out.append(Mask(0, [x0 / r, y0 / r, (x1 - x0) / r, (y1 - y0) / r], int(crop.sum()),
                            1.0, self.name, crop))
        return out


# ---------------------------------------------------------------------------
def _box_iou(a, b) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def postprocess(masks: list[Mask], size: tuple[int, int], min_side: float = 6.0,
                max_frac: float = 0.6, dup_iou: float = 0.9, max_masks: int = 120) -> list[Mask]:
    """Drop tiny / near-full masks and near-duplicates; ids 1..n in reading order."""
    W, H = size
    keep: list[Mask] = []
    for m in sorted(masks, key=lambda m: (-m.score, -m.area, m.bbox[1], m.bbox[0])):
        x, y, w, h = m.bbox
        if w < min_side or h < min_side or w * h > max_frac * W * H:
            continue
        if any(_box_iou(m.bbox, k.bbox) > dup_iou for k in keep):
            continue
        keep.append(m)
        if len(keep) >= max_masks:
            break
    keep.sort(key=lambda m: (round(m.bbox[1] / 20), m.bbox[0], m.bbox[1]))
    for i, m in enumerate(keep, 1):
        m.id = i
    return keep


def overlay(img: Image.Image, masks: list[Mask], max_side: int = 1568) -> tuple[Image.Image, float]:
    """Set-of-marks view: each mask outlined with its id (for the grouping model)."""
    r = min(1.0, max_side / max(img.size))
    base = img.convert("RGB").resize((max(1, int(img.width * r)), max(1, int(img.height * r))), Image.LANCZOS)
    d = ImageDraw.Draw(base)
    font = ImageFont.load_default()
    palette = ["#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4", "#42D4F4", "#F032E6", "#9A6324"]
    for m in masks:
        x, y, w, h = (v * r for v in m.bbox)
        col = palette[m.id % len(palette)]
        d.rectangle([x, y, x + w, y + h], outline=col, width=2)
        tw = 7 * len(str(m.id)) + 4
        d.rectangle([x, y, x + tw, y + 12], fill=col)
        d.text((x + 2, y), str(m.id), fill="#FFFFFF", font=font)
    return base, r


def segment_cached(seg: Segmenter, img_path: str, out_dir: Path) -> list[Mask]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp, npz = out_dir / "masks.json", out_dir / "masks.npz"
    if jp.exists() and npz.exists():
        meta = json.loads(jp.read_text())
        arrs = np.load(npz)
        return [Mask(d["id"], d["bbox"], d["area"], d["score"], d.get("source", ""), arrs[f"m{d['id']}"])
                for d in meta["masks"]]
    img = Image.open(img_path).convert("RGB")
    masks = postprocess(seg.segment(img), img.size)
    jp.write_text(json.dumps({"segmenter": seg.name, "size": list(img.size),
                              "masks": [m.to_dict() for m in masks]}, indent=1))
    np.savez_compressed(npz, **{f"m{m.id}": (m.mask if m.mask is not None else np.zeros((1, 1), bool))
                                for m in masks})
    return masks
