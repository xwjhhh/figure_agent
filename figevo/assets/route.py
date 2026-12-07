"""The discriminator: draw an element as a vector glyph, or generate it as an image?

Three signals, cheapest first:

1. Pixel statistics of the crop (deterministic). Flat diagrams have few colors, large
   flat areas and posterize almost losslessly; photos, microscopy, renders and painted
   illustrations have many colors, smooth shading and high posterization error.
   A logistic model over these features gives p(raster).
2. The grouping model's hint ("rendering": flat | shaded | photo | plot).
3. The outcome itself: elements in the uncertain band are tried as vectors first and
   fall back to raster when no glyph passes verification. Every outcome is logged,
   so the logistic model can be refit on your own data (``fit``) — the discriminator
   learns from its own attempts and needs no manual labels.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

FEATURES = ("colors", "nonflat", "smooth", "posterize", "highfreq")
# a prior only: many colors and lossy posterization mean "picture"; refit with ``fit``
DEFAULT_W = {"colors": 8.0, "nonflat": 0.0, "smooth": 2.0, "posterize": 4.0, "highfreq": 0.0, "bias": -5.0}


def features(crop: Image.Image) -> dict:
    rgb = crop.convert("RGB")
    if max(rgb.size) > 256:
        r = 256 / max(rgb.size)
        rgb = rgb.resize((max(1, int(rgb.width * r)), max(1, int(rgb.height * r))), Image.LANCZOS)
    a = np.asarray(rgb).astype(np.int32)
    H, W = a.shape[:2]
    luma = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]) // 8 * 8
    vals, cnts = np.unique(border[:, 0] * 65536 + border[:, 1] * 256 + border[:, 2], return_counts=True)
    v = int(vals[np.argmax(cnts)])
    bg = np.array([v >> 16, (v >> 8) & 255, v & 255]) + 4
    ink = np.abs(a - bg).sum(-1) > 36
    q = (a >> 3)
    codes = (q[..., 0] * 1024 + q[..., 1] * 32 + q[..., 2])[ink] if ink.any() else np.array([0])
    _, cnt = np.unique(codes, return_counts=True)
    cnt = np.sort(cnt)[::-1]
    n95 = int(np.searchsorted(np.cumsum(cnt), 0.95 * cnt.sum()) + 1)
    if H >= 3 and W >= 3:
        p = np.pad(luma, 1, mode="edge")
        win = np.stack([p[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)])
        rng = win.max(0) - win.min(0)
        sm = sum(p[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)) / 9.0
        gy, gx = np.gradient(sm)
        g = np.hypot(gx, gy)
        lap = np.abs(4 * luma - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:])
        nonflat = float((rng >= 6).mean())
        smooth = float(((g > 0.6) & (g < 30) & (rng < 40)).mean())   # gentle shading, not edges
        hf = float(lap.mean() / 255)
    else:
        nonflat = smooth = hf = 0.0
    pq = rgb.quantize(colors=8, method=Image.Quantize.MEDIANCUT).convert("RGB")
    post = float(np.abs(np.asarray(pq).astype(int) - np.asarray(rgb).astype(int)).mean() / 255)
    return {"colors": round(math.log1p(n95) / math.log(32769), 4), "nonflat": round(nonflat, 4),
            "smooth": round(smooth, 4), "posterize": round(10 * post, 4), "highfreq": round(10 * hf, 4),
            "n_colors95": n95}


class Router:
    def __init__(self, weights: dict | None = None, low: float = 0.3, high: float = 0.7):
        self.w = dict(weights or DEFAULT_W)
        self.low, self.high = low, high

    def p_raster(self, f: dict) -> float:
        z = self.w.get("bias", 0.0) + sum(self.w.get(k, 0.0) * f[k] for k in FEATURES)
        return 1.0 / (1.0 + math.exp(-z))

    def decide(self, f: dict, hint: str = "") -> dict:
        p = self.p_raster(f)
        if hint == "photo" and p > 0.02:
            route = "raster"
        elif hint in ("flat", "plot") and p < 0.9:
            route = "vector" if p < self.high else "vector_then_raster"
        elif p < self.low:
            route = "vector"
        elif p > self.high:
            route = "raster"
        else:
            route = "vector_then_raster"
        return {"route": route, "p_raster": round(p, 4), "hint": hint}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"weights": self.w, "low": self.low, "high": self.high}, indent=1))

    @classmethod
    def load(cls, path: str | Path | None) -> "Router":
        if not path or not Path(path).exists():
            return cls()
        d = json.loads(Path(path).read_text())
        return cls(d["weights"], d.get("low", 0.3), d.get("high", 0.7))


def fit(rows: list[dict], l2: float = 0.1, iters: int = 2000, lr: float = 0.5) -> dict:
    """Logistic regression on logged outcomes.

    rows: {"features": {...}, "label": 1 if only raster succeeded, 0 if vector succeeded}
    """
    X = np.array([[r["features"][k] for k in FEATURES] + [1.0] for r in rows], dtype=float)
    y = np.array([r["label"] for r in rows], dtype=float)
    w = np.array([DEFAULT_W[k] for k in FEATURES] + [DEFAULT_W["bias"]], dtype=float)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        grad = X.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0.0]
        w -= lr * grad
    return {**{k: round(float(v), 4) for k, v in zip(FEATURES, w[:-1])}, "bias": round(float(w[-1]), 4)}
