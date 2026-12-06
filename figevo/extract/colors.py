"""Deterministic palette extraction from a human figure.

1. Convert to CIELAB and keep chromatic pixels (not near-white, near-black or gray).
2. k-means with a fixed seed; merge clusters closer than ``merge_de``; drop tiny ones.
3. Map roles to colors by looking at which cluster dominates each element the
   inventory found (e.g. "the 'ours' modules are mostly orange"); fixed fallbacks
   fill the remaining roles.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from PIL import Image

MAX_SIDE = 600


# ---------------------------------------------------------------------------
def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb: (..., 3) uint8 -> (..., 3) float Lab (D65)."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def hex_of(rgb) -> str:
    r, g, b = (int(round(float(v))) for v in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def rgb_of(hex_color: str) -> tuple[int, int, int]:
    return tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]


def lab_of_hex(hex_color: str) -> np.ndarray:
    return srgb_to_lab(np.array([rgb_of(hex_color)], dtype=np.uint8))[0]


def chroma(lab: np.ndarray) -> np.ndarray:
    return np.hypot(lab[..., 1], lab[..., 2])


def hue_deg(lab) -> float:
    return math.degrees(math.atan2(float(lab[2]), float(lab[1]))) % 360


def luminance(hex_color: str) -> float:
    r, g, b = (v / 255 for v in rgb_of(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _rel_lum(hex_color: str) -> float:
    c = np.array(rgb_of(hex_color)) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def contrast(a: str, b: str) -> float:
    la, lb = _rel_lum(a), _rel_lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def best_text(fill: str, dark: str = "#222222", light: str = "#FFFFFF", prefer_light: bool = False) -> str:
    """Text color for a fill: the one with the higher WCAG contrast ratio, or white
    when the source figure used white text and white still reaches 3:1."""
    if prefer_light and contrast(light, fill) >= 3.0:
        return light
    return light if contrast(light, fill) > contrast(dark, fill) else dark


# ---------------------------------------------------------------------------
def _prepare(img: Image.Image) -> tuple[np.ndarray, np.ndarray, float]:
    im = img.convert("RGB")
    s = min(1.0, MAX_SIDE / max(im.size))
    if s < 1.0:
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    rgb = np.asarray(im)
    return rgb, srgb_to_lab(rgb), s


def chromatic_mask(lab: np.ndarray, min_l=20.0, max_l=96.0, min_chroma=14.0) -> np.ndarray:
    return (lab[..., 0] > min_l) & (lab[..., 0] < max_l) & (chroma(lab) >= min_chroma)


def kmeans(X: np.ndarray, k: int, seed: int = 0, iters: int = 40) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(X)
    k = min(k, n)
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):  # k-means++ with a fixed seed
        d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        if d2.sum() == 0:
            break
        centers.append(X[rng.choice(n, p=d2 / d2.sum())])
    C = np.array(centers)
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        newC = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(len(C))])
        if np.allclose(newC, C):
            break
        C = newC
    lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
    return C, lab


def extract_palette(img: Image.Image, k: int = 6, seed: int = 0, merge_de: float = 12.0,
                    min_share: float = 0.03, max_samples: int = 40_000) -> dict:
    rgb, lab, _ = _prepare(img)
    mask = chromatic_mask(lab)
    X, R = lab[mask], rgb[mask]
    if len(X) < 200:
        return {"colors": [], "shares": [], "lab": []}
    if len(X) > max_samples:  # deterministic stride subsampling
        step = int(math.ceil(len(X) / max_samples))
        X, R = X[::step], R[::step]
    C, labels = kmeans(X, k, seed)
    groups = [[j] for j in range(len(C))]
    merged = True
    while merged:  # merge clusters that are perceptually the same color
        merged = False
        cents = [X[np.isin(labels, g)].mean(0) for g in groups]
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if np.linalg.norm(cents[i] - cents[j]) < merge_de:
                    groups[i] += groups.pop(j)
                    merged = True
                    break
            if merged:
                break
    out = []
    for g in groups:
        sel = np.isin(labels, g)
        share = float(sel.mean())
        if share < min_share:
            continue
        # representative color: the most saturated quarter of the cluster, so thin
        # strokes are not washed out by anti-aliasing against the white background
        ch = chroma(X[sel])
        core = ch >= np.percentile(ch, 75)
        out.append((share, hex_of(np.median(R[sel][core], axis=0)), X[sel][core].mean(0)))
    out.sort(key=lambda t: (-t[0], t[1]))
    tot = sum(t[0] for t in out) or 1.0
    return {"colors": [t[1] for t in out],
            "shares": [round(t[0] / tot, 4) for t in out],
            "lab": [[round(float(v), 2) for v in t[2]] for t in out]}


# ---------------------------------------------------------------------------
COLORED_TYPES = ("module", "data", "op")


def _de(lab: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return np.linalg.norm(lab - ref, axis=-1)


def _mode_rgb(rgb: np.ndarray, q: int = 16) -> np.ndarray:
    """Median of the most populated coarse color bin (robust to JPEG noise and to
    anti-aliased pixels, which spread over many bins)."""
    C = rgb.reshape(-1, 3).astype(int)
    bins = (C[:, 0] // q) * 10000 + (C[:, 1] // q) * 100 + C[:, 2] // q
    vals, counts = np.unique(bins, return_counts=True)
    mode = vals[np.lexsort((vals, -counts))[0]]
    return np.median(C[bins == mode], axis=0)


def refine_bbox(full: Image.Image, bbox, sep: float = 15.0) -> list[float]:
    """Snap each side of a model-given box to the nearest outside-to-inside edge.

    Boxes from the vision model can be several pixels off. For each side, the
    coverage of non-background pixels is computed per column (or row) over the
    middle half of the box; the side moves to the nearest place within a search
    window where coverage jumps from low (outside) to high (outline or fill).
    A side with no such jump keeps its position.
    """
    x, y, w, h = (float(v) for v in bbox)
    if w < 8 or h < 8:
        return [x, y, w, h]
    mx, my = max(6, int(0.15 * w)), max(6, int(0.15 * h))
    X0, Y0 = max(0, int(x) - mx), max(0, int(y) - my)
    X1, Y1 = min(full.width, int(x + w) + mx + 1), min(full.height, int(y + h) + my + 1)
    rgb = np.asarray(full.crop((X0, Y0, X1, Y1)))
    if rgb.shape[0] < 4 or rgb.shape[1] < 4:
        return [x, y, w, h]
    frame = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = srgb_to_lab(np.array([[_mode_rgb(frame)]]))[0, 0]
    fg = _de(srgb_to_lab(rgb), bg) > sep

    def snap(cov: np.ndarray, pos: float, outward: int) -> float:
        # outward = -1: outside is at lower indices (left/top side); +1: higher
        best, bd = None, 1e9
        for i in range(1, len(cov) - 1):
            out_i, in_i = (i - 1, i) if outward < 0 else (i + 1, i)
            if cov[out_i] < 0.3 and cov[in_i] >= 0.6 and abs(i - pos) < bd:
                best, bd = i, abs(i - pos)
        return float(best) if best is not None else pos

    ry = slice(int(y + 0.25 * h) - Y0, int(y + 0.75 * h) - Y0 + 1)
    rx = slice(int(x + 0.25 * w) - X0, int(x + 0.75 * w) - X0 + 1)
    col = fg[ry].mean(0)
    row = fg[:, rx].mean(1)
    left = snap(col, x - X0, -1)
    right = snap(col, x + w - X0, +1)
    top = snap(row, y - Y0, -1)
    bottom = snap(row, y + h - Y0, +1)
    if right - left < 0.5 * w or bottom - top < 0.5 * h:
        return [x, y, w, h]
    return [X0 + left, Y0 + top, right - left, bottom - top]


def measure_element(full: Image.Image, bbox, pad: int = 3, sep: float = 15.0,
                    refine: bool = True) -> dict | None:
    """Fill and stroke color of one element box, measured at full resolution.

    fill    the dominant color of the inner region (text covers less area than fill)
    stroke  in a thin ring along the box edge, pixels that differ from both the fill
            and the surrounding background; of these, the dominant color group, then
            its half farthest from the background (anti-aliased pixels sit between
            the stroke and the background). None when the box has no visible outline.
    main    the more saturated of fill and stroke: the color that identifies the box
    """
    x, y, w, h = refine_bbox(full, bbox) if refine else bbox
    if w < 6 or h < 6:
        return None
    x0, y0 = max(0, int(x) - pad), max(0, int(y) - pad)
    x1, y1 = min(full.width, int(x + w) + pad + 1), min(full.height, int(y + h) + pad + 1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    rgb = np.asarray(full.crop((x0, y0, x1, y1))).astype(np.uint8)
    lab = srgb_to_lab(rgb)
    H, W = rgb.shape[:2]
    bx0, by0 = int(x) - x0, int(y) - y0
    bx1, by1 = bx0 + int(w), by0 + int(h)
    # background: the padding frame outside the box
    frame = np.ones((H, W), bool)
    frame[max(0, by0):by1, max(0, bx0):bx1] = False
    bg = _mode_rgb(rgb[frame]) if frame.sum() >= 10 else np.array([255.0, 255.0, 255.0])
    bg_lab = srgb_to_lab(np.array([[bg]]))[0, 0]
    # fill: inner region (20% margin on each side)
    mx, my = max(2, int(0.2 * w)), max(2, int(0.2 * h))
    inner = rgb[by0 + my:by1 - my, bx0 + mx:bx1 - mx]
    fill = _mode_rgb(inner) if inner.size else bg
    fill_lab = srgb_to_lab(np.array([[fill]]))[0, 0]
    # stroke ring
    t = max(2, int(round(0.06 * min(w, h))))
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.minimum.reduce([np.abs(xx - bx0), np.abs(xx - bx1), np.abs(yy - by0), np.abs(yy - by1)])
    inside = (xx >= bx0 - 2) & (xx <= bx1 + 2) & (yy >= by0 - 2) & (yy <= by1 + 2)
    ring = inside & (dist <= t)
    cand = ring & (_de(lab, fill_lab) > sep) & (_de(lab, bg_lab) > sep)
    stroke = None
    perim = 2 * (w + h)
    if cand.sum() >= max(8, 0.15 * perim):
        P, L = rgb[cand], lab[cand]
        # anti-aliased pixels are mixtures of the stroke with the fill or with the
        # background, so the stroke itself is farthest from both; then keep the
        # dominant color among those (drops stray text or ringing pixels)
        score = np.minimum(_de(L, fill_lab), _de(L, bg_lab))
        top = score >= np.percentile(score, 75)
        P, L = P[top], L[top]
        m = _mode_rgb(P, 24)
        grp = _de(L, srgb_to_lab(np.array([[m]]))[0, 0]) < 20
        stroke = np.median(P[grp], axis=0)
        # a box without an outline still has an anti-aliased edge: those pixels are
        # mixtures of fill and background (on the segment between them in RGB)
        f, b = fill.astype(float), bg.astype(float)
        seg = b - f
        tt = float(np.clip(np.dot(stroke - f, seg) / max(1e-6, float(np.dot(seg, seg))), 0, 1))
        if np.linalg.norm(stroke - (f + tt * seg)) < 10.0:
            stroke = None
    fill_hex = hex_of(fill)
    stroke_hex = hex_of(stroke) if stroke is not None else None
    ch_f = float(chroma(fill_lab))
    ch_s = float(chroma(srgb_to_lab(np.array([[stroke]]))[0, 0])) if stroke is not None else -1.0
    main = stroke_hex if (stroke_hex and ch_s > ch_f) else fill_hex
    return {"fill": fill_hex, "stroke": stroke_hex, "main": main, "area": float(w * h),
            "bg": hex_of(bg)}


def element_palette(img: Image.Image, elements: list[dict], merge_de: float = 12.0,
                    k: int = 6, seed: int = 0) -> tuple[dict, list[int | None], list[dict | None]]:
    """Palette from the elements' measured colors.

    Each module/data/op box is measured (fill, stroke, main). Main colors are grouped
    by Delta E (largest boxes first); the groups are the palette, weighted by box
    area. Returns (palette, group index per element, measurement per element).
    Falls back to pixel clustering when fewer than two boxes carry a color.
    """
    full = img.convert("RGB")
    meas: list[dict | None] = [measure_element(full, e["bbox"]) if e.get("type") in COLORED_TYPES else None
                               for e in elements]
    found = [(i, m) for i, m in enumerate(meas)
             if m is not None and float(chroma(lab_of_hex(m["main"]))) >= 10.0]
    if len(found) < 2:
        pal = extract_palette(img, k, seed)
        return {**pal, "source": "pixels"}, element_clusters(img, pal, [e["bbox"] for e in elements]), meas
    found.sort(key=lambda t: (-t[1]["area"], t[0]))
    groups: list[dict] = []
    member: dict[int, int] = {}
    for i, m in found:
        L = lab_of_hex(m["main"])
        best = min(range(len(groups)), key=lambda g: float(np.linalg.norm(groups[g]["anchor"] - L)), default=None)
        if best is not None and np.linalg.norm(groups[best]["anchor"] - L) < merge_de:
            groups[best]["rgb"].append(rgb_of(m["main"]))
            groups[best]["area"] += m["area"]
            member[i] = best
        else:
            member[i] = len(groups)
            groups.append({"anchor": L, "rgb": [rgb_of(m["main"])], "area": m["area"]})
    tot = sum(g["area"] for g in groups) or 1.0
    order = sorted(range(len(groups)), key=lambda g: (-groups[g]["area"], g))
    remap = {g: r for r, g in enumerate(order)}
    cols, shares, labs = [], [], []
    for g in order:
        med = np.median(np.array(groups[g]["rgb"], dtype=float), axis=0)
        cols.append(hex_of(med))
        shares.append(round(groups[g]["area"] / tot, 4))
        labs.append([round(float(v), 2) for v in srgb_to_lab(np.array([[med]]))[0, 0]])
    clusters = [remap[member[i]] if i in member else None for i in range(len(elements))]
    return {"colors": cols, "shares": shares, "lab": labs, "source": "elements"}, clusters, meas


def role_swatches(elements: list[dict], meas: list[dict | None]) -> dict:
    """role -> {"fill", "stroke"} as measured: the swatch of the role's largest box
    among those whose main color is the role's most common one."""
    by_role: dict[str, list[dict]] = {}
    for e, m in zip(elements, meas):
        if m is not None:
            by_role.setdefault(e.get("role") or "other", []).append(m)
    out = {}
    for role, ms in sorted(by_role.items()):
        cnt = Counter(m["main"] for m in ms)
        top = max(cnt.values())
        pick = max((m for m in ms if cnt[m["main"]] == top), key=lambda m: (m["area"], m["main"]))
        out[role] = {"fill": pick["fill"], "stroke": pick["stroke"]}
    return out


# ---------------------------------------------------------------------------
def element_clusters(img: Image.Image, palette: dict, bboxes: list[list[float]],
                     min_pixels: int = 15) -> list[int | None]:
    """Index of the palette color dominating each element box (None if unclear)."""
    if not palette["colors"]:
        return [None] * len(bboxes)
    rgb, lab, s = _prepare(img)
    mask = chromatic_mask(lab)
    C = np.array(palette["lab"])
    out = []
    for x, y, w, h in bboxes:
        x0, y0 = max(0, int(x * s)), max(0, int(y * s))
        x1, y1 = min(lab.shape[1], int((x + w) * s) + 1), min(lab.shape[0], int((y + h) * s) + 1)
        if x1 <= x0 or y1 <= y0:
            out.append(None)
            continue
        sub, m = lab[y0:y1, x0:x1], mask[y0:y1, x0:x1]
        P = sub[m]
        if len(P) < min_pixels:
            out.append(None)
            continue
        lbl = np.argmin(((P[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        idx, cnt = Counter(lbl.tolist()).most_common(1)[0]
        out.append(int(idx) if cnt >= min_pixels else None)
    return out


ROLE_ORDER = ("ours", "input", "data", "model", "process", "output", "loss", "baseline", "other")


def assign_roles(palette: dict, roles_and_clusters: list[tuple[str, int | None]]) -> dict:
    """role -> hex. Votes from the figure first, then fixed fallbacks."""
    cols = palette["colors"]
    if not cols:
        return {}
    labs = [np.array(l) for l in palette["lab"]]
    votes: dict[str, Counter] = {}
    for role, ci in roles_and_clusters:
        if ci is not None:
            votes.setdefault(role, Counter())[ci] += 1
    roles: dict[str, str] = {}
    for role in sorted(votes, key=lambda r: (-sum(votes[r].values()), r)):
        ci = sorted(votes[role].items(), key=lambda t: (-t[1], t[0]))[0][0]
        roles[role] = cols[ci]

    def nearest_hue(target: float) -> str:
        best = min(range(len(cols)), key=lambda i: (min(abs(hue_deg(labs[i]) - target),
                                                       360 - abs(hue_deg(labs[i]) - target)), i))
        return cols[best]

    most_sat = cols[max(range(len(cols)), key=lambda i: (float(chroma(labs[i])), -i))]
    roles.setdefault("ours", most_sat)
    roles.setdefault("loss", nearest_hue(35.0))      # red-ish
    roles.setdefault("input", nearest_hue(285.0))    # blue-ish
    roles.setdefault("data", roles["input"])
    for i, role in enumerate(r for r in ROLE_ORDER if r not in roles):
        roles[role] = cols[i % len(cols)]
    return dict(sorted(roles.items()))


def palette_distance(p: dict, q: dict) -> float:
    """Symmetric share-weighted chamfer distance in CIELAB (Delta E 1976)."""
    if not p.get("lab") or not q.get("lab"):
        return 0.0 if (not p.get("lab") and not q.get("lab")) else float("inf")
    A, B = np.array(p["lab"]), np.array(q["lab"])
    wa, wb = np.array(p["shares"]), np.array(q["shares"])
    D = np.linalg.norm(A[:, None, :] - B[None], axis=-1)
    return float(0.5 * ((wa * D.min(1)).sum() / wa.sum() + (wb * D.min(0)).sum() / wb.sum()))
