"""Shape vocabulary: a fixed, generic interpreter plus shapes stored as data.

A shape is described in a unit box. Its outline is a small subset of SVG path
syntax with absolute commands M L H V C Q Z. Each coordinate is an expression made
of terms such as ``0.5``, ``0.5h``, ``12p`` or ``1-0.5h``:

* a plain number is a fraction of the box size along that axis (x: width, y: height)
* suffix ``h`` means a fraction of the box *height* (on any axis)
* suffix ``w`` means a fraction of the box *width* (on any axis)
* suffix ``p`` means pixels
* ``{name}`` is replaced by a shape parameter (e.g. ``{r}`` corner radius in px)

Example (pill / stadium): ``M0.5h 0 L1-0.5h 0 C1-0.224h 0 1 0.224 1 0.5 ...``

The interpreter is part of the fixed harness. Learned shapes are data handed to it,
so they can be stored, attributed, replayed and retired like any other experience.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

_TERM = re.compile(r"([+-]?)(\d*\.?\d+)([whp]?)")
_CMD = re.compile(r"[MLHVCQZ]")
FILL_TOKENS = ("main", "stroke", "light", "white", "none")
_ARGS = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "Q": 4, "Z": 0}
_CURVE_STEPS = 12


class ShapeError(ValueError):
    pass


# ---------------------------------------------------------------------------
# built-in vocabulary (also expressed in the shape format)
# ---------------------------------------------------------------------------
_K = "0.224"   # 0.5 - 0.5*0.552 (cubic approximation of a quarter circle)
_K2 = "0.776"
BUILTIN: dict[str, dict] = {
    "rect": {"parts": [{"d": "M0 0 L1 0 L1 1 L0 1 Z"}]},
    "rounded": {"params": {"r": 7},
                "parts": [{"d": "M{r}p 0 L1-{r}p 0 Q1 0 1 {r}p L1 1-{r}p Q1 1 1-{r}p 1 "
                                "L{r}p 1 Q0 1 0 1-{r}p L0 {r}p Q0 0 {r}p 0 Z"}]},
    "pill": {"parts": [{"d": f"M0.5h 0 L1-0.5h 0 C1-{_K}h 0 1 {_K} 1 0.5 C1 {_K2} 1-{_K}h 1 1-0.5h 1 "
                             f"L0.5h 1 C{_K}h 1 0 {_K2} 0 0.5 C0 {_K} {_K}h 0 0.5h 0 Z"}],
             "text_box": ["0.35h", "0.08", "1-0.35h", "0.92"]},
    "ellipse": {"parts": [{"d": f"M0.5 0 C{_K2} 0 1 {_K} 1 0.5 C1 {_K2} {_K2} 1 0.5 1 "
                                f"C{_K} 1 0 {_K2} 0 0.5 C0 {_K} {_K} 0 0.5 0 Z"}],
                "text_box": ["0.15", "0.15", "0.85", "0.85"]},
    "cylinder": {"parts": [
        {"d": f"M0 12p C0 5.38p {_K} 0 0.5 0 C{_K2} 0 1 5.38p 1 12p L1 1-12p "
              f"C1 1-5.38p {_K2} 1 0.5 1 C{_K} 1 0 1-5.38p 0 1-12p Z"},
        {"d": f"M0 12p C0 18.62p {_K} 24p 0.5 24p C{_K2} 24p 1 18.62p 1 12p", "fill": "none"}],
        "text_box": ["0.06", "26p", "0.94", "1-8p"]},
    "document": {"parts": [{"d": "M0 0 L1 0 L1 0.84 C0.75 0.72 0.6 1 0.35 0.92 "
                                 "C0.2 0.87 0.1 0.86 0 0.9 Z"}],
                 "text_box": ["0.06", "0.06", "0.94", "0.8"]},
    "stack": {"parts": [
        {"d": "M12p 0 L1 0 L1 1-12p L12p 1-12p Z"},
        {"d": "M6p 6p L1-6p 6p L1-6p 1-6p L6p 1-6p Z"},
        {"d": "M0 12p L1-12p 12p L1-12p 1 L0 1 Z"}],
        "text_box": ["6p", "16p", "1-18p", "1-4p"]},
    "hexagon": {"parts": [{"d": "M0.25h 0 L1-0.25h 0 L1 0.5 L1-0.25h 1 L0.25h 1 L0 0.5 Z"}],
                "text_box": ["0.25h", "0.08", "1-0.25h", "0.92"]},
    "chevron": {"parts": [{"d": "M0 0 L1-0.3h 0 L1 0.5 L1-0.3h 1 L0 1 L0.3h 0.5 Z"}],
                "text_box": ["0.35h", "0.08", "1-0.4h", "0.92"]},
    "parallelogram": {"parts": [{"d": "M0.2h 0 L1 0 L1-0.2h 1 L0 1 Z"}],
                      "text_box": ["0.22h", "0.08", "1-0.22h", "0.92"]},
}
DEFAULT_BY_TYPE = {"module": "rounded", "data": "rounded", "op": "ellipse",
                   "visual": "rounded", "text": None, "panel": None, "group": None}
DEFAULT_RADIUS = {"module": 7.0, "data": 3.0, "visual": 7.0}


# ---------------------------------------------------------------------------
def _expr(tok: str, axis: str, W: float, H: float) -> float:
    pos, total = 0, 0.0
    if not tok:
        raise ShapeError("empty coordinate")
    while pos < len(tok):
        m = _TERM.match(tok, pos)
        if not m or m.end() == pos:
            raise ShapeError(f"bad coordinate '{tok}'")
        sign = -1.0 if m.group(1) == "-" else 1.0
        v = float(m.group(2))
        unit = m.group(3)
        if unit == "p":
            val = v
        elif unit == "h":
            val = v * H
        elif unit == "w":
            val = v * W
        else:
            val = v * (W if axis == "x" else H)
        total += sign * val
        pos = m.end()
    return total


def _subst(d: str, params: dict) -> str:
    def rep(m):
        k = m.group(1)
        if k not in params:
            raise ShapeError(f"unknown parameter {{{k}}}")
        return f"{float(params[k]):g}"
    return re.sub(r"\{(\w+)\}", rep, d)


def _tokens(d: str) -> list[str]:
    out = []
    for part in re.split(r"[\s,]+", d.strip()):
        if not part:
            continue
        # split a leading command letter glued to a number, e.g. "M0"
        while part and part[0] in _ARGS:
            out.append(part[0])
            part = part[1:]
        if part:
            out.append(part)
    return out


def parse_path(d: str, W: float, H: float, params: dict | None = None) -> list[dict]:
    """Return subpaths: [{"points": [(x, y), ...], "closed": bool, "svg": str}]."""
    toks = _tokens(_subst(d, params or {}))
    subs: list[dict] = []
    cur: list = []
    svg: list[str] = []
    pos = (0.0, 0.0)
    start = (0.0, 0.0)
    i = 0

    def flush(closed: bool):
        nonlocal cur, svg
        if len(cur) >= 2:
            subs.append({"points": cur, "closed": closed, "svg": " ".join(svg)})
        cur, svg = [], []

    while i < len(toks):
        c = toks[i]
        if c not in _ARGS:
            raise ShapeError(f"expected a command, got '{c}'")
        n = _ARGS[c]
        args = toks[i + 1: i + 1 + n]
        if len(args) < n or any(a in _ARGS for a in args):
            raise ShapeError(f"command {c} needs {n} numbers")
        i += 1 + n
        if c == "Z":
            if cur:
                svg.append("Z")
                flush(True)
            pos = start
            continue
        vals = []
        for j, a in enumerate(args):
            axis = "x" if (c in ("M", "L", "C", "Q") and j % 2 == 0) or c == "H" else "y"
            vals.append(_expr(a, axis, W, H))
        if c == "M":
            flush(False)
            pos = start = (vals[0], vals[1])
            cur = [pos]
            svg = [f"M{pos[0]:.2f},{pos[1]:.2f}"]
        elif c in ("L", "H", "V"):
            if c == "L":
                pos = (vals[0], vals[1])
            elif c == "H":
                pos = (vals[0], pos[1])
            else:
                pos = (pos[0], vals[0])
            cur.append(pos)
            svg.append(f"L{pos[0]:.2f},{pos[1]:.2f}")
        elif c == "C":
            p0, p1, p2, p3 = pos, (vals[0], vals[1]), (vals[2], vals[3]), (vals[4], vals[5])
            for s in range(1, _CURVE_STEPS + 1):
                t = s / _CURVE_STEPS
                u = 1 - t
                cur.append((u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0],
                            u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]))
            svg.append("C" + " ".join(f"{p[0]:.2f},{p[1]:.2f}" for p in (p1, p2, p3)))
            pos = p3
        elif c == "Q":
            p0, p1, p2 = pos, (vals[0], vals[1]), (vals[2], vals[3])
            for s in range(1, _CURVE_STEPS + 1):
                t = s / _CURVE_STEPS
                u = 1 - t
                cur.append((u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
                            u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]))
            svg.append("Q" + " ".join(f"{p[0]:.2f},{p[1]:.2f}" for p in (p1, p2)))
            pos = p2
    flush(False)
    if not subs:
        raise ShapeError("path draws nothing")
    return subs


# ---------------------------------------------------------------------------
@dataclass
class ShapeDef:
    name: str
    parts: list
    text_box: list | None = None
    params: dict | None = None

    @classmethod
    def from_dict(cls, name: str, d: dict) -> "ShapeDef":
        parts = d.get("parts")
        if not isinstance(parts, list) or not parts:
            raise ShapeError(f"shape '{name}': 'parts' must be a non-empty list")
        for p in parts:
            if not isinstance(p, dict) or not isinstance(p.get("d"), str):
                raise ShapeError(f"shape '{name}': every part needs a path string 'd'")
            for k in ("fill", "stroke"):
                if p.get(k, "main") not in FILL_TOKENS:
                    raise ShapeError(f"shape '{name}': {k} must be one of {FILL_TOKENS}")
        tb = d.get("text_box")
        if tb is not None and (not isinstance(tb, list) or len(tb) != 4):
            raise ShapeError(f"shape '{name}': text_box must be [x0, y0, x1, y1]")
        sd = cls(name, parts, tb, dict(d.get("params") or {}))
        sd.geometry(120, 60)  # validate by parsing once
        return sd

    def to_dict(self) -> dict:
        out = {"parts": self.parts}
        if self.text_box:
            out["text_box"] = self.text_box
        if self.params:
            out["params"] = self.params
        return out

    def geometry(self, W: float, H: float, params: dict | None = None) -> list[dict]:
        p = {**(self.params or {}), **(params or {})}
        if "r" in p:  # radius cannot exceed half the shorter side
            p["r"] = min(float(p["r"]), W / 2, H / 2)
        out = []
        for part in self.parts:
            subs = parse_path(part["d"], W, H, p)
            out.append({"subpaths": subs, "fill": part.get("fill", "main"),
                        "stroke": part.get("stroke", "main")})
        return out

    def text_rect(self, W: float, H: float, params: dict | None = None) -> tuple[float, float, float, float]:
        if not self.text_box:
            return 0.0, 0.0, W, H
        p = {**(self.params or {}), **(params or {})}
        x0, y0, x1, y1 = (_expr(_subst(t, p), "x" if i % 2 == 0 else "y", W, H)
                          for i, t in enumerate(self.text_box))
        return x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)


def resolve(scene, e) -> tuple[ShapeDef | None, dict]:
    """Shape definition and parameters for an element (None for boxless types)."""
    name = e.shape or DEFAULT_BY_TYPE.get(e.type)
    if not name:
        return None, {}
    params = {}
    if "radius" in e.style:
        params["r"] = float(e.style["radius"])
    elif e.type in DEFAULT_RADIUS:
        params["r"] = DEFAULT_RADIUS[e.type]
    learned = scene.meta.get("shapes", {})
    if name in learned:
        return ShapeDef.from_dict(name, learned[name]), params
    base = name.split(":", 1)[1] if name.startswith("builtin:") else name
    if base in BUILTIN:
        return ShapeDef.from_dict(base, BUILTIN[base]), params
    return ShapeDef.from_dict("rounded", BUILTIN["rounded"]), params


def silhouette(sd: ShapeDef, W: int, H: int, params: dict | None = None) -> np.ndarray:
    """Binary mask of all closed subpaths, used for verification and matching."""
    img = Image.new("L", (max(1, int(W)), max(1, int(H))), 0)
    d = ImageDraw.Draw(img)
    for part in sd.geometry(W, H, params):
        for sp in part["subpaths"]:
            if sp["closed"] and len(sp["points"]) >= 3:
                d.polygon(sp["points"], fill=255)
    return np.asarray(img) > 127


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def shape_similarity(a: ShapeDef, b: ShapeDef) -> float:
    """Mean silhouette IoU over three aspect ratios (shapes are stretchable)."""
    sizes = [(160, 80), (100, 100), (80, 140)]
    return float(np.mean([iou(silhouette(a, w, h), silhouette(b, w, h)) for w, h in sizes]))
