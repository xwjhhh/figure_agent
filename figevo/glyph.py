"""Glyph language: parametric vector drawings used as assets (B1).

A glyph is JSON data interpreted by fixed code, like everything else that is learned:

    {"viewbox": [100, 60],
     "params": {"n": {"type": "int", "default": 3, "min": 1, "max": 6},
                "c1": {"type": "color", "default": "#4A90D9"}},
     "items": [
       {"prim": "repeat", "n": "n", "dx": 8, "dy": -6, "items": [
           {"prim": "rect", "x": "10 + i*0", "y": 20, "w": 50, "h": 34, "r": 2,
            "fill": "tint(c1, 0.6)", "stroke": "c1", "sw": 1.2}]},
       {"prim": "text", "x": 50, "y": 58, "text": "z", "size": 10, "color": "#333333"}]}

Primitives: rect (x y w h r), ellipse (cx cy rx ry), path (d with absolute M L H V C Q Z),
line (pts, arrow none|end|both, dash), text (x y text size color anchor bold), and
repeat (n dx dy items; the loop index is ``i``). Numbers may be expressions over the
parameters and ``i`` (+ - * / // % ** min max abs); colors are "#RRGGBB", "none", a
color parameter name, or tint(c, a) / shade(c, a).

``compile_glyph`` turns a glyph into draw items of the renderer, scaled into a box
(aspect preserved, centered). It is a pure function.
"""

from __future__ import annotations

import ast
import io
import math
import operator

from PIL import Image, ImageDraw

PRIMS = ("rect", "ellipse", "path", "line", "text", "repeat")
MAX_ITEMS = 400
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow}


class GlyphError(ValueError):
    pass


def _hex(c) -> str:
    r, g, b = (max(0, min(255, int(round(v)))) for v in c)
    return "#{:02X}{:02X}{:02X}".format(r, g, b)


def _rgb(h: str) -> tuple[int, int, int]:
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def tint(c: str, a: float) -> str:
    return _hex([v + (255 - v) * float(a) for v in _rgb(c)])


def shade(c: str, a: float) -> str:
    return _hex([v * (1 - float(a)) for v in _rgb(c)])


def _is_hex(v) -> bool:
    return isinstance(v, str) and len(v) == 7 and v.startswith("#") and \
        all(ch in "0123456789abcdefABCDEF" for ch in v[1:])


def _eval(node, env: dict):
    if isinstance(node, ast.Expression):
        return _eval(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise GlyphError(f"unknown name '{node.id}'")
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        return _BIN[type(node.op)](_eval(node.left, env), _eval(node.right, env))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = {"min": min, "max": max, "abs": abs, "tint": tint, "shade": shade}.get(node.func.id)
        if fn is None:
            raise GlyphError(f"unknown function '{node.func.id}'")
        return fn(*[_eval(a, env) for a in node.args])
    raise GlyphError(f"unsupported expression: {ast.dump(node)[:60]}")


def num(v, env: dict) -> float:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        try:
            out = _eval(ast.parse(v, mode="eval"), env)
        except SyntaxError as exc:
            raise GlyphError(f"bad expression '{v}'") from exc
        if isinstance(out, (int, float)):
            return float(out)
    raise GlyphError(f"expected a number, got {v!r}")


def color(v, env: dict) -> str:
    if v is None or v == "none":
        return "none"
    if _is_hex(v):
        return v.upper()
    if isinstance(v, str):
        try:
            out = _eval(ast.parse(v, mode="eval"), env)
        except SyntaxError as exc:
            raise GlyphError(f"bad color '{v}'") from exc
        if _is_hex(out):
            return out.upper()
        if out == "none":
            return "none"
    raise GlyphError(f"expected a color, got {v!r}")


def defaults(glyph: dict) -> dict:
    return {k: spec.get("default") for k, spec in sorted((glyph.get("params") or {}).items())}


def bind(glyph: dict, params: dict | None) -> dict:
    """Parameter values: defaults overridden by valid given values (clamped)."""
    env = defaults(glyph)
    for k, val in sorted((params or {}).items()):
        spec = (glyph.get("params") or {}).get(k)
        if spec is None:
            continue
        t = spec.get("type", "number")
        if t == "color" and _is_hex(val):
            env[k] = val.upper()
        elif t in ("number", "int") and isinstance(val, (int, float)) and not isinstance(val, bool):
            v = float(val)
            if "min" in spec:
                v = max(float(spec["min"]), v)
            if "max" in spec:
                v = min(float(spec["max"]), v)
            env[k] = int(round(v)) if t == "int" else v
        elif t == "text" and isinstance(val, str):
            env[k] = val[:40]
    return env


# ---------------------------------------------------------------------------
def _path_points(d: str, env: dict, steps: int = 12) -> list[dict]:
    toks = d.replace(",", " ").split()
    subs, pts, i = [], [], 0
    cur = (0.0, 0.0)
    start = (0.0, 0.0)
    cmd = None

    def take(n):
        nonlocal i
        if i + n > len(toks):
            raise GlyphError("path: missing coordinates")
        vals = [num(t, env) for t in toks[i:i + n]]
        i += n
        return vals

    while i < len(toks):
        t = toks[i]
        if t.isalpha() and len(t) == 1:
            cmd = t
            i += 1
            if cmd in "Zz":
                if pts:
                    subs.append({"points": pts, "closed": True})
                pts, cur = [], start
                continue
        if cmd is None:
            raise GlyphError("path must start with M")
        if cmd == "M":
            x, y = take(2)
            if pts:
                subs.append({"points": pts, "closed": False})
            pts = [(x, y)]
            cur = start = (x, y)
            cmd = "L"
        elif cmd == "L":
            x, y = take(2)
            pts.append((x, y))
            cur = (x, y)
        elif cmd == "H":
            (x,) = take(1)
            cur = (x, cur[1])
            pts.append(cur)
        elif cmd == "V":
            (y,) = take(1)
            cur = (cur[0], y)
            pts.append(cur)
        elif cmd in "CQ":
            n = 6 if cmd == "C" else 4
            v = take(n)
            p0 = cur
            ctrl = [(v[j], v[j + 1]) for j in range(0, n, 2)]
            for s in range(1, steps + 1):
                t_ = s / steps
                if cmd == "Q":
                    (x1, y1), (x2, y2) = ctrl
                    x = (1 - t_) ** 2 * p0[0] + 2 * (1 - t_) * t_ * x1 + t_ ** 2 * x2
                    y = (1 - t_) ** 2 * p0[1] + 2 * (1 - t_) * t_ * y1 + t_ ** 2 * y2
                else:
                    (x1, y1), (x2, y2), (x3, y3) = ctrl
                    x = ((1 - t_) ** 3 * p0[0] + 3 * (1 - t_) ** 2 * t_ * x1
                         + 3 * (1 - t_) * t_ ** 2 * x2 + t_ ** 3 * x3)
                    y = ((1 - t_) ** 3 * p0[1] + 3 * (1 - t_) ** 2 * t_ * y1
                         + 3 * (1 - t_) * t_ ** 2 * y2 + t_ ** 3 * y3)
                pts.append((x, y))
            cur = ctrl[-1]
        else:
            raise GlyphError(f"path: unsupported command '{cmd}' (use M L H V C Q Z)")
    if pts:
        subs.append({"points": pts, "closed": False})
    return subs


def _expand(items: list, env: dict, out: list, depth: int = 0) -> None:
    if depth > 3:
        raise GlyphError("repeat nested too deeply")
    for it in items:
        p = it.get("prim")
        if p not in PRIMS:
            raise GlyphError(f"unknown prim '{p}' (use {PRIMS})")
        if p == "repeat":
            n = int(num(it.get("n", 1), env))
            if not 0 <= n <= 50:
                raise GlyphError("repeat n must be 0..50")
            dx, dy = num(it.get("dx", 0), env), num(it.get("dy", 0), env)
            for k in range(n):
                sub = []
                _expand(it.get("items", []), {**env, "i": k}, sub, depth + 1)
                for s in sub:
                    s["_dx"] = s.get("_dx", 0.0) + dx * k
                    s["_dy"] = s.get("_dy", 0.0) + dy * k
                out.extend(sub)
        else:
            out.append({"it": it, "env": dict(env)})
        if len(out) > MAX_ITEMS:
            raise GlyphError(f"glyph expands to more than {MAX_ITEMS} items")


def validate(glyph: dict) -> list[str]:
    errs = []
    vb = glyph.get("viewbox")
    if not (isinstance(vb, list) and len(vb) == 2 and all(isinstance(v, (int, float)) and v > 0 for v in vb)):
        errs.append("viewbox must be [w, h] with w, h > 0")
    for k, spec in (glyph.get("params") or {}).items():
        if spec.get("type") not in ("number", "int", "color", "text"):
            errs.append(f"param {k}: type must be number|int|color|text")
        if "default" not in spec:
            errs.append(f"param {k}: needs a default")
    if not errs:
        try:
            compile_glyph(glyph, None, [0, 0, 100, 60])
        except GlyphError as exc:
            errs.append(str(exc))
    return errs


def compile_glyph(glyph: dict, params: dict | None, box, eid: str = "glyph") -> list[dict]:
    """Draw items (renderer format) for a glyph placed in box [x, y, w, h]."""
    vw, vh = (float(v) for v in glyph["viewbox"])
    bx, by, bw, bh = (float(v) for v in box)
    s = min(bw / vw, bh / vh)
    ox, oy = bx + (bw - vw * s) / 2, by + (bh - vh * s) / 2
    env = bind(glyph, params)
    flat: list = []
    _expand(glyph.get("items", []), env, flat)
    out = []

    def X(v, dx):
        return ox + (v + dx) * s

    def Y(v, dy):
        return oy + (v + dy) * s

    def SW(v):
        return max(0.6, min(4.0, v * s)) if v > 0 else 0.0

    for n, f in enumerate(flat):
        it, e = f["it"], f["env"]
        dx, dy = f.get("_dx", 0.0), f.get("_dy", 0.0)
        p = it["prim"]
        iid = f"{eid}-g{n}"
        fill = color(it.get("fill", "none"), e)
        stroke = color(it.get("stroke", "none"), e)
        sw = SW(num(it.get("sw", 1.0), e)) if stroke != "none" else 0.0
        dash = bool(it.get("dash", False))
        if p == "rect":
            x, y, w, h = (num(it.get(k, 0), e) for k in ("x", "y", "w", "h"))
            out.append({"kind": "rect", "id": iid, "x": X(x, dx), "y": Y(y, dy), "w": w * s, "h": h * s,
                        "r": num(it.get("r", 0), e) * s, "fill": fill, "stroke": stroke, "sw": sw,
                        "dash": dash})
        elif p == "ellipse":
            cx, cy, rx, ry = (num(it.get(k, 0), e) for k in ("cx", "cy", "rx", "ry"))
            out.append({"kind": "ellipse", "id": iid, "x": X(cx - rx, dx), "y": Y(cy - ry, dy),
                        "w": 2 * rx * s, "h": 2 * ry * s, "fill": fill, "stroke": stroke, "sw": sw,
                        "dash": dash})
        elif p == "path":
            subs = []
            for sp in _path_points(str(it.get("d", "")), e):
                pts = [(X(px, dx), Y(py, dy)) for px, py in sp["points"]]
                svg = "M " + " L ".join(f"{px:.2f},{py:.2f}" for px, py in pts) + (" Z" if sp["closed"] else "")
                subs.append({"points": pts, "closed": sp["closed"], "svg": svg})
            out.append({"kind": "path", "id": iid, "x": ox, "y": oy, "w": vw * s, "h": vh * s,
                        "fill": fill, "stroke": stroke, "sw": sw, "dash": dash,
                        "parts": [{"fill": fill, "stroke": stroke, "subpaths": subs}]})
        elif p == "line":
            pts = [(X(num(a, e), dx), Y(num(b, e), dy)) for a, b in it.get("pts", [])]
            if len(pts) >= 2:
                out.append({"kind": "poly", "id": iid, "points": pts,
                            "color": stroke if stroke != "none" else "#424242",
                            "width": sw or SW(1.0), "dash": dash, "arrow": it.get("arrow", "none")})
        elif p == "text":
            size = max(6.0, num(it.get("size", 10), e) * s)
            txt = str(e.get(it["text"][1:], "")) if str(it.get("text", "")).startswith("$") else str(it.get("text", ""))
            out.append({"kind": "text", "id": iid, "lines": [txt[:40]], "size": size,
                        "bold": bool(it.get("bold", False)),
                        "color": color(it.get("color", "#212121"), e),
                        "anchor": "start" if it.get("anchor") == "start" else "middle",
                        "x": X(num(it.get("x", 0), e), dx), "baselines": [Y(num(it.get("y", 0), e), dy)]})
    return out


def render_png(glyph: dict, params: dict | None, w: int, h: int, scale: int = 2,
               bg: str = "#FFFFFF") -> bytes:
    """Standalone raster of a glyph (used for previews and verification).

    Text is drawn with the default PIL font: previews only, not the final figure.
    """
    k = scale
    img = Image.new("RGB", (max(1, w * k), max(1, h * k)), bg)
    d = ImageDraw.Draw(img)
    for it in compile_glyph(glyph, params, [0, 0, w * k, h * k]):
        kind = it["kind"]
        if kind in ("rect", "ellipse"):
            box = [it["x"], it["y"], it["x"] + it["w"], it["y"] + it["h"]]
            fill = None if it["fill"] == "none" else it["fill"]
            outline = None if it["stroke"] == "none" or it["sw"] <= 0 else it["stroke"]
            wd = max(1, int(round(it["sw"])))
            if kind == "rect":
                d.rounded_rectangle(box, radius=it.get("r", 0), fill=fill, outline=outline, width=wd)
            else:
                d.ellipse(box, fill=fill, outline=outline, width=wd)
        elif kind == "path":
            for part in it["parts"]:
                for sp in part["subpaths"]:
                    pts = sp["points"]
                    if sp["closed"] and part["fill"] != "none" and len(pts) >= 3:
                        d.polygon(pts, fill=part["fill"])
                    if part["stroke"] != "none" and it["sw"] > 0 and len(pts) >= 2:
                        seq = pts + [pts[0]] if sp["closed"] else pts
                        d.line(seq, fill=part["stroke"], width=max(1, int(round(it["sw"]))), joint="curve")
        elif kind == "poly":
            d.line(it["points"], fill=it["color"], width=max(1, int(round(it["width"]))))
            if it["arrow"] in ("end", "both") and len(it["points"]) >= 2:
                _head(d, it["points"][-2], it["points"][-1], it["color"], 3 * k)
        elif kind == "text":
            d.text((it["x"], it["baselines"][0]), it["lines"][0], fill=it["color"],
                   anchor="ms" if it["anchor"] == "middle" else "ls")
    img = img.resize((max(1, w), max(1, h)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _head(d, a, b, col, size):
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    bx, by = b[0] - ux * size * 2, b[1] - uy * size * 2
    d.polygon([b, (bx - uy * size, by + ux * size), (bx + uy * size, by - ux * size)], fill=col)


GLYPH_DOC = __doc__
