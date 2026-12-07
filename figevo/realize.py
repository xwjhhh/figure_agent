"""Deterministic realization: scene graph -> final geometry.

Three fixed steps, none of which calls a model:

* ``infer_layouts``  run once on the plan: records each container's flow axis,
  gap and padding so that later re-layouts follow the planner's own design.
* ``relayout`` (L)   only for containers whose children changed (an edit or a
  rule added, removed, merged or regrouped elements). Re-packs that container
  along its axis and shifts later siblings; everything else stays where the
  planner put it.
* ``hygiene`` (H)    geometric hygiene: grow boxes whose text cannot fit, snap
  near-aligned siblings, push apart overlapping siblings, make containers enclose
  their children, and grow the canvas to the content.
* ``route_edges``    orthogonal connectors computed from the current boxes.

Determinism rules: iterate in sorted order only, never over sets; round output
coordinates to 0.5 px.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from .config import Config
from .scene import Element, Scene
from .shapes import resolve as resolve_shape
from .textfit import FontBook


def _r(v: float) -> float:
    return round(v * 2) / 2


def title_h(e: Element, cfg: Config) -> float:
    return (FontBook.line_height(cfg.title_font_size) + 8.0) if e.label else 0.0


def root_axis(s: Scene) -> str:
    return s.meta.get("root_layout", {}).get("axis", "row")


def axis_of(s: Scene, pid: str | None) -> str:
    if pid is None:
        return root_axis(s)
    return s.el[pid].layout.get("axis", "row")


def _overlap_area(a: Element, b: Element) -> float:
    w = min(a.right, b.right) - max(a.x, b.x)
    h = min(a.bottom, b.bottom) - max(a.y, b.y)
    return w * h if (w > 0 and h > 0) else 0.0


def _union(els: list[Element]) -> tuple[float, float, float, float]:
    return (min(e.x for e in els), min(e.y for e in els),
            max(e.right for e in els), max(e.bottom for e in els))


# ---------------------------------------------------------------------------
# layout hints (run once on the cached plan)
# ---------------------------------------------------------------------------
def _infer(kids: list[Element], cfg: Config) -> tuple[str, float]:
    if len(kids) < 2:
        return "row", cfg.gap
    xs = [k.cx for k in kids]
    ys = [k.cy for k in kids]
    axis = "row" if (max(xs) - min(xs)) >= (max(ys) - min(ys)) else "col"
    if axis == "row":
        ks = sorted(kids, key=lambda k: (k.x, k.id))
        gaps = [b.x - a.right for a, b in zip(ks, ks[1:]) if b.x - a.right > 0]
    else:
        ks = sorted(kids, key=lambda k: (k.y, k.id))
        gaps = [b.y - a.bottom for a, b in zip(ks, ks[1:]) if b.y - a.bottom > 0]
    gap = statistics.median_low(gaps) if gaps else cfg.gap
    return axis, float(min(max(gap, 8.0), 80.0))


def infer_layouts(s: Scene, cfg: Config) -> None:
    for c in s.containers():
        if c.layout.get("axis"):
            continue
        kids = s.children(c.id)
        axis, gap = _infer(kids, cfg)
        pad = cfg.pad
        if kids:
            x0, _, x1, y1 = _union(kids)
            cand = [x0 - c.x, c.right - x1, c.bottom - y1]
            pad = float(min(max(min(cand), 8.0), 40.0))
        c.layout = {"axis": axis, "gap": round(gap, 1), "pad": round(pad, 1)}
    if "root_layout" not in s.meta:
        axis, gap = _infer(s.children(None), cfg)
        s.meta["root_layout"] = {"axis": axis, "gap": round(gap, 1)}


# ---------------------------------------------------------------------------
# L: local re-layout of containers whose children changed
# ---------------------------------------------------------------------------
def _pack(s: Scene, cid: str, cfg: Config) -> None:
    c = s.el[cid]
    kids = s.children(cid)
    lay = c.layout or {}
    axis = lay.get("axis", "row")
    gap = float(lay.get("gap", cfg.gap))
    pad = float(lay.get("pad", cfg.pad))
    th = title_h(c, cfg)
    if not kids:
        return
    # main axis: packed exactly; cross axis: never smaller than the planner made it
    if axis == "row":
        kids.sort(key=lambda k: (k.x, k.order, k.id))
        cross = max(max(k.h for k in kids), c.h - th - 2 * pad)
        cur, top = c.x + pad, c.y + th + pad
        for k in kids:
            s.shift_subtree(k.id, cur - k.x, (top + (cross - k.h) / 2) - k.y)
            cur += k.w + gap
        c.bbox[2] = (cur - gap + pad) - c.x
        c.bbox[3] = th + 2 * pad + cross
    else:
        kids.sort(key=lambda k: (k.y, k.order, k.id))
        cross = max(max(k.w for k in kids), c.w - 2 * pad)
        cur, left = c.y + th + pad, c.x + pad
        for k in kids:
            s.shift_subtree(k.id, (left + (cross - k.w) / 2) - k.x, cur - k.y)
            cur += k.h + gap
        c.bbox[2] = 2 * pad + cross
        c.bbox[3] = (cur - gap + pad) - c.y
    for i, k in enumerate(sorted(kids, key=lambda k: (k.x, k.y, k.id) if axis == "row"
                                 else (k.y, k.x, k.id))):
        k.order = i


def _propagate(s: Scene, cid: str, old: list[float], cfg: Config) -> None:
    c = s.el[cid]
    dw, dh = c.w - old[2], c.h - old[3]
    if abs(dw) < 1e-6 and abs(dh) < 1e-6:
        return
    pid = c.parent
    axis = axis_of(s, pid)
    sibs = [k for k in s.children(pid) if k.id != cid]
    if axis == "row" and dw:
        edge = old[0] + old[2]
        for k in sibs:
            if k.x >= edge - 1:
                s.shift_subtree(k.id, dw, 0)
    if axis == "col" and dh:
        edge = old[1] + old[3]
        for k in sibs:
            if k.y >= edge - 1:
                s.shift_subtree(k.id, 0, dh)
    if pid is None:
        return
    p = s.el[pid]
    pold = list(p.bbox)
    pad = float(p.layout.get("pad", cfg.pad))
    kids = s.children(pid)
    _, _, x1, y1 = _union(kids)
    if axis == "row":
        p.bbox[2] = max(p.w + dw, x1 + pad - p.x)
        p.bbox[3] = max(p.h, y1 + pad - p.y)
    else:
        p.bbox[3] = max(p.h + dh, y1 + pad - p.y)
        p.bbox[2] = max(p.w, x1 + pad - p.x)
    _propagate(s, pid, pold, cfg)


def relayout(s: Scene, dirty: list[str] | set[str], cfg: Config) -> list[str]:
    done = []
    for cid in sorted(set(dirty), key=lambda i: (-s.depth(i) if i in s.el else 0, i)):
        if cid not in s.el or not s.el[cid].is_container:
            continue
        old = list(s.el[cid].bbox)
        _pack(s, cid, cfg)
        _propagate(s, cid, old, cfg)
        done.append(cid)
    return done


# ---------------------------------------------------------------------------
# H: geometric hygiene
# ---------------------------------------------------------------------------
def _text_rect(s: Scene, e: Element, cfg: Config) -> tuple[float, float, float, float] | None:
    """Absolute text area of a shaped leaf, or None to use the default padding."""
    if e.type in ("text", "visual", "op") and not e.shape:
        return None
    sd, params = resolve_shape(s, e)
    if sd is None or not sd.text_box:
        return None
    x, y, w, h = sd.text_rect(e.w, e.h, params)
    return e.x + x, e.y + y, w, h


def asset_layout(s: Scene, e: Element, cfg: Config) -> dict | None:
    """Where an attached asset is drawn, and where the label goes.

    icon    small glyph at the left inside the element's own box, label to its right
    figure  the picture fills the element (no frame), label as a caption below
    """
    v = e.visual or {}
    aid = v.get("asset")
    if not aid or e.is_container:
        return None
    if v.get("mode") == "raster":
        if not v.get("asset_path"):
            return None
    elif aid not in s.meta.get("glyphs", {}):
        return None
    pad = 6.0
    if v.get("placement") == "figure":
        cap = (FontBook.line_height(cfg.font_size) + 2 * cfg.text_vpad) if e.label else 0.0
        text = [e.x + cfg.text_hpad, e.bottom - cap, e.w - 2 * cfg.text_hpad, cap] if cap else None
        return {"place": "figure", "frame": False, "text": text,
                "glyph": [e.x + pad, e.y + pad, e.w - 2 * pad, max(8.0, e.h - 2 * pad - cap)]}
    side = max(8.0, min(e.h - 2 * pad, 0.42 * e.w))
    gx = e.x + pad
    tx = gx + side + pad
    return {"place": "icon", "frame": True, "glyph": [gx, e.y + (e.h - side) / 2, side, side],
            "text": [tx, e.y + cfg.text_vpad, max(1.0, e.right - cfg.text_hpad - tx),
                     max(1.0, e.h - 2 * cfg.text_vpad)]}


def _leaf_text_box(e: Element, cfg: Config, s: Scene | None = None) -> tuple[float, float]:
    lay = asset_layout(s, e, cfg) if s is not None else None
    if lay is not None:
        if lay["place"] == "figure":
            return e.w - 2 * cfg.text_hpad, FontBook.line_height(cfg.font_size) + 2
        return lay["text"][2], lay["text"][3]
    if e.type == "text":
        return e.w, e.h
    if e.type == "visual":
        return e.w - 2 * cfg.text_hpad, FontBook.line_height(cfg.font_size) + 2
    rect = _text_rect(s, e, cfg) if s is not None else None
    if rect is not None:
        return max(1.0, rect[2] - 4), max(1.0, rect[3] - 2)
    if e.type == "op":
        return e.w * 0.8, e.h * 0.8
    return e.w - 2 * cfg.text_hpad, e.h - 2 * cfg.text_vpad


def _grow_for_text(s: Scene, fonts: FontBook, cfg: Config, actions: list) -> None:
    for e in sorted(s.el.values(), key=lambda e: e.id):
        if e.is_container or not e.label or e.type in ("op", "visual"):
            continue
        lay = asset_layout(s, e, cfg)
        if lay is not None and lay["place"] == "figure":
            continue
        bw, bh = _leaf_text_box(e, cfg, s)
        pref = int(e.style.get("font_size", cfg.font_size))
        bold = bool(e.style.get("bold", e.role == "ours"))
        floor = min(pref, max(cfg.min_font_size, cfg.shrink_floor))
        fit = fonts.fit(e.label, bw, bh, pref, floor, bold)
        if not fit["overflow"]:
            continue
        need = fit["h"] + (0 if e.type == "text" else 2 * cfg.text_vpad)
        grow = need - e.h
        if grow > 0:
            old = list(e.bbox)
            e.bbox[1] -= grow / 2
            e.bbox[3] += grow
            actions.append({"step": "grow_for_text", "id": e.id, "dh": round(grow, 1)})
            if e.parent is not None:
                _propagate(s, e.id, old, cfg)


def _snap(s: Scene, cfg: Config, actions: list) -> None:
    parents: list[str | None] = [None] + [c.id for c in s.containers()]
    for pid in parents:
        kids = s.children(pid)
        for attr in ("cy", "cx"):
            ks = sorted(kids, key=lambda k: (getattr(k, attr), k.id))
            groups, cur = [], []
            for k in ks:
                if cur and getattr(k, attr) - getattr(cur[-1], attr) > cfg.snap_eps:
                    groups.append(cur)
                    cur = []
                cur.append(k)
            if cur:
                groups.append(cur)
            for g in groups:
                if len(g) < 2:
                    continue
                vals = [getattr(k, attr) for k in g]
                if max(vals) - min(vals) < 0.25:
                    continue
                target = statistics.median_low(vals)
                for k in g:
                    d = target - getattr(k, attr)
                    if abs(d) >= 0.25:
                        if attr == "cy":
                            s.shift_subtree(k.id, 0, d)
                        else:
                            s.shift_subtree(k.id, d, 0)
                        actions.append({"step": "snap", "id": k.id, "axis": attr, "d": round(d, 1)})


def _resolve_siblings(s: Scene, pid: str | None, cfg: Config, actions: list) -> None:
    g = cfg.min_gap
    for _ in range(60):
        kids = sorted(s.children(pid), key=lambda k: (k.x, k.y, k.id))
        moved = False
        for i, a in enumerate(kids):
            for b in kids[i + 1:]:
                if _overlap_area(a, b) <= 0.5:
                    continue
                pen_x = min(a.right, b.right) - max(a.x, b.x)
                pen_y = min(a.bottom, b.bottom) - max(a.y, b.y)
                if pen_x <= pen_y:
                    dx = (a.right + g - b.x) if b.cx >= a.cx else (a.x - g - b.right)
                    s.shift_subtree(b.id, dx, 0)
                    actions.append({"step": "separate", "id": b.id, "dx": round(dx, 1)})
                else:
                    dy = (a.bottom + g - b.y) if b.cy >= a.cy else (a.y - g - b.bottom)
                    s.shift_subtree(b.id, 0, dy)
                    actions.append({"step": "separate", "id": b.id, "dy": round(dy, 1)})
                moved = True
                break
            if moved:
                break
        if not moved:
            return


def _fit_container(s: Scene, cid: str, cfg: Config, actions: list) -> None:
    c = s.el[cid]
    kids = s.children(cid)
    if not kids:
        return
    pad = float(c.layout.get("pad", cfg.pad))
    th = title_h(c, cfg)
    x0, y0, x1, y1 = _union(kids)
    nx, ny = min(c.x, x0 - pad), min(c.y, y0 - pad - th)
    nr, nb = max(c.right, x1 + pad), max(c.bottom, y1 + pad)
    if (nx, ny, nr, nb) != (c.x, c.y, c.right, c.bottom):
        actions.append({"step": "fit_container", "id": cid})
        c.bbox[:] = [nx, ny, nr - nx, nb - ny]


def _fit_canvas(s: Scene, cfg: Config, actions: list) -> None:
    top = s.children(None)
    if not top:
        return
    x0, y0, x1, y1 = _union(top)
    m = cfg.margin
    dx = m - x0 if x0 < m else 0.0
    dy = m - y0 if y0 < m else 0.0
    if dx or dy:
        for e in top:
            s.shift_subtree(e.id, dx, dy)
        actions.append({"step": "shift_all", "dx": dx, "dy": dy})
    w = max(s.canvas["w"], x1 + dx + m)
    h = max(s.canvas["h"], y1 + dy + m)
    if (w, h) != (s.canvas["w"], s.canvas["h"]):
        actions.append({"step": "grow_canvas", "w": w, "h": h})
    s.canvas["w"], s.canvas["h"] = w, h


def hygiene(s: Scene, fonts: FontBook, cfg: Config) -> list[dict]:
    actions: list[dict] = []
    _grow_for_text(s, fonts, cfg, actions)
    _snap(s, cfg, actions)
    for c in sorted(s.containers(), key=lambda c: (-s.depth(c.id), c.id)):
        _resolve_siblings(s, c.id, cfg, actions)
        _fit_container(s, c.id, cfg, actions)
    _resolve_siblings(s, None, cfg, actions)
    _fit_canvas(s, cfg, actions)
    for e in s.el.values():
        e.bbox[:] = [_r(v) for v in e.bbox]
    s.canvas = {"w": _r(s.canvas["w"]), "h": _r(s.canvas["h"])}
    return actions


# ---------------------------------------------------------------------------
# text layout for rendering
# ---------------------------------------------------------------------------
def layout_texts(s: Scene, fonts: FontBook, cfg: Config) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for e in sorted(s.el.values(), key=lambda e: e.id):
        if not e.label:
            continue
        if e.is_container:
            size = int(e.style.get("font_size", cfg.title_font_size))
            maxw = e.w - 2 * cfg.text_hpad
            fit = fonts.fit(e.label, maxw, FontBook.line_height(size), size,
                            cfg.min_font_size, bold=True, wrap=False)
            line = fonts.truncate(e.label, maxw, fit["size"], True)
            out[e.id] = {"lines": [line], "size": fit["size"], "bold": True,
                         "overflow": line != e.label, "kind": "title"}
            continue
        bw, bh = _leaf_text_box(e, cfg, s)
        lay = asset_layout(s, e, cfg)
        figure = lay is not None and lay["place"] == "figure"
        pref = int(e.style.get("font_size", cfg.font_size))
        bold = bool(e.style.get("bold", e.role == "ours"))
        wrap = e.type not in ("op", "visual") and not figure
        fit = fonts.fit(e.label, bw, bh, pref, cfg.min_font_size, bold, wrap)
        lines = fit["lines"]
        overflow = fit["overflow"]
        if not wrap:
            lines = [fonts.truncate(e.label, bw, fit["size"], bold)]
            overflow = overflow or lines[0] != e.label
        out[e.id] = {"lines": lines, "size": fit["size"], "bold": bold, "overflow": overflow,
                     "kind": "caption" if (e.type == "visual" or figure) else "center"}
        rect = tuple(lay["text"]) if (lay is not None and not figure) else _text_rect(s, e, cfg)
        if rect is not None and e.type != "visual" and not figure:
            out[e.id]["box"] = [round(v, 2) for v in rect]
    return out


# ---------------------------------------------------------------------------
# connector routing
# ---------------------------------------------------------------------------
def _sides(a: Element, b: Element) -> tuple[str, str]:
    sep_h = a.right <= b.x or b.right <= a.x
    sep_v = a.bottom <= b.y or b.bottom <= a.y
    dx, dy = b.cx - a.cx, b.cy - a.cy
    if sep_h and (not sep_v or abs(dx) >= abs(dy)):
        return ("R", "L") if dx > 0 else ("L", "R")
    if sep_v:
        return ("B", "T") if dy > 0 else ("T", "B")
    if abs(dx) >= abs(dy):
        return ("R", "L") if dx > 0 else ("L", "R")
    return ("B", "T") if dy > 0 else ("T", "B")


def _side_point(e: Element, side: str, t: float) -> tuple[float, float]:
    if side == "L":
        return e.x, e.y + t * e.h
    if side == "R":
        return e.right, e.y + t * e.h
    if side == "T":
        return e.x + t * e.w, e.y
    return e.x + t * e.w, e.bottom


def route_edges(s: Scene, cfg: Config) -> dict[str, dict]:
    edges = sorted((x for x in s.edges if x.src in s.el and x.dst in s.el), key=lambda x: x.id)
    sides = {x.id: _sides(s.el[x.src], s.el[x.dst]) for x in edges}
    groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for x in edges:
        ss, ds = sides[x.id]
        groups.setdefault((x.src, ss), []).append((x.id, x.dst))
        groups.setdefault((x.dst, ds), []).append((x.id, x.src))
    frac: dict[tuple[str, str], float] = {}
    count: dict[tuple[str, str], int] = {}
    for (eid, side), members in sorted(groups.items()):
        horiz = side in ("L", "R")
        members.sort(key=lambda m: ((s.el[m[1]].cy if horiz else s.el[m[1]].cx), m[0]))
        k = len(members)
        for i, (xid, _) in enumerate(members):
            frac[(xid, eid)] = (i + 1) / (k + 1)
            count[(xid, eid)] = k
    routes: dict[str, dict] = {}
    for x in edges:
        a, b = s.el[x.src], s.el[x.dst]
        ss, ds = sides[x.id]
        if ss in ("L", "R"):
            lo, hi = max(a.y, b.y), min(a.bottom, b.bottom)
        else:
            lo, hi = max(a.x, b.x), min(a.right, b.right)
        single = count[(x.id, x.src)] == 1 and count[(x.id, x.dst)] == 1
        if single and hi - lo >= cfg.straight_min_overlap:
            mid = (lo + hi) / 2
            if ss in ("L", "R"):
                p0 = (a.right if ss == "R" else a.x, mid)
                p3 = (b.x if ds == "L" else b.right, mid)
            else:
                p0 = (mid, a.bottom if ss == "B" else a.y)
                p3 = (mid, b.y if ds == "T" else b.bottom)
            pts = [p0, p3]
        else:
            p0 = _side_point(a, ss, frac[(x.id, x.src)])
            p3 = _side_point(b, ds, frac[(x.id, x.dst)])
            if ss in ("L", "R"):
                if abs(p0[1] - p3[1]) < 0.5:
                    pts = [p0, p3]
                else:
                    mx = (p0[0] + p3[0]) / 2
                    pts = [p0, (mx, p0[1]), (mx, p3[1]), p3]
            else:
                if abs(p0[0] - p3[0]) < 0.5:
                    pts = [p0, p3]
                else:
                    my = (p0[1] + p3[1]) / 2
                    pts = [p0, (p0[0], my), (p3[0], my), p3]
        pts = [(_r(px), _r(py)) for px, py in pts]
        segs = list(zip(pts, pts[1:]))
        longest = max(segs, key=lambda sg: abs(sg[1][0] - sg[0][0]) + abs(sg[1][1] - sg[0][1]))
        lab = ((longest[0][0] + longest[1][0]) / 2, (longest[0][1] + longest[1][1]) / 2)
        routes[x.id] = {"points": pts, "label_at": lab, "sides": [ss, ds]}
    return routes


# ---------------------------------------------------------------------------
@dataclass
class Realized:
    scene: Scene
    texts: dict
    routes: dict
    hygiene_actions: list = field(default_factory=list)
    relayout_done: list = field(default_factory=list)
    dropped_edges: list = field(default_factory=list)


def realize(scene: Scene, fonts: FontBook, cfg: Config,
            dirty: list[str] | set[str] = ()) -> Realized:
    """Pure function: same scene and dirty set in, same geometry out."""
    s = scene.copy()
    infer_layouts(s, cfg)
    dropped = sorted(x.id for x in s.edges if x.src not in s.el or x.dst not in s.el)
    s.edges = [x for x in s.edges if x.src in s.el and x.dst in s.el]
    done = relayout(s, dirty, cfg)
    actions = hygiene(s, fonts, cfg)
    texts = layout_texts(s, fonts, cfg)
    routes = route_edges(s, cfg)
    return Realized(s, texts, routes, actions, done, dropped)
