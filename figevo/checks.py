"""Deterministic checks on a realized figure (no model involved).

``hard_ok`` is the hard gate used everywhere: no unintended overlap, no text that
cannot fit at the minimum font size, no dropped connector.
"""

from __future__ import annotations

from .realize import Realized


def _overlap(a, b) -> float:
    w = min(a.right, b.right) - max(a.x, b.x)
    h = min(a.bottom, b.bottom) - max(a.y, b.y)
    return w * h if (w > 0 and h > 0) else 0.0


def _seg_hits_box(p, q, e, shrink=2.0) -> bool:
    x0, y0, x1, y1 = e.x + shrink, e.y + shrink, e.right - shrink, e.bottom - shrink
    if x0 >= x1 or y0 >= y1:
        return False
    (ax, ay), (bx, by) = p, q
    if abs(ay - by) < 1e-6:  # horizontal
        return y0 < ay < y1 and max(min(ax, bx), x0) < min(max(ax, bx), x1)
    if abs(ax - bx) < 1e-6:  # vertical
        return x0 < ax < x1 and max(min(ay, by), y0) < min(max(ay, by), y1)
    return False


def _segs_cross(p1, p2, q1, q2) -> bool:
    def orient(a, b, c):
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return 0 if abs(v) < 1e-9 else (1 if v > 0 else -1)
    o1, o2 = orient(p1, p2, q1), orient(p1, p2, q2)
    o3, o4 = orient(q1, q2, p1), orient(q1, q2, p2)
    return o1 * o2 < 0 and o3 * o4 < 0


def run_checks(rz: Realized, target_aspect: float | None = None) -> dict:
    s = rz.scene
    els = sorted(s.el.values(), key=lambda e: e.id)
    overlaps = []
    for i, a in enumerate(els):
        anc_a = set(s.ancestors(a.id))
        for b in els[i + 1:]:
            if b.id in anc_a or a.id in set(s.ancestors(b.id)):
                continue
            area = _overlap(a, b)
            if area > 1.0:
                overlaps.append([a.id, b.id, round(area, 1)])
    overflow = sorted(k for k, t in rz.texts.items() if t.get("overflow"))
    leaves = [e for e in els if not e.is_container]
    through = []
    for xid in sorted(rz.routes):
        x = next(e for e in s.edges if e.id == xid)
        skip = {x.src, x.dst, *s.ancestors(x.src), *s.ancestors(x.dst)}
        pts = rz.routes[xid]["points"]
        for e in leaves:
            if e.id in skip:
                continue
            if any(_seg_hits_box(p, q, e) for p, q in zip(pts, pts[1:])):
                through.append([xid, e.id])
    crossings = []
    ids = sorted(rz.routes)
    for i, a in enumerate(ids):
        pa = rz.routes[a]["points"]
        for b in ids[i + 1:]:
            pb = rz.routes[b]["points"]
            if any(_segs_cross(p1, p2, q1, q2)
                   for p1, p2 in zip(pa, pa[1:]) for q1, q2 in zip(pb, pb[1:])):
                crossings.append([a, b])
    empty = sorted(c.id for c in s.containers() if not s.children(c.id))
    aspect = s.canvas["w"] / s.canvas["h"]
    rep = {
        "n_elements": len(els),
        "n_edges": len(rz.routes),
        "overlaps": overlaps,
        "text_overflow": overflow,
        "edge_through_shape": through,
        "edge_crossings": crossings,
        "empty_containers": empty,
        "dropped_edges": rz.dropped_edges,
        "canvas": [s.canvas["w"], s.canvas["h"]],
        "aspect": round(aspect, 3),
    }
    if target_aspect:
        rep["aspect_deviation"] = round(abs(aspect - target_aspect) / target_aspect, 3)
    rep["hard_ok"] = not overlaps and not overflow and not rz.dropped_edges
    return rep


def summarize(rep: dict) -> str:
    parts = [f"hard_ok={rep['hard_ok']}"]
    for key in ("overlaps", "text_overflow", "edge_through_shape", "edge_crossings", "empty_containers"):
        if rep[key]:
            parts.append(f"{key}={rep[key][:6]}{' ...' if len(rep[key]) > 6 else ''}")
    parts.append(f"canvas={rep['canvas']}")
    return "; ".join(parts)
