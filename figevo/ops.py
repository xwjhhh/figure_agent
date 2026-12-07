"""One typed edit vocabulary, shared by the editor (B2) and by learned rules (B3).

An op changes one attribute of one element or edge. Because the editor and the
rules speak the same language, an accepted edit can be generalized into a rule
(condition -> the same op) and checked by replaying it on other papers' plans.

    op               target    attribute  inducible  arguments
    set_color        element   color      yes        fill, stroke, text_color
    emphasize        element   emphasis   yes        on
    set_shape        element   shape      yes        shape
    use_asset        element   visual     yes        asset, placement?
    clear_asset      element   visual     yes        -
    set_edge_style   edge      edge       yes        dash, color, width, arrow
    set_label        element   label      no         label
    set_bbox         element   geo        no         bbox
    set_parent       element   geo        no         parent
    delete           element   geo        no         -
    merge            element   geo        no         others, label
    add              -         geo        no         element

"Inducible" ops do not depend on the paper's content, so they can become rules.
"""

from __future__ import annotations

import copy
import re

from .concepts import tag
from .imagegen import fill_template
from .scene import CONTAINER_TYPES, ELEMENT_TYPES, ROLES, Element, Scene
from .shapes import BUILTIN

OPS = {
    "set_color": ("element", "color", True),
    "emphasize": ("element", "emphasis", True),
    "set_shape": ("element", "shape", True),
    "use_asset": ("element", "visual", True),
    "clear_asset": ("element", "visual", True),
    "set_edge_style": ("edge", "edge", True),
    "set_label": ("element", "label", False),
    "set_bbox": ("element", "geo", False),
    "set_parent": ("element", "geo", False),
    "delete": ("element", "geo", False),
    "merge": ("element", "geo", False),
    "add": ("none", "geo", False),
}
INDUCIBLE = tuple(k for k, v in OPS.items() if v[2])
_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")

OP_SCHEMA = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": list(OPS)},
        "target": {"type": "string", "description": "element id or edge id"},
        "fill": {"type": "string"}, "stroke": {"type": "string"}, "text_color": {"type": "string"},
        "on": {"type": "boolean"},
        "shape": {"type": "string"},
        "asset": {"type": "string"}, "placement": {"type": "string", "enum": ["figure", "icon"]},
        "dash": {"type": "boolean"}, "color": {"type": "string"}, "width": {"type": "number"},
        "arrow": {"type": "string", "enum": ["none", "end", "start", "both"]},
        "label": {"type": "string"},
        "bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
        "parent": {"type": ["string", "null"]},
        "others": {"type": "array", "items": {"type": "string"}},
        "element": {"type": "object"},
        "addresses": {"type": "array", "items": {"type": "string"},
                      "description": "ids of the diagnoses this op fixes"},
    },
    "required": ["op"],
}


class OpError(ValueError):
    pass


def _color(v, field: str) -> str:
    if v == "none" or (isinstance(v, str) and _HEX.match(v)):
        return v.upper() if v != "none" else v
    raise OpError(f"{field} must be #RRGGBB or none")


def _el(s: Scene, op: dict) -> Element:
    t = op.get("target")
    if t not in s.el:
        raise OpError(f"unknown element '{t}'")
    return s.el[t]


# ---- assets -------------------------------------------------------------------
def install_asset(s: Scene, e: Element, entry, placement: str | None = None) -> None:
    """Attach an asset entry to an element (pure data; drawn by the renderer)."""
    p = entry.payload
    place = placement or p.get("placement", "icon")
    if place == "figure" and e.h < 70:
        place = "icon"          # a flat box cannot hold a picture and a caption
    if p.get("mode") == "raster":
        slots = dict(p.get("slots", {}))
        for name, role in sorted(p.get("slot_roles", {}).items()):
            if role == "content":
                slots[name] = e.label or p.get("concept", "")
        e.visual = {"mode": "raster", "asset": entry.id, "placement": place,
                    "prompt": fill_template(p["template"], slots), "seed": 0,
                    "gen_size": list(p.get("gen_size", [512, 512])),
                    "gen_model": p.get("gen_model", "?")}
    else:
        s.meta.setdefault("glyphs", {})[entry.id] = p["glyph"]
        params = {}
        for name, spec in sorted((p["glyph"].get("params") or {}).items()):
            bind = spec.get("bind")
            if bind == "main":
                params[name] = e.style.get("stroke") or e.style.get("fill") or spec.get("default")
            elif bind == "label":
                params[name] = e.label[:20]
        e.visual = {"mode": "vector", "asset": entry.id, "placement": place, "params": params}


# ---- application ----------------------------------------------------------------
def apply_op(s: Scene, op: dict, library=None) -> list[tuple[str, str, str]]:
    """Apply one op in place. Returns the touched (kind, id, attribute) triples."""
    name = op.get("op")
    if name not in OPS:
        raise OpError(f"unknown op '{name}'")
    kind, attr, _ = OPS[name]
    if name == "add":
        d = dict(op.get("element") or {})
        if d.get("type") not in ELEMENT_TYPES or d.get("type") == "visual":
            raise OpError("add: element.type must be a planner element type")
        d["id"] = str(d.get("id") or s.new_id("n"))
        if d["id"] in s.el:
            raise OpError(f"add: id '{d['id']}' exists")
        if d.get("parent") not in (None, "") and d["parent"] not in s.el:
            raise OpError("add: unknown parent")
        bb = d.get("bbox")
        if not (isinstance(bb, list) and len(bb) == 4 and bb[2] > 0 and bb[3] > 0):
            raise OpError("add: bbox [x, y, w, h] required")
        role = d.get("role", "other")
        s.el[d["id"]] = Element(id=d["id"], type=d["type"], label=str(d.get("label", ""))[:120],
                                role=role if role in ROLES else "other",
                                bbox=[float(v) for v in bb], parent=d.get("parent") or None,
                                order=int(d.get("order", 99)))
        return [("element", d["id"], "geo")]
    if kind == "edge":
        t = op.get("target")
        edge = next((x for x in s.edges if x.id == t), None)
        if edge is None:
            raise OpError(f"unknown edge '{t}'")
        if "dash" in op:
            edge.style["dash"] = bool(op["dash"])
        if "color" in op:
            edge.style["color"] = _color(op["color"], "color")
        if "width" in op:
            edge.style["width"] = max(0.5, min(5.0, float(op["width"])))
        if "arrow" in op:
            edge.style["arrow"] = op["arrow"]
        return [("edge", edge.id, "edge")]

    e = _el(s, op)
    if name == "set_color":
        if not any(k in op for k in ("fill", "stroke", "text_color")):
            raise OpError("set_color needs fill, stroke or text_color")
        for k in ("fill", "stroke", "text_color"):
            if k in op:
                e.style[k] = _color(op[k], k)
    elif name == "emphasize":
        on = bool(op.get("on", True))
        if on:
            e.style.update({"emphasis": True, "bold": True})
        else:
            e.style.pop("emphasis", None)
            e.style["bold"] = False
    elif name == "set_shape":
        sh = str(op.get("shape", ""))
        base = sh.split(":", 1)[1] if sh.startswith("builtin:") else sh
        if base in BUILTIN:
            e.shape = f"builtin:{base}"
        elif sh in s.meta.get("shapes", {}):
            e.shape = sh
        else:
            raise OpError(f"unknown shape '{sh}' (use one of {list(BUILTIN)})")
        if e.is_container:
            raise OpError("containers keep their frame shape")
    elif name == "use_asset":
        if library is None or op.get("asset") not in library.entries:
            raise OpError(f"unknown asset '{op.get('asset')}'")
        entry = library.entries[op["asset"]]
        if entry.kind != "asset" or entry.retired:
            raise OpError(f"'{op['asset']}' is not an active asset")
        if e.is_container or e.type in ("text", "op"):
            raise OpError("assets go on module or data elements")
        install_asset(s, e, entry, op.get("placement"))
    elif name == "clear_asset":
        e.visual = {"mode": "vector"}
    elif name == "set_label":
        e.label = str(op.get("label", ""))[:120]
    elif name == "set_bbox":
        bb = op.get("bbox") or []
        if len(bb) != 4 or bb[2] <= 0 or bb[3] <= 0:
            raise OpError("bbox must be [x, y, w, h] with w, h > 0")
        e.bbox = [float(v) for v in bb]
    elif name == "set_parent":
        p = op.get("parent")
        if p is not None and (p not in s.el or s.el[p].type not in CONTAINER_TYPES or p == e.id
                              or p in s.descendants(e.id)):
            raise OpError("parent must be another panel/group (not a descendant)")
        e.parent = p
    elif name == "delete":
        for k in s.children(e.id):
            k.parent = e.parent
        del s.el[e.id]
        s.edges = [x for x in s.edges if x.src != e.id and x.dst != e.id]
    elif name == "merge":
        others = [o for o in op.get("others", []) if o in s.el and o != e.id]
        if not others:
            raise OpError("merge needs other element ids")
        boxes = [e.bbox] + [s.el[o].bbox for o in others]
        x0 = min(b[0] for b in boxes)
        y0 = min(b[1] for b in boxes)
        x1 = max(b[0] + b[2] for b in boxes)
        y1 = max(b[1] + b[3] for b in boxes)
        e.bbox = [x0, y0, x1 - x0, y1 - y0]
        if op.get("label"):
            e.label = str(op["label"])[:120]
        for o in others:
            for x in s.edges:
                if x.src == o:
                    x.src = e.id
                if x.dst == o:
                    x.dst = e.id
            del s.el[o]
        s.edges = [x for x in s.edges if x.src != x.dst]
        return [("element", e.id, "geo"), ("element", e.id, "label")] + \
               [("element", o, "geo") for o in others]
    return [("element", e.id, attr)]


def signature(op: dict) -> tuple:
    """Content-free description of an inducible op (what a rule would do)."""
    name = op["op"]
    if name == "set_color":
        return (name,) + tuple((k, op[k].upper()) for k in ("fill", "stroke", "text_color") if k in op)
    if name == "emphasize":
        return (name, bool(op.get("on", True)))
    if name == "set_shape":
        sh = op["shape"]
        return (name, sh if ":" in sh or sh not in BUILTIN else f"builtin:{sh}")
    if name == "use_asset":
        return (name, op["asset"])
    if name == "clear_asset":
        return (name,)
    if name == "set_edge_style":
        return (name,) + tuple((k, op[k]) for k in ("dash", "color", "width", "arrow") if k in op)
    raise OpError(f"{name} is not inducible")


def op_from_signature(sig: tuple, target: str) -> dict:
    name = sig[0]
    op = {"op": name, "target": target}
    if name == "emphasize":
        op["on"] = sig[1]
    elif name == "set_shape":
        op["shape"] = sig[1]
    elif name == "use_asset":
        op["asset"] = sig[1]
    else:
        for k, v in sig[1:]:
            op[k] = v
    return op


# ---- scene description (for critics and the editor; never contains provenance) ----
def element_features(s: Scene, e: Element) -> dict:
    return {"type": e.type, "role": e.role, "concept": tag(e.label, e.type, e.role)}


def edge_features(s: Scene, x) -> dict:
    src, dst = s.el.get(x.src), s.el.get(x.dst)
    return {"label_concept": tag(x.label) if x.label else "none",
            "src_role": src.role if src else "", "dst_role": dst.role if dst else ""}


def describe(s: Scene) -> dict:
    els = []
    for e in sorted(s.el.values(), key=lambda e: e.id):
        d = {"id": e.id, "type": e.type, "role": e.role, "label": e.label,
             "concept": tag(e.label, e.type, e.role), "parent": e.parent,
             "bbox": [round(v) for v in e.bbox]}
        if not e.is_container and e.type != "text":
            d.update({"shape": e.shape or "default", "fill": e.style.get("fill", "default"),
                      "stroke": e.style.get("stroke", "default"),
                      "emphasis": bool(e.style.get("emphasis", False))})
            if e.visual.get("asset"):
                d["asset"] = e.visual["asset"]
                d["placement"] = e.visual.get("placement")
        els.append(d)
    edges = [{"id": x.id, "src": x.src, "dst": x.dst, "label": x.label,
              "dash": bool(x.style.get("dash", False)), "color": x.style.get("color", "default")}
             for x in sorted(s.edges, key=lambda x: x.id)]
    return {"elements": els, "edges": edges}


def snapshot_attr(s: Scene, kind: str, tid: str, attr: str) -> dict:
    """Value and provenance of one attribute (for edit records)."""
    if kind == "edge":
        x = next((x for x in s.edges if x.id == tid), None)
        return {} if x is None else {"value": copy.deepcopy(x.style), "prov": list(x.prov.get("edge", []))}
    e = s.el.get(tid)
    if e is None:
        return {}
    val = {"color": {k: e.style.get(k) for k in ("fill", "stroke", "text_color")},
           "emphasis": {k: e.style.get(k) for k in ("emphasis", "bold", "stroke_width")},
           "shape": e.shape, "visual": copy.deepcopy(e.visual), "label": e.label,
           "geo": list(e.bbox)}.get(attr)
    return {"value": val, "prov": list(e.prov.get(attr, []))}
