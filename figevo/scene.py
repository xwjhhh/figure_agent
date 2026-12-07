"""Scene graph: the program representation of a figure.

Elements carry absolute boxes designed by the planner. Connectors are stored as
relations (src -> dst) and are routed by the renderer from the current boxes, so
moving or resizing an element never leaves a dangling arrow.

Every element has a ``prov`` field: for each attribute (geo, color, label, shape,
visual) the experience entries that set it.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Iterable

ELEMENT_TYPES = ("panel", "group", "module", "data", "op", "text", "visual")
CONTAINER_TYPES = ("panel", "group")
ROLES = ("input", "output", "data", "model", "ours", "baseline", "loss",
         "process", "annotation", "other")
VISUAL_MODES = ("vector", "raster")
ATTRS = ("geo", "color", "emphasis", "label", "shape", "visual")


@dataclass
class Element:
    id: str
    type: str
    label: str = ""
    role: str = "other"
    bbox: list = field(default_factory=lambda: [0.0, 0.0, 120.0, 48.0])
    parent: str | None = None
    order: int = 0
    style: dict = field(default_factory=dict)
    visual: dict = field(default_factory=lambda: {"mode": "vector"})
    layout: dict = field(default_factory=dict)  # containers: {"axis","gap","pad"}
    shape: str = ""                             # "" = default for the type
    prov: dict = field(default_factory=dict)    # attribute -> [entry ids]

    def add_prov(self, attr: str, entry_id: str) -> None:
        lst = self.prov.setdefault(attr, [])
        if entry_id not in lst:
            lst.append(entry_id)

    # geometry helpers -------------------------------------------------------
    @property
    def x(self) -> float: return self.bbox[0]
    @property
    def y(self) -> float: return self.bbox[1]
    @property
    def w(self) -> float: return self.bbox[2]
    @property
    def h(self) -> float: return self.bbox[3]
    @property
    def right(self) -> float: return self.bbox[0] + self.bbox[2]
    @property
    def bottom(self) -> float: return self.bbox[1] + self.bbox[3]
    @property
    def cx(self) -> float: return self.bbox[0] + self.bbox[2] / 2
    @property
    def cy(self) -> float: return self.bbox[1] + self.bbox[3] / 2

    @property
    def is_container(self) -> bool:
        return self.type in CONTAINER_TYPES


@dataclass
class Edge:
    id: str
    src: str
    dst: str
    label: str = ""
    style: dict = field(default_factory=dict)
    prov: dict = field(default_factory=dict)    # {"edge": [entry ids]}


class SceneError(ValueError):
    pass


class Scene:
    def __init__(self, canvas: dict, elements: Iterable[Element] = (),
                 edges: Iterable[Edge] = (), meta: dict | None = None):
        self.canvas = {"w": float(canvas["w"]), "h": float(canvas["h"])}
        self.el: dict[str, Element] = {e.id: e for e in elements}
        self.edges: list[Edge] = list(edges)
        self.meta: dict = dict(meta or {})

    # ---- tree queries (always deterministic: sorted, never set iteration) ----
    def children(self, pid: str | None) -> list[Element]:
        kids = [e for e in self.el.values() if e.parent == pid]
        return sorted(kids, key=lambda e: (e.order, e.id))

    def ancestors(self, eid: str) -> list[str]:
        out, cur = [], self.el[eid].parent
        while cur is not None:
            out.append(cur)
            cur = self.el[cur].parent
        return out

    def depth(self, eid: str) -> int:
        return len(self.ancestors(eid))

    def descendants(self, eid: str) -> list[str]:
        out, stack = [], [eid]
        while stack:
            cur = stack.pop()
            for k in self.children(cur):
                out.append(k.id)
                stack.append(k.id)
        return sorted(out)

    def containers(self) -> list[Element]:
        return sorted((e for e in self.el.values() if e.is_container), key=lambda e: e.id)

    def shift_subtree(self, eid: str, dx: float, dy: float) -> None:
        if dx == 0 and dy == 0:
            return
        for i in [eid] + self.descendants(eid):
            b = self.el[i].bbox
            b[0] += dx
            b[1] += dy

    def new_id(self, prefix: str) -> str:
        n = int(self.meta.get("next_id", 1))
        while f"{prefix}{n}" in self.el or any(e.id == f"{prefix}{n}" for e in self.edges):
            n += 1
        self.meta["next_id"] = n + 1
        return f"{prefix}{n}"

    # ---- serialisation ------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "canvas": dict(self.canvas),
            "elements": [asdict(self.el[k]) for k in sorted(self.el)],
            "edges": [asdict(e) for e in sorted(self.edges, key=lambda e: e.id)],
            "meta": copy.deepcopy(self.meta),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Scene":
        els = [Element(**_clean_el(x)) for x in d.get("elements", [])]
        edges = [Edge(**_clean_edge(x, i)) for i, x in enumerate(d.get("edges", []))]
        return cls(d["canvas"], els, edges, d.get("meta", {}))

    def copy(self) -> "Scene":
        return Scene.from_dict(copy.deepcopy(self.to_dict()))

    def digest(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    # ---- validation -----------------------------------------------------------
    def validate(self) -> list[str]:
        errs: list[str] = []
        if self.canvas["w"] <= 0 or self.canvas["h"] <= 0:
            errs.append("canvas w/h must be positive")
        for e in sorted(self.el.values(), key=lambda e: e.id):
            if e.type not in ELEMENT_TYPES:
                errs.append(f"element {e.id}: unknown type '{e.type}' (use one of {ELEMENT_TYPES})")
            if len(e.bbox) != 4 or e.bbox[2] <= 0 or e.bbox[3] <= 0:
                errs.append(f"element {e.id}: bbox must be [x, y, w, h] with w, h > 0")
            if e.parent is not None:
                if e.parent not in self.el:
                    errs.append(f"element {e.id}: parent '{e.parent}' does not exist")
                elif not self.el[e.parent].is_container:
                    errs.append(f"element {e.id}: parent '{e.parent}' is not a panel/group")
            if e.visual.get("mode", "vector") not in VISUAL_MODES:
                errs.append(f"element {e.id}: visual.mode must be one of {VISUAL_MODES}")
        # cycles
        for e in self.el.values():
            seen, cur = set(), e.parent
            while cur is not None and cur in self.el:
                if cur in seen or cur == e.id:
                    errs.append(f"element {e.id}: parent chain has a cycle")
                    break
                seen.add(cur)
                cur = self.el[cur].parent
        ids = [x.id for x in self.edges]
        if len(ids) != len(set(ids)):
            errs.append("edge ids must be unique")
        for x in self.edges:
            if x.src not in self.el:
                errs.append(f"edge {x.id}: src '{x.src}' does not exist")
            if x.dst not in self.el:
                errs.append(f"edge {x.id}: dst '{x.dst}' does not exist")
            if x.src == x.dst:
                errs.append(f"edge {x.id}: src and dst must differ")
        overlap_ids = set(self.el) & set(ids)
        if overlap_ids:
            errs.append(f"ids used by both elements and edges: {sorted(overlap_ids)}")
        return errs


def _clean_el(x: dict) -> dict:
    allowed = {f for f in Element.__dataclass_fields__}
    d = {k: v for k, v in x.items() if k in allowed}
    d["id"] = str(d["id"])
    d["type"] = str(d.get("type", "module"))
    d["label"] = str(d.get("label", "") or "")
    role = str(d.get("role", "other") or "other")
    d["role"] = role if role in ROLES else "other"
    d["bbox"] = [float(v) for v in d.get("bbox", [0, 0, 120, 48])]
    p = d.get("parent")
    d["parent"] = None if p in (None, "", "null", "root") else str(p)
    d["order"] = int(d.get("order", 0) or 0)
    d["style"] = dict(d.get("style") or {})
    vis = dict(d.get("visual") or {})
    vis.setdefault("mode", "vector")
    d["visual"] = vis
    d["layout"] = dict(d.get("layout") or {})
    d["shape"] = str(d.get("shape") or "")
    prov = d.get("prov") or {}
    d["prov"] = ({str(k): [str(i) for i in v] for k, v in prov.items()}
                 if isinstance(prov, dict) else {})
    return d


def _clean_edge(x: dict, i: int) -> dict:
    return {
        "id": str(x.get("id") or f"edge{i + 1}"),
        "src": str(x["src"]),
        "dst": str(x["dst"]),
        "label": str(x.get("label", "") or ""),
        "style": dict(x.get("style") or {}),
        "prov": ({str(k): [str(i) for i in v] for k, v in (x.get("prov") or {}).items()}
                 if isinstance(x.get("prov"), dict) else {}),
    }


def scene_from_planner(payload: dict, default_canvas: dict) -> Scene:
    """Build a Scene from the planner's submit_scene tool input."""
    canvas = payload.get("canvas") or default_canvas
    try:
        return Scene.from_dict({
            "canvas": canvas,
            "elements": payload.get("elements", []),
            "edges": payload.get("edges", []),
            "meta": {},
        })
    except (KeyError, TypeError, ValueError) as exc:  # malformed fields
        raise SceneError(f"malformed scene: {exc}") from exc
