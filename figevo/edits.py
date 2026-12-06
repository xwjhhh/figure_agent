"""Edit algebra: typed, design-level operations on the scene graph.

Pure geometric hygiene (alignment, overlap, text fitting, arrow routing) is done
automatically by ``realize.hygiene`` and is deliberately *not* offered here, so
that every recorded edit reflects a design decision.

``apply_edit`` is deterministic: it returns a new scene plus the set of
containers whose children changed (to be re-laid out by ``realize.relayout``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .scene import ELEMENT_TYPES, ROLES, Edge, Element, Scene

CATEGORIES = {
    "content": "what is shown: drop redundant parts, add missing steps, merge fragments",
    "emphasis": "make the paper's contribution stand out, de-emphasize background parts",
    "hierarchy": "grouping, panels, reading order, main flow direction",
    "visual_language": "consistent meaning of colors, shapes, line styles and icons",
    "composition": "overall layout, balance, whitespace, placement of key elements",
    "metaphor": "abstract box vs concrete icon/illustration, choice of imagery",
}

# op -> (effort weight, short description, required args, optional args)
OPS: dict[str, tuple[int, str, tuple, tuple]] = {
    "relabel": (1, "change an element's text", ("id", "label"), ()),
    "restyle": (1, "change fill/stroke/text color, dash or bold of one element",
                ("id",), ("fill", "stroke", "text_color", "dash", "bold", "font_size")),
    "emphasize": (3, "turn emphasis on/off for an element", ("id",), ("on",)),
    "remove": (2, "delete an element (and its children and connectors)", ("id",), ()),
    "add": (2, "add a new element inside a container (or top level)",
            ("type", "label"), ("parent", "after", "role", "w", "h", "concept")),
    "merge": (3, "merge sibling elements into the first one", ("ids", "label"), ()),
    "collapse": (3, "fold repeated sibling elements into one 'xN' element", ("ids",), ("label",)),
    "regroup": (3, "move elements into an existing container or wrap them in a new group",
                ("ids",), ("into", "new_group_label")),
    "move": (3, "move an element (with its children) by dx, dy for a design reason",
             ("id", "dx", "dy"), ()),
    "resize": (2, "set an element's width and height", ("id", "w", "h"), ()),
    "add_edge": (1, "add a connector", ("src", "dst"), ("label", "dash")),
    "remove_edge": (1, "delete a connector", ("id",), ()),
    "convert": (2, "switch an element between vector shape and image-model illustration",
                ("id", "mode"), ("concept",)),
    "replace_asset": (2, "change the illustration concept of a visual element", ("id", "concept"), ()),
    "relayout": (5, "change a container's flow direction (row/col) and re-pack it",
                 ("id", "axis"), ()),
}


class EditError(ValueError):
    pass


@dataclass
class EditResult:
    scene: Scene
    dirty: set = field(default_factory=set)
    info: dict = field(default_factory=dict)


def edit_cost(op: str) -> int:
    return OPS[op][0]


def tool_schema(max_items: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "edits": {
                "type": "array", "minItems": 1, "maxItems": max_items,
                "items": {
                    "type": "object",
                    "properties": {
                        "op": {"type": "string", "enum": sorted(OPS)},
                        "category": {"type": "string", "enum": sorted(CATEGORIES)},
                        "reason": {"type": "string", "minLength": 3},
                        "args": {"type": "object"},
                    },
                    "required": ["op", "category", "reason", "args"],
                },
            }
        },
        "required": ["edits"],
    }


def describe_ops() -> str:
    lines = []
    for op in sorted(OPS):
        cost, desc, req, opt = OPS[op]
        lines.append(f"- {op}(required: {', '.join(req) or '-'}; optional: {', '.join(opt) or '-'})"
                     f" [cost {cost}]: {desc}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
def _need(s: Scene, eid, what="element") -> Element:
    if not isinstance(eid, str) or eid not in s.el:
        raise EditError(f"{what} '{eid}' does not exist")
    return s.el[eid]


def _need_siblings(s: Scene, ids) -> list[Element]:
    if not isinstance(ids, list) or len(ids) < 2:
        raise EditError("'ids' must be a list of at least two element ids")
    els = [_need(s, i) for i in ids]
    parents = {e.parent for e in els}
    if len(parents) != 1:
        raise EditError("all elements in 'ids' must share the same parent")
    return els


def _remove_element(s: Scene, eid: str) -> None:
    gone = set([eid] + s.descendants(eid))
    for i in sorted(gone):
        del s.el[i]
    s.edges = [x for x in s.edges if x.src not in gone and x.dst not in gone]


def _redirect_edges(s: Scene, frm: list[str], to: str) -> None:
    seen = set()
    kept = []
    for x in sorted(s.edges, key=lambda x: x.id):
        src = to if x.src in frm else x.src
        dst = to if x.dst in frm else x.dst
        if src == dst or (src, dst) in seen:
            continue
        seen.add((src, dst))
        x.src, x.dst = src, dst
        kept.append(x)
    s.edges = kept


def apply_edit(scene: Scene, edit: dict, new_element_size=(150.0, 56.0)) -> EditResult:
    op = edit.get("op")
    if op not in OPS:
        raise EditError(f"unknown op '{op}'")
    args = edit.get("args") or {}
    _, _, req, opt = OPS[op]
    missing = [a for a in req if a not in args]
    if missing:
        raise EditError(f"{op}: missing args {missing}")
    unknown = sorted(set(args) - set(req) - set(opt))
    if unknown:
        raise EditError(f"{op}: unknown args {unknown}")
    s = scene.copy()
    dirty: set = set()
    info: dict = {}

    if op == "relabel":
        _need(s, args["id"]).label = str(args["label"])
    elif op == "restyle":
        e = _need(s, args["id"])
        for k in ("fill", "stroke", "text_color", "dash", "bold", "font_size"):
            if k in args:
                e.style[k] = args[k]
    elif op == "emphasize":
        _need(s, args["id"]).style["emphasis"] = bool(args.get("on", True))
    elif op == "remove":
        e = _need(s, args["id"])
        dirty.add(e.parent)
        _remove_element(s, e.id)
    elif op == "add":
        etype = args["type"]
        if etype not in ELEMENT_TYPES:
            raise EditError(f"add: type must be one of {ELEMENT_TYPES}")
        parent = args.get("parent")
        if parent is not None and (parent not in s.el or not s.el[parent].is_container):
            raise EditError(f"add: parent '{parent}' is not an existing panel/group")
        w = float(args.get("w", new_element_size[0]))
        h = float(args.get("h", new_element_size[1]))
        after = args.get("after")
        if after is not None:
            a = _need(s, after, "after-element")
            if a.parent != parent:
                raise EditError("add: 'after' must be a child of the same parent")
            x, y = a.right + 1, a.cy - h / 2
        else:
            kids = s.children(parent)
            if kids:
                last = max(kids, key=lambda k: (k.right, k.id))
                x, y = last.right + 1, last.cy - h / 2
            elif parent is not None:
                x, y = s.el[parent].x + 20, s.el[parent].y + 40
            else:
                x, y = 40.0, 40.0
        nid = s.new_id("n")
        role = args.get("role", "other")
        vis = {"mode": "raster", "concept": str(args.get("concept") or args["label"])} \
            if etype == "visual" else {"mode": "vector"}
        s.el[nid] = Element(id=nid, type=etype, label=str(args["label"]),
                            role=role if role in ROLES else "other", bbox=[x, y, w, h],
                            parent=parent, order=10_000, visual=vis)
        dirty.add(parent)
        info["new_id"] = nid
    elif op in ("merge", "collapse"):
        els = sorted(_need_siblings(s, args["ids"]), key=lambda e: (e.x, e.y, e.id))
        keep, rest = els[0], els[1:]
        if any(e.is_container for e in els):
            raise EditError(f"{op}: cannot merge panels/groups")
        if op == "merge":
            keep.label = str(args["label"])
        else:
            base = args.get("label") or keep.label
            keep.label = f"{base} ×{len(els)}" if "×" not in str(base) else str(base)
        _redirect_edges(s, [e.id for e in rest], keep.id)
        for e in rest:
            _remove_element(s, e.id)
        dirty.add(keep.parent)
        info["kept"] = keep.id
    elif op == "regroup":
        ids = args["ids"]
        if not isinstance(ids, list) or not ids:
            raise EditError("regroup: 'ids' must be a non-empty list")
        els = [_need(s, i) for i in ids]
        into = args.get("into")
        if into is not None:
            tgt = _need(s, into, "container")
            if not tgt.is_container:
                raise EditError("regroup: 'into' must be a panel/group")
            if any(into == e.id or into in s.descendants(e.id) for e in els):
                raise EditError("regroup: cannot move an element into itself")
            for e in els:
                dirty.add(e.parent)
                e.parent = into
                e.order = 10_000
            dirty.add(into)
        else:
            label = args.get("new_group_label")
            if not label:
                raise EditError("regroup: give 'into' or 'new_group_label'")
            parents = {e.parent for e in els}
            if len(parents) != 1:
                raise EditError("regroup: to wrap in a new group, elements must share a parent")
            parent = parents.pop()
            x0 = min(e.x for e in els) - 16
            y0 = min(e.y for e in els) - 40
            x1 = max(e.right for e in els) + 16
            y1 = max(e.bottom for e in els) + 16
            gid = s.new_id("g")
            s.el[gid] = Element(id=gid, type="group", label=str(label), parent=parent,
                                bbox=[x0, y0, x1 - x0, y1 - y0], order=min(e.order for e in els))
            for e in els:
                e.parent = gid
            dirty.update({gid, parent})
            info["new_id"] = gid
    elif op == "move":
        e = _need(s, args["id"])
        s.shift_subtree(e.id, float(args["dx"]), float(args["dy"]))
    elif op == "resize":
        e = _need(s, args["id"])
        w, h = float(args["w"]), float(args["h"])
        if w <= 0 or h <= 0:
            raise EditError("resize: w and h must be positive")
        e.bbox[2], e.bbox[3] = w, h
        if e.is_container:
            dirty.add(e.id)
    elif op == "add_edge":
        _need(s, args["src"]), _need(s, args["dst"])
        if args["src"] == args["dst"]:
            raise EditError("add_edge: src and dst must differ")
        xid = s.new_id("x")
        s.edges.append(Edge(id=xid, src=args["src"], dst=args["dst"],
                            label=str(args.get("label", "")),
                            style={"dash": bool(args.get("dash", False))}))
        info["new_id"] = xid
    elif op == "remove_edge":
        if args["id"] not in {x.id for x in s.edges}:
            raise EditError(f"remove_edge: connector '{args['id']}' does not exist")
        s.edges = [x for x in s.edges if x.id != args["id"]]
    elif op == "convert":
        e = _need(s, args["id"])
        mode = args["mode"]
        if mode not in ("raster", "vector"):
            raise EditError("convert: mode must be 'raster' or 'vector'")
        if e.is_container:
            raise EditError("convert: panels/groups cannot be converted")
        if mode == "raster":
            e.type = "visual"
            e.visual = {"mode": "raster", "concept": str(args.get("concept") or e.label)}
        else:
            e.type = "module" if e.type == "visual" else e.type
            e.visual = {"mode": "vector"}
    elif op == "replace_asset":
        e = _need(s, args["id"])
        if e.visual.get("mode") != "raster":
            raise EditError("replace_asset: element is not an illustration; use convert first")
        e.visual = {"mode": "raster", "concept": str(args["concept"])}
    elif op == "relayout":
        e = _need(s, args["id"])
        if not e.is_container:
            raise EditError("relayout: id must be a panel/group")
        if args["axis"] not in ("row", "col"):
            raise EditError("relayout: axis must be 'row' or 'col'")
        e.layout = {**e.layout, "axis": args["axis"]}
        dirty.add(e.id)

    errs = s.validate()
    if errs:
        raise EditError(f"{op}: result is invalid: {errs[:3]}")
    return EditResult(s, {d for d in dirty if d is not None}, info)
