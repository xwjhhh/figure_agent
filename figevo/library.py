"""Experience library: the only part of the agent that is allowed to change.

Experience is *data* executed by fixed code *after* planning; it never enters the
planner's context. Application order (part of the fixed harness):

    plan S0 -> style       palette + style form, only where the planner left colors unset
            -> conventions element type/role -> shape, only where the planner left the shape unset
            -> assets      concept of the element (from its label) -> glyph or prompt template
            -> rules       condition -> op (same op language as the editor; learned in B3)
            -> S, provenance

Every attribute an entry changes is recorded in the element's (or edge's) provenance,
e.g. prov["visual"] = ["ast_003"], prov["color"] = ["rul_012"]. Attribution (B3)
reads it; the planner, critics and editor never see it.

Entry kinds and payloads
  style       palette {colors, shares, lab, roles, swatches}, params (style form), sources, categories
  shape       def (shape language), sources
  convention  type, role ("*" = any), shape, support
  asset       mode vector|raster, concept, placement figure|icon, glyph | template+slots+slot_roles,
              sources, fidelity
  rule        when {target, type?, role?, concept? | label_concept?, src_role?, dst_role?},
              do (an inducible op without target), sources, precision
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .concepts import tag
from .extract import tfidf
from .glyph import tint
from .ops import OpError, apply_op, edge_features, element_features, install_asset, op_from_signature
from .scene import Scene

KINDS = ("style", "shape", "convention", "asset", "rule")
LEAF_STYLED = ("module", "data", "op", "visual")

CORNER_PX = {"sharp": 0.0, "small": 3.0, "large": 10.0}
STROKE_PX = {"thin": 1.0, "medium": 1.6, "thick": 2.4}
DARK_TEXT = "#212121"


@dataclass
class Entry:
    id: str
    kind: str
    payload: dict = field(default_factory=dict)
    alpha: float = 1.0
    beta: float = 1.0
    created_at: int = 0
    retired: bool = False

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def support(self) -> int:
        return len(self.payload.get("sources", [])) or int(self.payload.get("support", 0))


class ExperienceLibrary:
    def __init__(self, entries: list[Entry] | None = None, meta: dict | None = None):
        self.entries: dict[str, Entry] = {e.id: e for e in (entries or [])}
        self.meta: dict = dict(meta or {})

    def active(self, kind: str) -> list[Entry]:
        items = [e for e in self.entries.values() if e.kind == kind and not e.retired]
        return sorted(items, key=lambda e: (-e.mean, e.id))

    def without(self, entry_id: str) -> "ExperienceLibrary":
        """Copy with one entry removed (counterfactual replay)."""
        return ExperienceLibrary([e for k, e in self.entries.items() if k != entry_id], self.meta)

    def __len__(self) -> int:
        return sum(1 for e in self.entries.values() if not e.retired)

    # ---- application ------------------------------------------------------------
    def apply(self, plan: Scene, ctx: dict | None = None) -> Scene:
        ctx = ctx or {}
        s = plan.copy()
        for e in s.el.values():
            e.prov = {}
        for x in s.edges:
            x.prov = {}
        s.meta.pop("overridden", None)
        applied: dict = {"style": None, "conventions": 0, "assets": 0, "rules": 0}
        style = self.select_style(ctx)
        if style is not None:
            self._apply_style(s, style, override=bool(self.meta.get("style_override", False)))
            applied["style"] = style.id
        applied["conventions"] = self._apply_conventions(s)
        applied["assets"] = self._apply_assets(s)
        applied["rules"] = self._apply_rules(s)
        s.meta["library_size"] = len(self)
        s.meta["applied"] = applied
        return s

    def used_entries(self, s: Scene) -> list[str]:
        """Library entries that changed something in this scene (from provenance)."""
        ids = set()
        for e in s.el.values():
            for lst in e.prov.values():
                ids.update(lst)
        for x in s.edges:
            for lst in x.prov.values():
                ids.update(lst)
        return sorted({i.split("#", 1)[0] for i in ids if i.split("#", 1)[0] in self.entries})

    # style selection: the style of the most similar training paper --------------
    def select_style(self, ctx: dict) -> Entry | None:
        styles = self.active("style")
        if not styles:
            return None
        own = ctx.get("id")
        cands = [st for st in styles if st.payload.get("sources") != [own]]  # never a paper's own style
        cat = ctx.get("category")
        if cat and any(cat in st.payload.get("categories", []) for st in cands):
            cands = [st for st in cands if cat in st.payload.get("categories", [])]
        if not cands:
            return None
        policy = self.meta.get("style_policy", "nearest")
        vecs = self.meta.get("paper_vectors", {})
        if policy == "nearest" and ctx.get("method") and vecs:
            q = tfidf.vector(ctx["method"], self.meta.get("idf", {}))

            def score(st: Entry) -> tuple:
                sims = [tfidf.cosine(q, vecs[p]) for p in st.payload.get("sources", [])
                        if p in vecs and p != own]
                return (-(max(sims) if sims else -1.0), -st.support, st.id)
            return sorted(cands, key=score)[0]
        return sorted(cands, key=lambda st: (-st.support, st.id))[0]

    def _apply_style(self, s: Scene, st: Entry, override: bool = False) -> None:
        pal = st.payload.get("palette", {})
        roles = pal.get("roles", {})
        form = st.payload.get("params", {})
        pid, fid = f"{st.id}#palette", f"{st.id}#params"
        fill_mode = form.get("fill_mode", "light_fill_dark_stroke")
        corner = form.get("corner")
        stroke_px = STROKE_PX.get(form.get("stroke", ""), None)
        emph = form.get("emphasis_by", "color")
        fallback = roles.get("model") or (pal.get("colors") or [None])[0]
        swatches = pal.get("swatches", {})
        fallback_role = "model" if "model" in swatches else (sorted(swatches)[0] if swatches else "")
        for e in sorted(s.el.values(), key=lambda e: e.id):
            if e.is_container:
                gf = form.get("group_frame")
                if e.type == "group" and gf in ("dashed", "solid", "none"):
                    e.style["dash"] = gf == "dashed"
                    if gf == "none":
                        e.style["stroke"] = "none"
                    e.add_prov("shape", fid)
                if e.type == "group" and gf == "background_band":
                    base = roles.get("process") or fallback
                    if base:
                        e.style.update({"fill": tint(base, 0.92), "stroke": "none", "dash": False})
                        e.add_prov("color", pid)
                        e.add_prov("shape", fid)
                continue
            if e.type not in LEAF_STYLED:
                continue
            planner_set = any(k in e.style for k in ("fill", "stroke"))
            color = None if (planner_set and not override) else (roles.get(e.role) or fallback)
            sw = None if (planner_set and not override) else (swatches.get(e.role) or swatches.get(fallback_role))
            if sw and sw.get("fill"):
                # measured on the author figure: copy fill and outline as they were
                from .extract.colors import best_text, luminance
                stroke = sw.get("stroke") or (color if luminance(sw["fill"]) > 0.9 else sw["fill"])
                text = best_text(sw["fill"], DARK_TEXT, prefer_light=fill_mode == "solid_fill_white_text")
                e.style.update({"fill": sw["fill"], "stroke": stroke, "text_color": text})
                e.add_prov("color", pid)
            elif color:
                if fill_mode == "solid_fill_white_text":
                    from .extract.colors import luminance
                    text = "#FFFFFF" if luminance(color) < 0.62 else DARK_TEXT
                    e.style.update({"fill": color, "stroke": color, "text_color": text})
                elif fill_mode == "outline_only":
                    e.style.update({"fill": "#FFFFFF", "stroke": color, "text_color": DARK_TEXT})
                else:
                    e.style.update({"fill": tint(color, 0.85), "stroke": color, "text_color": DARK_TEXT})
                e.add_prov("color", pid)
                e.add_prov("color", fid)
            if corner in CORNER_PX:
                e.style["radius"] = CORNER_PX[corner]
                e.add_prov("shape", fid)
            elif corner == "pill" and e.type in ("module", "data") and not e.shape:
                e.shape = "builtin:pill"
                e.add_prov("shape", fid)
            if stroke_px is not None:
                e.style["stroke_width"] = stroke_px
                e.add_prov("shape", fid)
            if e.role == "ours" and emph in ("bold", "thick_border"):
                if emph == "bold":
                    e.style["bold"] = True
                else:
                    e.style["stroke_width"] = 2 * (stroke_px or 1.4)
                    e.style["emphasis"] = True
                e.add_prov("emphasis", fid)

    def _apply_conventions(self, s: Scene) -> int:
        convs = {(c.payload["type"], c.payload["role"]): c for c in self.active("convention")}
        shapes = {sh.id: sh for sh in self.active("shape")}
        n = 0
        for e in sorted(s.el.values(), key=lambda e: e.id):
            if e.is_container or e.type not in ("module", "data", "op"):
                continue
            if e.shape:            # the planner chose a shape: keep it
                continue
            conv = convs.get((e.type, e.role)) or convs.get((e.type, "*"))
            if conv is None:
                continue
            sid = conv.payload["shape"]
            if sid.startswith("builtin:"):
                e.shape = sid
            elif sid in shapes:
                e.shape = sid
                s.meta.setdefault("shapes", {})[sid] = shapes[sid].payload["def"]
                e.add_prov("shape", sid)
            else:
                continue
            e.add_prov("shape", conv.id)
            n += 1
        return n

    def best_asset(self, concept: str) -> Entry | None:
        cands = [a for a in self.active("asset") if a.payload.get("concept") == concept]
        if not cands:
            return None
        return sorted(cands, key=lambda a: (-a.mean, -a.support,
                                            -float(a.payload.get("fidelity", {}).get("score", 0)), a.id))[0]

    def _apply_assets(self, s: Scene) -> int:
        n = 0
        for e in sorted(s.el.values(), key=lambda e: e.id):
            if e.is_container or e.type not in ("module", "data") or e.visual.get("asset"):
                continue
            a = self.best_asset(tag(e.label, e.type, e.role))
            if a is None:
                continue
            install_asset(s, e, a)
            e.add_prov("visual", a.id)
            n += 1
        return n

    @staticmethod
    def rule_matches(when: dict, feats: dict) -> bool:
        return all(feats.get(k) == v for k, v in when.items() if k != "target")

    def _apply_rules(self, s: Scene) -> int:
        from .ops import snapshot_attr
        n = 0
        # least trusted first, so the most trusted rule has the last word on an attribute
        for r in sorted(self.active("rule"), key=lambda r: (r.mean, r.id)):
            when, sig = r.payload["when"], tuple(_tuplify(r.payload["do"]))
            if when.get("target") == "edge":
                for x in sorted(s.edges, key=lambda x: x.id):
                    if not self.rule_matches(when, edge_features(s, x)):
                        continue
                    before = snapshot_attr(s, "edge", x.id, "edge")["value"]
                    try:
                        apply_op(s, op_from_signature(sig, x.id), self)
                    except OpError:
                        continue
                    if snapshot_attr(s, "edge", x.id, "edge")["value"] != before:
                        x.prov.setdefault("edge", []).append(r.id)
                        n += 1
                continue
            for e in sorted(s.el.values(), key=lambda e: e.id):
                if e.is_container or not self.rule_matches(when, element_features(s, e)):
                    continue
                op = op_from_signature(sig, e.id)
                attr = {"set_color": "color", "emphasize": "emphasis", "set_shape": "shape",
                        "use_asset": "visual", "clear_asset": "visual"}[op["op"]]
                before = snapshot_attr(s, "element", e.id, attr)["value"]
                try:
                    apply_op(s, op, self)
                except OpError:
                    continue
                if snapshot_attr(s, "element", e.id, attr)["value"] != before:
                    full = op["op"] in ("use_asset", "clear_asset", "set_shape", "emphasize") or \
                        (op["op"] == "set_color" and "fill" in op and "stroke" in op)
                    if full:
                        # the rule replaces the attribute: earlier writers no longer show
                        for old in e.prov.get(attr, []):
                            s.meta.setdefault("overridden", []).append(
                                {"entry": old.split("#", 1)[0], "by": r.id, "element": e.id, "attr": attr})
                        e.prov[attr] = []
                    e.add_prov(attr, r.id)
                    if op["op"] == "use_asset":
                        e.add_prov("visual", op["asset"])
                    n += 1
        return n

    def snapshot(self) -> dict:
        return {"meta": json.loads(json.dumps(self.meta)),
                "entries": [asdict(self.entries[k]) for k in sorted(self.entries)]}

    @classmethod
    def from_snapshot(cls, data: dict) -> "ExperienceLibrary":
        return cls([Entry(**d) for d in data.get("entries", [])], data.get("meta", {}))

    # ---- persistence --------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        data = {"meta": self.meta,
                "entries": [asdict(self.entries[k]) for k in sorted(self.entries)]}
        Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path | None) -> "ExperienceLibrary":
        if not path or not Path(path).exists():
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, list):  # old format
            return cls([Entry(**d) for d in data])
        return cls([Entry(**d) for d in data.get("entries", [])], data.get("meta", {}))


def _tuplify(x):
    """JSON turns signature tuples into lists; turn them back (one level deep)."""
    return [tuple(v) if isinstance(v, list) else v for v in x]
