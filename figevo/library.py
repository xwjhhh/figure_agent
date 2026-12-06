"""Experience library: the only part of the agent that is allowed to change.

Experience is *data* executed by fixed code *after* planning; it never enters a
model's context. Application order (part of the fixed harness):

    plan S0 -> style (palette + style form) -> conventions (type/role -> shape)
            -> [templates, rules, assets: not used in B1] -> S, provenance

Every attribute an entry sets is recorded in the element's provenance, e.g.
``prov["color"] = ["sty_004#palette"]`` or ``prov["shape"] = ["conv_data_input", "shp_002"]``.

Entry kinds
  style       payload: palette {colors, shares, lab, roles, emphasis}, params (style form),
              sources (training papers), categories
  shape       payload: def (shape language), sources, score
  convention  payload: type, role ("*" = any), shape ("builtin:<name>" or shape id), support
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .extract import tfidf
from .render import tint
from .scene import Scene

KINDS = ("style", "shape", "convention", "template", "rule", "asset")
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
        applied: dict = {"style": None, "conventions": 0}
        style = self.select_style(ctx)
        if style is not None:
            self._apply_style(s, style)
            applied["style"] = style.id
        applied["conventions"] = self._apply_conventions(s)
        s.meta["library_size"] = len(self)
        s.meta["applied"] = applied
        return s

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

    def _apply_style(self, s: Scene, st: Entry) -> None:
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
            color = roles.get(e.role) or fallback
            sw = swatches.get(e.role) or swatches.get(fallback_role)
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
            if e.role == "ours":
                if emph == "bold":
                    e.style["bold"] = True
                elif emph == "thick_border":
                    e.style["stroke_width"] = 2 * (stroke_px or 1.4)
                    e.style["emphasis"] = True
                e.add_prov("color" if emph == "color" else "shape", fid)

    def _apply_conventions(self, s: Scene) -> int:
        convs = {(c.payload["type"], c.payload["role"]): c for c in self.active("convention")}
        shapes = {sh.id: sh for sh in self.active("shape")}
        n = 0
        for e in sorted(s.el.values(), key=lambda e: e.id):
            if e.is_container or e.type not in ("module", "data", "op"):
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
