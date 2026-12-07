"""B1 (M1): learn reusable visual vocabulary from human figures, no edit signal.

Per training paper (every step cached under <out>/papers/<id>/):

  segment     SAM (API) or the local fallback -> masks with exact pixel extents
  group       vision model: masks -> elements (type, concept, role, label, placement, ...)
  boxes       module/data/op boxes: measured fill/stroke per role, style form,
              built-in shape per (type, role)   -> styles and conventions (as before)
  visuals     for each drawn element:
                route       discriminator: vector, raster, or vector-then-raster
                reconstruct vector glyph agent / raster template agent
                verify      fidelity.metric (deterministic) AND fidelity.judge (model)
              -> asset candidates

Across papers (build_library): candidates of the same concept that render alike are
merged (support = number of papers); admitted candidates become asset entries.
"""

from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from ..data import Sample
from ..extract.aggregate import build_library as build_styles
from ..extract.colors import assign_roles, element_palette, role_swatches
from ..extract.run import ExtractConfig
from ..imagegen import ImageCache, ImageGen
from ..library import Entry, ExperienceLibrary
from ..llm import LLMClient
from ..shapes import BUILTIN
from .fidelity import background_hex, judge, metric
from .group import group_cached
from .reconstruct import candidate_png, raster_agent, vector_agent
from .route import Router, features
from .segment import Segmenter, segment_cached


@dataclass
class M1Config:
    vector_target: float = 0.75     # score the glyph agent aims for
    vector_min: float = 0.70        # admission: deterministic metric, vector
    raster_min: float = 0.15        # admission, raster: color-histogram overlap only (a generated
                                    # picture never matches pixel by pixel; the judge decides)
    judge_min: int = 4              # admission: judge rating (1-5)
    vector_turns: int = 8
    raster_turns: int = 6
    min_crop: int = 16              # px; smaller visuals are skipped
    max_visuals: int = 12           # per paper, largest first (cost cap)
    same_asset: float = 0.85        # two candidates of one concept are merged above this
    k_asset: int = 1                # papers needed to admit an asset
    k_convention: int = 2           # papers needed for styles' conventions


@dataclass
class M1Models:
    group: LLMClient | None = None      # masks -> elements
    builder: LLMClient | None = None    # writes glyphs / templates
    judge: LLMClient | None = None      # verifies (prefer another model family)
    imagegen: ImageGen | None = None


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _jsonl(path: Path):
    def write(rec):
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return write


def learn_paper(sample: Sample, models: M1Models, segmenter: Segmenter, router: Router,
                cache: ImageCache, out_root: Path, cfg: M1Config, ecfg: ExtractConfig) -> dict:
    pdir = out_root / "papers" / sample.id
    pdir.mkdir(parents=True, exist_ok=True)
    rec: dict = {"id": sample.id, "category": sample.category, "gt_image": sample.gt_image,
                 "shapes": [], "config": asdict(cfg)}
    if not sample.gt_image or not Path(sample.gt_image).exists():
        rec["status"] = "no_image"
        return _save(pdir, rec)
    img = Image.open(sample.gt_image).convert("RGB")
    masks = segment_cached(segmenter, sample.gt_image, pdir)
    rec["masks"] = len(masks)
    grp = group_cached(models.group, img, masks, sample.caption, pdir)
    if not grp.get("ok"):
        rec["status"] = "group_failed"
        rec["stop"] = grp.get("stop")
        return _save(pdir, rec)
    els = [e for e in grp["elements"] if e.get("bbox")]

    # ---- boxes: colors, style form, shapes (styles and conventions) -------------
    boxes = []
    for e in els:
        if e["type"] in ("module", "data", "op"):
            sh = e.get("shape")
            boxes.append({"type": e["type"], "role": e.get("role", "other"), "bbox": e["bbox"],
                          "shape": f"builtin:{sh}" if sh in BUILTIN else None,
                          "concept": e.get("concept", "other"), "label": e.get("label", "")})
    hosts = {e["host"] for e in els if e["type"] == "visual" and e.get("placement") == "icon"
             and e.get("host") is not None}
    # boxes that hold an icon or picture would be measured on the picture: skip their colors
    measurable = [b for b, e in zip(boxes, [e for e in els if e["type"] in ("module", "data", "op")])
                  if e["index"] not in hosts]
    pal, clusters, meas = element_palette(img, measurable, ecfg.palette_merge_de, ecfg.palette_k,
                                          ecfg.palette_seed)
    roles = assign_roles(pal, [(b["role"], c) for b, c in zip(measurable, clusters)])
    rec["palette"] = {**pal, "roles": roles, "swatches": role_swatches(measurable, meas),
                      "emphasis": roles.get("ours")}
    rec["style"] = grp.get("style", {})
    rec["elements"] = boxes
    rec["unsupported"] = grp.get("unsupported", [])

    # ---- visuals: route, reconstruct, verify --------------------------------------
    visuals = sorted((e for e in els if e["type"] == "visual"),
                     key=lambda e: (-(e["bbox"][2] * e["bbox"][3]), e["index"]))[: cfg.max_visuals]
    adir = pdir / "assets"
    adir.mkdir(exist_ok=True)
    rec["visuals"] = []
    for e in visuals:
        rec["visuals"].append(_visual(e, img, models, router, cache, adir, cfg))
    rec["status"] = "ok"
    return _save(pdir, rec)


def _visual(e: dict, img: Image.Image, models: M1Models, router: Router, cache: ImageCache,
            adir: Path, cfg: M1Config) -> dict:
    path = adir / f"el{e['index']:03d}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    x, y, w, h = e["bbox"]
    out = {"index": e["index"], "bbox": e["bbox"], "concept": e.get("concept", "other"),
           "label": e.get("label", ""), "placement": e.get("placement", "figure"),
           "description": e.get("description", ""), "attempts": [], "accepted": None}
    if w < cfg.min_crop or h < cfg.min_crop:
        out["skipped"] = "too_small"
        return out
    pad = max(4, int(0.06 * max(w, h)))      # keep some background around the element
    crop = img.crop((max(0, int(x) - pad), max(0, int(y) - pad),
                     min(img.width, int(x + w) + pad), min(img.height, int(y + h) + pad)))
    crop_png = _png(crop)
    f = features(crop)
    dec = router.decide(f, e.get("rendering", ""))
    out.update({"features": f, "route": dec})
    order = {"vector": ["vector"], "raster": ["raster"],
             "vector_then_raster": ["vector", "raster"]}[dec["route"]]
    info = {k: out[k] for k in ("concept", "label", "placement", "description")}
    log = _jsonl(adir / f"el{e['index']:03d}_log.jsonl")
    for mode in order:
        if models.builder is None:
            out["attempts"].append({"mode": mode, "ok": False, "stop": "no_builder"})
            continue
        if mode == "vector":
            res = vector_agent(models.builder, crop, info, cfg.vector_target, cfg.vector_turns, log)
        else:
            res = raster_agent(models.builder, models.imagegen, cache, crop, info, cfg.raster_turns, log)
        att = {"mode": mode, "ok": False, "stop": res.get("stop"), "turns": res.get("turns"),
               "usage": res.get("usage")}
        cand = res.get("candidate")
        if cand:
            png = candidate_png(cand, mode, cache, _size(crop), background_hex(crop))
            m = metric(crop_png, png) if png else {"score": 0.0}
            j = judge(models.judge, crop_png, png, out["description"]) if (png and models.judge) \
                else {"score": 0, "reason": "no judge"}
            passed = (m["score"] >= cfg.vector_min) if mode == "vector" else \
                (m.get("color", 0.0) >= cfg.raster_min)
            att.update({"candidate": cand, "metric": m, "judge": j,
                        "ok": passed and j["score"] >= cfg.judge_min})
        out["attempts"].append(att)
        if att["ok"]:
            out["accepted"] = mode
            break
    tried = [a["mode"] for a in out["attempts"]]
    out["router_label"] = (0 if out["accepted"] == "vector" else
                           1 if (out["accepted"] == "raster" and "vector" in tried) else None)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def _size(crop: Image.Image, side: int = 200) -> tuple[int, int]:
    r = side / max(crop.size)
    return max(8, int(crop.width * r)), max(8, int(crop.height * r))


def _save(pdir: Path, rec: dict) -> dict:
    (pdir / "record.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    return rec


# ---------------------------------------------------------------------------
def _render(c: dict, cache: ImageCache | None, size=(96, 96)) -> bytes | None:
    return candidate_png(c["candidate"], c["mode"], cache, size)


def build_library(records: list[dict], texts: dict[str, str], cfg: M1Config, ecfg: ExtractConfig,
                  cache: ImageCache | None = None, with_styles: bool = True) -> tuple[ExperienceLibrary, dict]:
    ok = [r for r in records if r.get("status") == "ok"]
    if with_styles:
        lib, report = build_styles(ok, texts, cfg.k_convention, ecfg)
    else:
        lib, report = ExperienceLibrary(), {"papers": [r["id"] for r in ok]}
    cands = []
    for r in ok:
        for v in r.get("visuals", []):
            if not v.get("accepted"):
                continue
            att = next(a for a in v["attempts"] if a.get("ok"))
            cands.append({"paper": r["id"], "category": r.get("category", ""), "mode": att["mode"],
                          "candidate": att["candidate"], "metric": att["metric"], "judge": att["judge"],
                          "concept": v["concept"], "placement": v["placement"], "bbox": v["bbox"],
                          "label": v["label"], "description": v["description"]})
    cands.sort(key=lambda c: (c["concept"], c["paper"], c["bbox"][1], c["bbox"][0]))
    clusters: list[dict] = []
    for c in cands:
        png = _render(c, cache)
        hit = None
        for cl in clusters:
            if cl["concept"] != c["concept"] or cl["mode"] != c["mode"] or png is None or cl["png"] is None:
                continue
            if metric(cl["png"], png)["score"] >= cfg.same_asset:
                hit = cl
                break
        if hit:
            if c["paper"] not in hit["sources"]:
                hit["sources"].append(c["paper"])
            hit["examples"].append({"paper": c["paper"], "bbox": c["bbox"]})
            if c["metric"]["score"] > hit["rep"]["metric"]["score"]:
                hit["rep"], hit["png"] = c, png
        else:
            clusters.append({"concept": c["concept"], "mode": c["mode"], "rep": c, "png": png,
                             "sources": [c["paper"]], "examples": [{"paper": c["paper"], "bbox": c["bbox"]}]})
    clusters.sort(key=lambda cl: (cl["concept"], -len(cl["sources"]), cl["sources"][0], cl["rep"]["bbox"][1]))
    n = 0
    admitted = []
    for cl in clusters:
        if len(cl["sources"]) < cfg.k_asset:
            continue
        n += 1
        rep = cl["rep"]
        cand = rep["candidate"]
        payload = {"mode": cl["mode"], "concept": cl["concept"], "placement": rep["placement"],
                   "name": cand.get("name", ""), "description": cand.get("description") or rep["description"],
                   "sources": sorted(cl["sources"]), "examples": cl["examples"],
                   "fidelity": {"score": rep["metric"]["score"], "judge": rep["judge"]["score"]},
                   "categories": sorted({c["category"] for c in cands if c["paper"] in cl["sources"]})}
        if cl["mode"] == "vector":
            payload["glyph"] = cand["glyph"]
        else:
            payload.update({k: cand[k] for k in ("template", "slots", "slot_roles", "gen_model", "gen_size")})
        e = Entry(id=f"ast_{n:03d}", kind="asset", payload=payload)
        lib.entries[e.id] = e
        admitted.append(e.id)
    report["assets"] = {"candidates": len(cands), "clusters": len(clusters), "admitted": admitted,
                        "by_concept": _count([lib.entries[a].payload["concept"] for a in admitted])}
    report["routes"] = _count([v.get("route", {}).get("route", "skipped") for r in ok for v in r.get("visuals", [])])
    report["outcomes"] = _count([str(v.get("accepted")) for r in ok for v in r.get("visuals", [])])
    lib.meta["asset_k"] = cfg.k_asset
    return lib, report


def _count(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))


def router_rows(records: list[dict]) -> list[dict]:
    return [{"features": v["features"], "label": v["router_label"]}
            for r in records for v in r.get("visuals", [])
            if v.get("router_label") is not None and v.get("features")]
