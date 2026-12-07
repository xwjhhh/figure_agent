"""Offline self-test of B1 (no API, no data): synthetic human figures + oracle stand-ins.

What is planted, and what must come out:
* image tiles drawn in p1 and p2 (same glyph)    -> one asset, support 2
* a cube stack (latent tensor) in p3             -> asset for concept "tensor"
* a document icon inside a box in p1             -> icon asset for concept "text"
* a photo-like picture in p3                     -> routed to raster, template asset
* a bar chart in p2, but the builder returns a wrong glyph -> rejected by verification
* applying the library to a new plan puts the right asset on "Input images",
  "Latent features" and "Prompt text", with provenance, and keeps the planner's shapes

  python scripts/selftest_b1.py --out runs/selftest_b1
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figevo.assets.learn import M1Config, M1Models, build_library, learn_paper  # noqa: E402
from figevo.assets.route import Router  # noqa: E402
from figevo.assets.segment import ComponentSegmenter  # noqa: E402
from figevo.config import Config  # noqa: E402
from figevo.data import Sample  # noqa: E402
from figevo.extract.run import ExtractConfig  # noqa: E402
from figevo.imagegen import ImageCache, MockImageGen, materialize  # noqa: E402
from figevo.llm import FunctionClient, prompt_text  # noqa: E402
from figevo.realize import realize  # noqa: E402
from figevo.render import build_drawlist, to_png  # noqa: E402
from figevo.scene import Scene  # noqa: E402
from figevo.textfit import FontBook  # noqa: E402

TILES = {"viewbox": [100, 80], "params": {"c1": {"type": "color", "default": "#4A90D9"},
                                          "n": {"type": "int", "default": 3, "min": 1, "max": 5}},
         "items": [{"prim": "repeat", "n": "n", "dx": 10, "dy": -8, "items": [
             {"prim": "rect", "x": 8, "y": 30, "w": 56, "h": 44, "fill": "#FFFFFF", "stroke": "#555555", "sw": 1.5},
             {"prim": "rect", "x": 12, "y": 34, "w": 48, "h": 36, "fill": "tint(c1, 0.5)"},
             {"prim": "path", "d": "M 12 70 L 28 50 L 40 62 L 50 54 L 60 70 Z", "fill": "c1"},
             {"prim": "ellipse", "cx": 50, "cy": 42, "rx": 4, "ry": 4, "fill": "#F5C542"}]}]}
CUBES = {"viewbox": [100, 80], "params": {"c1": {"type": "color", "default": "#8E44AD"},
                                          "n": {"type": "int", "default": 3, "min": 1, "max": 6}},
         "items": [{"prim": "repeat", "n": "n", "dx": 22, "dy": 0, "items": [
             {"prim": "path", "d": "M 10 30 L 24 21 L 38 30 L 24 39 Z", "fill": "tint(c1, 0.5)",
              "stroke": "shade(c1, 0.3)", "sw": 1},
             {"prim": "path", "d": "M 10 30 L 24 39 L 24 66 L 10 57 Z", "fill": "c1",
              "stroke": "shade(c1, 0.3)", "sw": 1},
             {"prim": "path", "d": "M 24 39 L 38 30 L 38 57 L 24 66 Z", "fill": "shade(c1, 0.25)",
              "stroke": "shade(c1, 0.3)", "sw": 1}]}]}
DOC = {"viewbox": [40, 50], "params": {"c1": {"type": "color", "default": "#455A64", "bind": "main"}},
       "items": [{"prim": "path", "d": "M 4 2 L 26 2 L 36 12 L 36 48 L 4 48 Z", "fill": "#FFFFFF",
                  "stroke": "c1", "sw": 2.5},
                 {"prim": "path", "d": "M 26 2 L 26 12 L 36 12", "stroke": "c1", "sw": 2},
                 {"prim": "repeat", "n": 4, "dx": 0, "dy": 7, "items": [
                     {"prim": "line", "pts": [[9, 20], [31, 20]], "stroke": "c1", "sw": 2.5}]}]}
BARS = {"viewbox": [80, 60], "params": {},
        "items": [{"prim": "line", "pts": [[6, 4], [6, 56], [76, 56]], "stroke": "#333333", "sw": 1.5}] +
                 [{"prim": "rect", "x": 14 + 16 * k, "y": y, "w": 10, "h": 56 - y, "fill": "#E07B39"}
                  for k, y in enumerate((30, 18, 36, 10))]}
WRONG = {"viewbox": [80, 60], "items": [{"prim": "ellipse", "cx": 40, "cy": 30, "rx": 30, "ry": 20,
                                         "fill": "#4A90D9"}]}


def photo(path: Path, w=220, h=160) -> None:
    yy, xx = np.mgrid[0:h, 0:w] / 18.0
    f = np.sin(xx) * np.cos(yy * 1.3) + 0.6 * np.sin(xx * 0.7 + yy * 1.9) + 0.3 * np.cos(xx * 2.3 - yy)
    rng = np.random.RandomState(0)
    f = f + 0.6 * rng.randn(h, w)
    t = (f - f.min()) / (f.max() - f.min())
    rgb = np.stack([40 + 180 * t, 70 + 120 * (1 - t) ** 2, 90 + 140 * t ** 0.5], -1)
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(path)


# id, type, role, label, bbox, visual (glyph key | raster | None), placement, concept, description
PAPERS = {
    "p1": ("Vision & Perception", [
        ("x", "data", "input", "Input images", [40, 60, 200, 170], "tiles", "figure", "image", "stack of example images"),
        ("enc", "module", "model", "Encoder", [300, 110, 150, 70], None, None, "network", ""),
        ("q", "module", "input", "Prompt", [300, 230, 170, 64], "doc", "icon", "text", "document icon"),
        ("out", "data", "output", "Masks", [530, 110, 150, 70], None, None, "image", ""),
    ]),
    "p2": ("Vision & Perception", [
        ("x", "data", "input", "Camera frames", [40, 60, 200, 170], "tiles", "figure", "image", "stack of camera frames"),
        ("m", "module", "model", "Detector", [300, 110, 150, 70], None, None, "network", ""),
        ("c", "data", "output", "Scores", [520, 60, 180, 150], "bars", "figure", "chart", "bar chart of scores"),
    ]),
    "p3": ("Generative & Learning", [
        ("z", "data", "data", "Latent z", [40, 60, 220, 150], "cubes", "figure", "tensor", "row of latent cubes"),
        ("d", "module", "model", "Decoder", [320, 110, 150, 70], None, None, "network", ""),
        ("o", "data", "output", "Samples", [530, 50, 220, 170], "photo", "figure", "image", "generated photo sample"),
    ]),
}
GLYPHS = {"tiles": TILES, "cubes": CUBES, "doc": DOC, "bars": BARS}


def make_figure(pid: str, out: Path, cfg: Config, fonts: FontBook) -> tuple[Path, list]:
    cat, els = PAPERS[pid]
    scene_els, truth = [], []
    for i, (eid, t, role, label, bb, vis, place, concept, desc) in enumerate(els):
        d = {"id": eid, "type": t, "role": role, "label": label, "bbox": bb}
        if vis:
            if vis == "photo":
                ph = out / "gt" / f"{pid}_photo.png"
                photo(ph)
                d["visual"] = {"mode": "raster", "asset": "photo", "placement": place, "asset_path": str(ph)}
            else:
                d["visual"] = {"mode": "vector", "asset": vis, "placement": place}
        scene_els.append(d)
        truth.append((eid, t, role, label, bb, vis, place, concept, desc))
    edges = [{"src": els[k][0], "dst": els[k + 1][0]} for k in range(len(els) - 1)]
    s = Scene.from_dict({"canvas": {"w": 800, "h": 320}, "elements": scene_els, "edges": edges,
                         "meta": {"glyphs": GLYPHS}})
    rz = realize(s, fonts, cfg)
    p = out / "gt" / f"{pid}.png"
    p.write_bytes(to_png(rz, fonts, cfg))
    return p, truth


def visual_box(cfg: Config, bb, place):
    """Where the renderer put a visual (same rule as realize.asset_layout)."""
    x, y, w, h = bb
    if place == "figure":
        cap = 20 + 2 * cfg.text_vpad
        return [x + 6, y + 6, w - 12, h - 12 - cap]
    side = max(8.0, min(h - 12, 0.42 * w))
    return [x + 6, y + (h - side) / 2, side, side]


def oracle_group(truths: dict, cfg: Config):
    def fn(system, messages, tools):
        txt = prompt_text(messages)
        cap = re.search(r"Overview \((p\d)\)", txt).group(1)
        masks = json.loads(txt.split("MASKS_JSON: ", 1)[1])
        out, index = [], {}
        for eid, t, role, label, bb, vis, place, concept, desc in truths[cap]:
            box = {"type": t, "role": role, "label": label, "concept": concept,
                   "shape": "rounded"}
            inside = [m["id"] for m in masks if _center_in(m["bbox"], bb, 3)]
            if vis and place == "figure":
                gb = visual_box(cfg, bb, place)
                vm = [m["id"] for m in masks if _center_in(m["bbox"], gb, 3)]
                out.append({"type": "visual", "masks": vm, "concept": concept, "label": label,
                            "role": role, "placement": "figure",
                            "rendering": "photo" if vis == "photo" else "flat", "description": desc})
                continue
            index[eid] = len(out)
            out.append({**box, "masks": [i for i in inside][:1] or [], "bbox": [v for v in bb]} if not inside
                       else {**box, "masks": inside})
            if vis and place == "icon":
                gb = visual_box(cfg, bb, place)
                vm = [m["id"] for m in masks if _center_in(m["bbox"], gb, 2)]
                out.append({"type": "visual", "masks": vm, "bbox": gb, "concept": concept, "label": "",
                            "role": role, "placement": "icon", "host": index[eid],
                            "rendering": "flat", "description": desc})
        for o in out:
            if not o.get("masks"):
                o.pop("masks", None)
                o["masks"] = []
        return [{"type": "tool_use", "name": "submit_elements",
                 "input": {"elements": out, "style": {"fill_mode": "light_fill_dark_stroke",
                                                      "corner": "small", "stroke": "medium",
                                                      "group_frame": "dashed", "emphasis_by": "color"},
                           "unsupported": []}}]
    return fn


def _center_in(mb, bb, pad):
    cx, cy = mb[0] + mb[2] / 2, mb[1] + mb[3] / 2
    return bb[0] - pad <= cx <= bb[0] + bb[2] + pad and bb[1] - pad <= cy <= bb[1] + bb[3] + pad


def oracle_builder(system, messages, tools):
    txt = prompt_text(messages)
    info = json.loads(txt.split("Element: ", 1)[1].split("\nOriginal crop:")[0])
    desc = info["description"]
    names = [t["name"] for t in tools]
    if "submit_template" in names:
        return [{"type": "tool_use", "name": "submit_template", "input": {
            "template": "{subject}, scientific photograph, palette #28465A #8264BD #DC46E6 #5589A0, "
                        "close-up, white background, no text",
            "slots": {"subject": "generated sample"}, "slot_roles": {"subject": "content"},
            "name": "photo sample"}}]
    glyph = {"stack of example images": TILES, "stack of camera frames": TILES, "row of latent cubes": CUBES,
             "document icon": DOC, "bar chart of scores": WRONG}.get(desc, WRONG)
    return [{"type": "tool_use", "name": "submit_glyph", "input": {"glyph": glyph, "name": desc}}]


def oracle_judge(system, messages, tools):
    return [{"type": "tool_use", "name": "submit_judgement", "input": {"score": 5, "reason": "oracle"}}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/selftest_b1")
    out = Path(ap.parse_args().out)
    if out.exists():
        shutil.rmtree(out)
    (out / "gt").mkdir(parents=True)
    cfg = Config()
    fonts = FontBook(cfg.font_regular, cfg.font_bold)
    truths, samples = {}, []
    for pid, (cat, _) in PAPERS.items():
        path, truth = make_figure(pid, out, cfg, fonts)
        truths[pid] = truth
        samples.append(Sample(pid, f"method text of {pid}", f"Overview ({pid})", cat, str(path)))

    cache = ImageCache(out / "image_cache")
    models = M1Models(group=FunctionClient(oracle_group(truths, cfg)), builder=FunctionClient(oracle_builder),
                      judge=FunctionClient(oracle_judge), imagegen=MockImageGen())
    m1 = M1Config(k_convention=2)
    recs = [learn_paper(s, models, ComponentSegmenter(), Router(), cache, out / "b1", m1, ExtractConfig())
            for s in samples]
    for r in recs:
        print(r["id"], r["status"], "masks", r.get("masks"),
              [(v["concept"], v.get("route", {}).get("route"), v["accepted"],
                [round(a.get("metric", {}).get("score", 0), 2) for a in v["attempts"]]) for v in r.get("visuals", [])])
    lib, rep = build_library(recs, {s.id: s.method for s in samples}, m1, ExtractConfig(), cache)
    lib.save(out / "b1_library.json")
    print("assets:", rep["assets"], "routes:", rep["routes"], "outcomes:", rep["outcomes"])

    assets = {e.payload["concept"]: e for e in lib.active("asset")}
    p2_chart = next(v for v in recs[1]["visuals"] if v["concept"] == "chart")
    p3_photo = next(v for v in recs[2]["visuals"] if v["concept"] == "image")
    checks = {
        "image tiles from p1 and p2 merged (support 2)":
            "image" in assets and any(set(a.payload["sources"]) == {"p1", "p2"}
                                      for a in lib.active("asset") if a.payload["mode"] == "vector"),
        "cube stack admitted for concept tensor": "tensor" in assets,
        "document icon admitted with icon placement": "text" in assets and assets["text"].payload["placement"] == "icon",
        "photo routed to raster and admitted as template":
            p3_photo["route"]["route"] == "raster" and p3_photo["accepted"] == "raster",
        "wrong chart glyph rejected by verification": p2_chart["accepted"] is None,
    }

    # apply to a new plan
    plan = Scene.from_dict({"canvas": {"w": 900, "h": 300}, "elements": [
        {"id": "a", "type": "data", "role": "input", "label": "Input images", "bbox": [30, 40, 200, 180]},
        {"id": "b", "type": "data", "role": "data", "label": "Latent features", "bbox": [280, 40, 200, 180],
         "shape": "builtin:cylinder"},
        {"id": "c", "type": "module", "role": "input", "label": "Prompt text", "bbox": [530, 80, 180, 64]},
        {"id": "d", "type": "module", "role": "model", "label": "Fusion", "bbox": [740, 80, 130, 64]}],
        "edges": [{"src": "a", "dst": "d"}], "meta": {}})
    s = lib.apply(plan, {"id": "v1", "category": "Vision & Perception", "method": "images"})
    materialize(s, None, cache)
    rz = realize(s, fonts, cfg)
    (out / "applied.png").write_bytes(to_png(rz, fonts, cfg))
    items = build_drawlist(rz, fonts, cfg)
    glyph_items = [it for it in items if "-g" in it["id"]]
    checks["assets applied with provenance"] = all(s.el[i].prov.get("visual") for i in ("a", "b", "c")) \
        and not s.el["d"].prov.get("visual")
    checks["glyphs drawn in the figure"] = len(glyph_items) > 10
    checks["planner's explicit shape kept"] = s.el["b"].shape == "builtin:cylinder"
    lib2 = build_library(recs, {s.id: s.method for s in samples}, m1, ExtractConfig(), cache)[0]
    checks["library build is deterministic"] = json.dumps(lib.snapshot(), sort_keys=True) == \
        json.dumps(lib2.snapshot(), sort_keys=True)
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print("applied figure:", out / "applied.png")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
