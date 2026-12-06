"""Offline self-test of the whole B1 pipeline (no API key, no real data needed).

It synthesizes "human figures" with known palettes and shapes, answers the
inventory step with a scripted mock vision model, then runs learning, applies the
libraries to synthetic validation plans, and checks that what was planted is
recovered:

* papers p1/p2 share almost the same palette -> one style with two sources
* the trapezoid used in p1, p3, p5 (not built in) -> admitted as a learned shape
* p2's inventory claims a wrong shape for a cylinder -> mapped to builtin cylinder
* inputs drawn as cylinders in most papers -> convention data/input -> cylinder

  python scripts/b1_selftest.py --out runs/b1_selftest
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figevo.config import Config  # noqa: E402
from figevo.data import Sample  # noqa: E402
from figevo.eval.pages import write_compare, write_gallery  # noqa: E402
from figevo.extract.aggregate import build_library  # noqa: E402
from figevo.extract.run import ExtractConfig, extract_paper  # noqa: E402
from figevo.library import ExperienceLibrary  # noqa: E402
from figevo.llm import MockClient  # noqa: E402
from figevo.pipeline import plan_key, run_sample  # noqa: E402
from figevo.realize import realize  # noqa: E402
from figevo.render import tint, to_png  # noqa: E402
from figevo.scene import Scene  # noqa: E402
from figevo.textfit import FontBook  # noqa: E402

TRAP = {"parts": [{"d": "M0.18 0 L0.82 0 L1 1 L0 1 Z"}], "text_box": ["0.2", "0.1", "0.8", "0.9"]}

PAPERS = {  # id: (category, palette by role, fill mode, uses trapezoid, topic words)
    "p1": ("Vision & Perception", {"input": "#2E6DB4", "model": "#6B4FA0", "ours": "#E0702B", "loss": "#C0392B",
                                   "output": "#2E8B57"}, "light", True, "image segmentation pixels encoder masks"),
    "p2": ("Vision & Perception", {"input": "#2F6EB2", "model": "#6A50A2", "ours": "#DF7230", "loss": "#C13C2E",
                                   "output": "#2F8A58"}, "light", False, "image detection boxes backbone pixels"),
    "p3": ("Agent & Reasoning", {"input": "#1B998B", "model": "#3D405B", "ours": "#E07A5F", "loss": "#D62246",
                                 "output": "#81B29A"}, "solid", True, "agent planning tools memory reasoning"),
    "p4": ("Agent & Reasoning", {"input": "#118AB2", "model": "#073B4C", "ours": "#EF476F", "loss": "#D62828",
                                 "output": "#06D6A0"}, "solid", False, "agent search reasoning reward steps"),
    "p5": ("Generative & Learning", {"input": "#5E60CE", "model": "#7400B8", "ours": "#F77F00", "loss": "#D00000",
                                     "output": "#2A9D8F"}, "light", True, "diffusion generation noise denoiser"),
    "p6": ("Science & Applications", {"input": "#386641", "model": "#6A994E", "ours": "#BC4749", "loss": "#9D0208",
                                      "output": "#A7C957"}, "light", False, "protein molecules graph chemistry"),
}


def base_scene(trap: bool) -> Scene:
    els = [
        {"id": "panel", "type": "panel", "label": "Training", "bbox": [30, 30, 1140, 300]},
        {"id": "x", "type": "data", "role": "input", "label": "Input data", "parent": "panel",
         "bbox": [60, 130, 150, 100], "shape": "builtin:cylinder"},
        {"id": "enc", "type": "module", "role": "model", "label": "Encoder", "parent": "panel",
         "bbox": [260, 145, 150, 70], "shape": "trap" if trap else ""},
        {"id": "ours", "type": "module", "role": "ours", "label": "Our module", "parent": "panel",
         "bbox": [460, 145, 170, 70]},
        {"id": "dec", "type": "module", "role": "model", "label": "Decoder", "parent": "panel",
         "bbox": [680, 145, 150, 70], "shape": "trap" if trap else ""},
        {"id": "y", "type": "data", "role": "output", "label": "Prediction", "parent": "panel",
         "bbox": [880, 145, 150, 70], "shape": "builtin:pill"},
        {"id": "loss", "type": "module", "role": "loss", "label": "Loss", "parent": "panel",
         "bbox": [880, 250, 150, 56]},
    ]
    edges = [{"src": "x", "dst": "enc"}, {"src": "enc", "dst": "ours"}, {"src": "ours", "dst": "dec"},
             {"src": "dec", "dst": "y"}, {"src": "y", "dst": "loss"}]
    s = Scene.from_dict({"canvas": {"w": 1200, "h": 360}, "elements": els, "edges": edges, "meta": {}})
    if trap:
        s.meta["shapes"] = {"trap": TRAP}
    return s


def human_figure(pid: str, out: Path, cfg: Config, fonts: FontBook) -> tuple[Path, Scene]:
    cat, roles, mode, trap, _ = PAPERS[pid]
    s = base_scene(trap)
    for e in s.el.values():
        if e.is_container:
            continue
        c = roles[e.role]
        if mode == "solid":
            e.style.update({"fill": c, "stroke": c, "text_color": "#FFFFFF"})
        else:
            e.style.update({"fill": tint(c, 0.85), "stroke": c})
    rz = realize(s, fonts, cfg)
    path = out / "gt" / f"{pid}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(to_png(rz, fonts, cfg))
    return path, rz.scene


def mock_inventory(pid: str, scene: Scene) -> list:
    cat, roles, mode, trap, _ = PAPERS[pid]
    shapes, elements = [], []
    if trap:
        shapes.append({"name": "trap", "parts": TRAP["parts"], "text_box": TRAP["text_box"],
                       "examples": [scene.el["enc"].bbox, scene.el["dec"].bbox]})
    if pid == "p2":  # wrong vectorization of the cylinder: should not become a new shape
        shapes.append({"name": "blob", "parts": [{"d": "M0.5 0 L1 0.5 L0.5 1 L0 0.5 Z"}],
                       "examples": [scene.el["x"].bbox]})
    for e in sorted(scene.el.values(), key=lambda e: e.id):
        if e.is_container:
            continue
        ref = e.shape or "builtin:rounded"
        if pid == "p2" and e.id == "x":
            ref = "blob"
        elements.append({"bbox": e.bbox, "type": e.type, "role": e.role, "shape": ref})
    inv = {"shapes": shapes, "elements": elements,
           "style": {"fill_mode": "solid_fill_white_text" if mode == "solid" else "light_fill_dark_stroke",
                     "corner": "small", "stroke": "medium", "group_frame": "dashed", "emphasis_by": "color"},
           "unsupported": ["curved arrows"] if pid in ("p1", "p3") else []}
    return [{"type": "tool_use", "name": "submit_inventory", "input": inv}]


def val_plan(i: int) -> Scene:
    els = [
        {"id": "pn", "type": "panel", "label": "Method", "bbox": [30, 30, 1000, 260]},
        {"id": "d", "type": "data", "role": "input", "label": "Dataset", "parent": "pn", "bbox": [60, 120, 140, 70]},
        {"id": "m", "type": "module", "role": "model", "label": "Backbone", "parent": "pn", "bbox": [250, 120, 150, 70]},
        {"id": "o", "type": "module", "role": "ours", "label": "Proposed block", "parent": "pn",
         "bbox": [450, 120, 170, 70]},
        {"id": "r", "type": "data", "role": "output", "label": "Result", "parent": "pn", "bbox": [670, 120, 140, 70]},
        {"id": "l", "type": "module", "role": "loss", "label": "Objective", "parent": "pn", "bbox": [860, 120, 140, 70]},
    ]
    edges = [{"src": "d", "dst": "m"}, {"src": "m", "dst": "o"}, {"src": "o", "dst": "r"}, {"src": "r", "dst": "l"}]
    return Scene.from_dict({"canvas": {"w": 1060, "h": 320}, "elements": els, "edges": edges, "meta": {}})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/b1_selftest")
    out = Path(ap.parse_args().out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cfg = Config()
    fonts = FontBook(cfg.font_regular, cfg.font_bold)

    # 1. synthetic training papers with human figures
    order = ["p1", "p2", "p3", "p4", "p5", "p6"]
    samples, scenes = [], {}
    for pid in order:
        path, sc = human_figure(pid, out, cfg, fonts)
        scenes[pid] = sc
        cat, _, _, _, words = PAPERS[pid]
        samples.append(Sample(pid, f"We study {words}. " * 5, f"Overview ({pid})", cat, str(path)))

    # 2. extraction with a scripted vision model (one response per paper, in order)
    script = [mock_inventory(pid, scenes[pid]) for pid in order]
    client = MockClient(script)
    ecfg = ExtractConfig()
    records = [extract_paper(s, client, out / "b1", ecfg) for s in samples]
    for r in records:
        print(r["id"], r["status"], "palette", r["palette"]["colors"][:5],
              "| shapes", [(s["name"], s["decision"], s["resolved"]) for s in r["shapes"]])

    # 3. libraries for doses 1, 3, 6 with k = 2
    texts = {s.id: s.method for s in samples}
    libs = {}
    for d in (1, 3, 6):
        lib, rep = build_library(records[:d], texts, 2, ecfg)
        lib.save(out / f"b1_n{d}.json")
        libs[f"B1_n{d}"] = lib
        print(f"dose {d}: styles {rep['styles']}, shapes {rep['shapes']['admitted']}, "
              f"conventions {rep['conventions']}")
    write_gallery(libs["B1_n6"], records, rep, out / "gallery.html")

    # 4. checks on what was planted
    lib6 = libs["B1_n6"]
    styles = lib6.active("style")
    merged = [st for st in styles if set(st.payload["sources"]) == {"p1", "p2"}]
    shapes = lib6.active("shape")
    convs = {(c.payload["type"], c.payload["role"]): c.payload["shape"] for c in lib6.active("convention")}
    p2_blob = next(s for s in records[1]["shapes"] if s["name"] == "blob")
    checks = {
        "p1 and p2 merged into one style": bool(merged),
        "trapezoid admitted as a learned shape": len(shapes) == 1 and set(shapes[0].payload["sources"]) == {"p1", "p3", "p5"},
        "wrong 'blob' not accepted as new": p2_blob["decision"] != "new",
        "convention data/input -> cylinder": convs.get(("data", "input")) == "builtin:cylinder",
        "convention data/output -> pill": convs.get(("data", "output")) == "builtin:pill",
    }

    # 5. apply B0 and the libraries to validation plans (shared plan cache, no planner)
    plans = out / "plans"
    vals = []
    planner = MockClient([])
    for i, (cat, words) in enumerate([("Vision & Perception", "image pixels segmentation"),
                                      ("Agent & Reasoning", "agent tools reasoning"),
                                      ("Science & Applications", "molecules protein graph")]):
        vid = f"v{i + 1}"
        (plans / vid).mkdir(parents=True)
        sample = Sample(vid, f"We propose a method for {words}. " * 5, "Overview", cat,
                        str(out / "gt" / ["p1", "p3", "p6"][i]) + ".png")
        (plans / vid / "plan.json").write_text(json.dumps(
            {"scene": val_plan(i).to_dict(), "info": plan_key(sample, cfg, planner)}), encoding="utf-8")
        vals.append(sample)
    conds = [("B0", ExperienceLibrary())] + list(libs.items())
    applied = {}
    for name, lib in conds:
        for s in vals:
            rec = run_sample(s, cfg, planner, lib, out / "eval" / name, plan_dir=plans)
            assert rec["status"] == "ok" and rec["plan"]["from_cache"], rec
            applied[(name, s.id)] = rec.get("applied", {})
    write_compare(vals, [c for c, _ in conds], out / "eval", out / "eval")
    checks["B0 applies nothing"] = all(applied[("B0", s.id)].get("style") is None for s in vals)
    checks["B1_n6 picks a same-category style"] = all(
        s.category in lib6.entries[applied[("B1_n6", s.id)]["style"]].payload["categories"] for s in vals)
    sc = json.loads((out / "eval" / "B1_n6" / "samples" / "v1" / "first_scene.json").read_text())
    els = sc["elements"] if isinstance(sc["elements"], list) else list(sc["elements"].values())
    o = next(e for e in els if e["id"] == "o")
    st1 = applied[("B1_n6", "v1")]["style"]
    planted = PAPERS["p1"][1]["ours"] if st1 in ("sty_001",) else None
    from figevo.extract.colors import lab_of_hex
    import numpy as np
    if planted:
        d_fill = float(np.linalg.norm(lab_of_hex(o["style"]["fill"]) - lab_of_hex(tint(planted, 0.85))))
        d_line = float(np.linalg.norm(lab_of_hex(o["style"]["stroke"]) - lab_of_hex(planted)))
        checks[f"measured swatch copied (fill dE {d_fill:.1f}, line dE {d_line:.1f})"] = d_fill < 3 and d_line < 5
    checks["provenance records the style on colored elements"] = f"{st1}#palette" in o.get("prov", {}).get("color", [])
    checks["B1_n6 applies conventions"] = all(applied[("B1_n6", s.id)]["conventions"] > 0 for s in vals)
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print("styles chosen by B1_n6:", {s.id: applied[("B1_n6", s.id)]["style"] for s in vals})
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
