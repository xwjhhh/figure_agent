"""Offline self-test of B2 (gate) and B3 (cross-sample learning) with oracle models.

The oracle critic has a fixed taste (it reads the scene JSON in the prompt):
  * a data element showing images ("slides", "scans", "frames", "photos") must be drawn
  * the bad icon asset "ast_bad" is wrong wherever it appears
  * the paper's own module (role ours) must be emphasized
  * a fill of #00FF00 is unacceptable
  * an edge about sampling must be dashed (minor)
The oracle editor fixes each with the matching op (browsing assets with list_assets).

Planted in the starting library: a good image asset, a bad icon asset (concept "text"),
a style, and a bad rule "role loss -> fill #00FF00".
Expected after 6 training papers:
  * B2: gate passes on a paper, every accepted edit confirmed by recheck
  * the bad rule is blamed by counterfactual replay (the style shares the attribute)
    and retired; the bad asset is blamed directly and retired
  * rules induced: role ours -> emphasize; sampling edges -> dashed;
    data/input -> image asset; loss -> corrected color
  * held-out papers: first-shot problems drop to zero with the learned library
  * the learned library is identical across runs

  python scripts/selftest_b23.py --out runs/selftest_b23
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
from figevo.evolve.learner import LearnConfig  # noqa: E402
from figevo.evolve.train import TrainSetup, make_validator, train_stream  # noqa: E402
from figevo.gate.critic import Critic  # noqa: E402
from figevo.gate.refine import GateConfig, refine  # noqa: E402
from figevo.library import Entry, ExperienceLibrary  # noqa: E402
from figevo.llm import FunctionClient, prompt_text  # noqa: E402
from figevo.ops import describe  # noqa: E402
from figevo.pipeline import first_shot, plan_key  # noqa: E402
from figevo.scene import Scene  # noqa: E402
from figevo.textfit import FontBook  # noqa: E402
from scripts.selftest_b1 import TILES  # noqa: E402

IMAGE_WORDS = ("slides", "scans", "frames", "photos")
BAD_GLYPH = {"viewbox": [40, 40], "items": [{"prim": "ellipse", "cx": 20, "cy": 20, "rx": 18, "ry": 18,
                                             "fill": "#FF00FF"}]}
GOOD_FILL = {"fill": "#F4CCCC", "stroke": "#C0392B"}


# ---- oracle taste ---------------------------------------------------------------
def problems(scene: dict) -> list[dict]:
    out = []
    for e in scene["elements"]:
        if e["type"] in ("panel", "group", "text"):
            continue
        lab = e["label"].lower()
        if any(w in lab for w in IMAGE_WORDS) and not e.get("asset"):
            out.append({"category": "depiction", "severity": "major", "elements": [e["id"]], "edges": [],
                        "problem": "shows images but is a text box", "kind": "needs_picture"})
        if e.get("asset") == "ast_bad":
            out.append({"category": "depiction", "severity": "major", "elements": [e["id"]], "edges": [],
                        "problem": "icon does not fit", "kind": "bad_icon"})
        if e["role"] == "ours" and not e.get("emphasis"):
            out.append({"category": "emphasis", "severity": "major", "elements": [e["id"]], "edges": [],
                        "problem": "own contribution not highlighted", "kind": "emphasis"})
        if str(e.get("fill", "")).upper() == "#00FF00":
            out.append({"category": "color", "severity": "major", "elements": [e["id"]], "edges": [],
                        "problem": "garish fill", "kind": "garish"})
    for x in scene["edges"]:
        if "sampl" in x["label"].lower() and not x["dash"]:
            out.append({"category": "encoding", "severity": "minor", "elements": [], "edges": [x["id"]],
                        "problem": "sampling should be dashed", "kind": "dash"})
    return out


def _json_after(txt: str, marker: str):
    return json.loads(txt.split(marker, 1)[1].split("\n", 1)[0])


def oracle_critic(system, messages, tools):
    txt = prompt_text(messages)
    scene = _json_after(txt, "SCENE_JSON: ")
    probs = problems(scene)
    if tools[0]["name"] == "submit_recheck":
        p = _json_after(txt, "PROBLEM_JSON: ")
        present = any(q["category"] == p["category"] and q["elements"] == p["elements"] and
                      q["edges"] == p["edges"] for q in probs)
        return [{"type": "tool_use", "name": "submit_recheck", "input": {"present": present}}]
    majors = sum(q["severity"] == "major" for q in probs)
    return [{"type": "tool_use", "name": "submit_review", "input": {
        "diagnoses": [{k: v for k, v in q.items() if k != "kind"} for q in probs],
        "score": max(1, 10 - 2 * majors - sum(q["severity"] == "minor" for q in probs)),
        "pass": majors == 0}}]


def oracle_editor(system, messages, tools):
    txt = prompt_text(messages)
    diags = _json_after(txt, "DIAGNOSES_JSON: ")
    catalog = None
    for m in messages[1:]:
        for b in m["content"]:
            if b.get("type") == "tool_result":
                for c in b["content"]:
                    if c.get("type") == "text" and c["text"].startswith("ASSETS_JSON: "):
                        catalog = json.loads(c["text"][len("ASSETS_JSON: "):])
    if catalog is None and any(d["problem"].startswith("shows images") for d in diags):
        return [{"type": "tool_use", "name": "list_assets", "input": {"concept": "image"}}]
    ops = []
    for d in diags:
        t = (d["elements"] or d["edges"])[0]
        if d["problem"].startswith("shows images") and catalog:
            ops.append({"op": "use_asset", "target": t, "asset": catalog[0]["asset"], "addresses": [d["id"]]})
        elif d["problem"] == "icon does not fit":
            ops.append({"op": "clear_asset", "target": t, "addresses": [d["id"]]})
        elif d["category"] == "emphasis":
            ops.append({"op": "emphasize", "target": t, "on": True, "addresses": [d["id"]]})
        elif d["category"] == "color":
            ops.append({"op": "set_color", "target": t, **GOOD_FILL, "addresses": [d["id"]]})
        elif d["category"] == "encoding":
            ops.append({"op": "set_edge_style", "target": t, "dash": True, "addresses": [d["id"]]})
    return [{"type": "tool_use", "name": "submit_ops", "input": {"ops": ops}}]


# ---- synthetic papers ---------------------------------------------------------------
WORDS = ["Microscopy slides", "CT scans", "Video frames", "Street photos", "Satellite scans",
         "Histology slides", "Camera frames", "Product photos"]
OURS = ["Our fusion block", "Our adapter", "Our router", "Our aligner", "Our mixer", "Our gate",
        "Our selector", "Our refiner"]


def plan_for(i: int) -> Scene:
    els = [
        {"id": "pn", "type": "panel", "label": "Method", "bbox": [20, 20, 980, 380]},
        {"id": "x", "type": "data", "role": "input", "label": WORDS[i], "parent": "pn", "bbox": [50, 70, 180, 130]},
        {"id": "p", "type": "module", "role": "input", "label": "Prompt text", "parent": "pn",
         "bbox": [50, 260, 180, 60]},
        {"id": "s", "type": "data", "role": "data", "label": "Noise distribution", "parent": "pn",
         "bbox": [300, 260, 180, 60]},
        {"id": "f", "type": "module", "role": "ours", "label": OURS[i], "parent": "pn", "bbox": [540, 160, 180, 64]},
        {"id": "l", "type": "module", "role": "loss", "label": "Loss", "parent": "pn", "bbox": [790, 160, 150, 64]},
    ]
    edges = [{"id": "e1", "src": "x", "dst": "f"}, {"id": "e2", "src": "p", "dst": "f"},
             {"id": "e3", "src": "s", "dst": "f", "label": "sampling"}, {"id": "e4", "src": "f", "dst": "l"}]
    return Scene.from_dict({"canvas": {"w": 1020, "h": 420}, "elements": els, "edges": edges, "meta": {}})


def start_library() -> ExperienceLibrary:
    sw = {"input": {"fill": "#E3F0FB", "stroke": "#4A90D9"}, "data": {"fill": "#E3F0FB", "stroke": "#4A90D9"},
          "ours": {"fill": "#FDE8D7", "stroke": "#E07B39"}, "loss": {"fill": "#FBE3E3", "stroke": "#D9534F"},
          "model": {"fill": "#EDE7F6", "stroke": "#7E57C2"}}
    return ExperienceLibrary([
        Entry("sty_001", "style", {"palette": {"colors": ["#4A90D9"], "shares": [1.0], "lab": [[60, 0, -40]],
                                               "roles": {k: v["stroke"] for k, v in sw.items()}, "swatches": sw},
                                   "params": {"fill_mode": "light_fill_dark_stroke", "corner": "small",
                                              "stroke": "medium", "group_frame": "dashed", "emphasis_by": "color"},
                                   "sources": ["h1"], "categories": ["Vision & Perception"]}),
        Entry("ast_img", "asset", {"mode": "vector", "concept": "image", "placement": "figure", "glyph": TILES,
                                   "sources": ["h1", "h2"], "description": "stack of images"}),
        Entry("ast_bad", "asset", {"mode": "vector", "concept": "text", "placement": "icon", "glyph": BAD_GLYPH,
                                   "sources": ["h3"], "description": "a magenta dot"}),
        Entry("rul_bad", "rule", {"when": {"target": "element", "role": "loss"},
                                  "do": ["set_color", ["fill", "#00FF00"]], "sources": ["h4"]}),
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/selftest_b23")
    out = Path(ap.parse_args().out)
    if out.exists():
        shutil.rmtree(out)
    cfg = Config()
    fonts = FontBook(cfg.font_regular, cfg.font_bold)
    planner = FunctionClient(lambda *a: [], model="mock-planner")
    plans = out / "plans"
    samples = [Sample(f"t{i}", f"method of paper t{i}", f"Overview t{i}", "Vision & Perception") for i in range(6)]
    vals = [Sample(f"v{i}", f"method of paper v{i}", f"Overview v{i}", "Vision & Perception") for i in (6, 7)]
    for k, s in enumerate(samples + vals):
        d = plans / s.id
        d.mkdir(parents=True)
        info = {**plan_key(s, cfg, planner), "stop": "finish_tool"}
        d.joinpath("plan.json").write_text(json.dumps({"scene": plan_for(k).to_dict(), "info": info}))

    critic = Critic(FunctionClient(oracle_critic, "oracle-critic"), "A", votes=1)
    editor = FunctionClient(oracle_editor, "oracle-editor")
    checks = {}

    # ---- B2 alone: gate on one held-out paper with the starting library ------------
    lib0 = start_library()
    fs = first_shot(vals[0], cfg, planner, lib0, out / "b2", plan_dir=plans)
    res = refine(vals[0], fs["scene"], lib0, [critic], editor, fonts, cfg, GateConfig(rounds=3), None,
                 out_dir=(out / "b2").resolve())
    checks["B2: gate passes after editing"] = res["passed"] and not res["first_reviews"][0]["pass"]
    checks["B2: first shot untouched by editing"] = fs["scene"].digest() == lib0.apply(fs["plan"], {
        "id": "v6", "category": "Vision & Perception", "method": vals[0].method}).digest()
    print("B2 rounds:", [(r["round"], r["pass"], r["accepted"], r["rejected"]) for r in res["rounds"]])

    # ---- B3: training stream from the starting library (this is B4: B1 lib + M2) ----
    lib = start_library()
    setup = TrainSetup(planner=planner, critics=[critic], editor=editor, gate=GateConfig(rounds=3),
                       learn=LearnConfig(k_rule=2, min_precision=0.6, retire_min_obs=3), use_reference=False)
    validate = make_validator(vals, planner, critic, cfg, out / "val", plans)
    lib, hist = train_stream(samples, lib, setup, cfg, out / "train", plans, validate, val_every=3, log=print)
    rules = {json.dumps(r.payload["when"], sort_keys=True): r.payload["do"] for r in lib.active("rule")}
    print("active rules:", json.dumps(rules, indent=1))
    methods = {}
    for h in hist:
        for k, v in h.get("attribution", {}).items():
            methods[k] = methods.get(k, 0) + v
    print("attribution methods:", methods, "| retired:", [e.id for e in lib.entries.values() if e.retired])
    atts = [a for s in samples for a in json.loads((out / "train" / "samples" / s.id / "attribution.json").read_text())]
    checks["bad rule blamed by replay (style spared)"] = any(
        a["method"] == "replay" and a["blamed"] == ["rul_bad"] for a in atts)
    checks["bad rule retired"] = lib.entries["rul_bad"].retired
    checks["bad asset blamed directly and retired"] = lib.entries["ast_bad"].retired and any(
        a["method"] == "direct" and a["blamed"] == ["ast_bad"] for a in atts)
    checks["style kept"] = not lib.entries["sty_001"].retired
    want = {
        '{"role": "ours", "target": "element"}': ["emphasize", True],
        '{"label_concept": "distribution", "target": "edge"}': ["set_edge_style", ["dash", True]],
    }
    checks["rule: role ours -> emphasize"] = rules.get(list(want)[0]) == want[list(want)[0]]
    checks["rule: sampling edges -> dashed"] = rules.get(list(want)[1]) == want[list(want)[1]]
    checks["rule: input images -> image asset"] = any(d == ["use_asset", "ast_img"] for d in rules.values())
    checks["rule: corrected loss color"] = any(d[0] == "set_color" and "#F4CCCC" in json.dumps(d)
                                               for d in rules.values())

    # ---- held-out: first-shot problems before / after ---------------------------------
    def n_problems(library):
        tot = 0
        for s in vals:
            f = first_shot(s, cfg, planner, library, out / "heldout", plan_dir=plans)
            tot += len(problems(describe(f["realized"].scene)))
        return tot
    before, after = n_problems(start_library()), n_problems(lib)
    print(f"held-out first-shot problems: start library {before}, learned library {after}")
    checks["held-out first-shot problems reduced to 0"] = before > 0 and after == 0
    checks["validation ran"] = any("val_score" in h for h in hist)
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    (out / "library_digest.txt").write_text(json.dumps(lib.snapshot(), sort_keys=True))
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
