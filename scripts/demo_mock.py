"""Offline end-to-end test with a scripted mock model (no API key needed).

Checks that: planning, experience application, realization, rendering, the edit
loop and logging all run; and that a replay from the cached plan reproduces the
first-shot figure byte for byte.

  python scripts/demo_mock.py --out runs/mock_demo
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from figevo.config import Config  # noqa: E402
from figevo.data import load_samples  # noqa: E402
from figevo.library import ExperienceLibrary, StaticLearner  # noqa: E402
from figevo.llm import MockClient  # noqa: E402
from figevo.pipeline import run_sample  # noqa: E402


def planner_script() -> list:
    scene = json.loads((ROOT / "examples" / "scene_example.json").read_text(encoding="utf-8"))
    return [
        [{"type": "text", "text": "Checking the router label width."},
         {"type": "tool_use", "name": "measure_text",
          "input": {"text": "Sparse router with confidence-calibrated top-k gating",
                    "font_size": 16, "max_width": 120}}],
        [{"type": "tool_use", "name": "submit_scene",
          "input": {"elements": scene["elements"], "edges": scene["edges"]}}],
    ]


def editor_script() -> list:
    return [
        [{"type": "text", "text": "Main problems: the contribution does not stand out, the three "
                                  "expert boxes waste space, and top-k selection is invisible."},
         {"type": "tool_use", "name": "apply_edits", "input": {"edits": [
             {"op": "emphasize", "category": "emphasis", "reason": "the router is the contribution",
              "args": {"id": "router"}},
             {"op": "collapse", "category": "content", "reason": "three identical experts say less than 'N experts'",
              "args": {"ids": ["b1", "b2", "b3"], "label": "Expert"}},
             {"op": "relabel", "category": "content", "reason": "shorter label reads better",
              "args": {"id": "router", "label": "Calibrated sparse router (top-k)"}},
             {"op": "add", "category": "content", "reason": "top-k selection is a key step at inference",
              "args": {"parent": "p_inf", "after": "router2", "type": "op", "label": "top-k", "w": 64, "h": 64}},
         ]}}],
        [{"type": "tool_use", "name": "apply_edits", "input": {"edits": [
            {"op": "remove", "category": "content", "reason": "the note repeats the caption",
             "args": {"id": "note"}},
            {"op": "merge", "category": "content", "reason": "invalid on purpose: ids from different parents",
             "args": {"ids": ["enc", "out"], "label": "x"}},
        ]}}],
        [{"type": "tool_use", "name": "finish",
          "input": {"verdict": "submittable", "summary": "Contribution emphasized, experts collapsed."}}],
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "mock_demo"))
    out = Path(ap.parse_args().out)
    if out.exists():
        shutil.rmtree(out)
    cfg = Config()
    sample = load_samples(ROOT / "examples" / "sample.jsonl")[0]
    lib = ExperienceLibrary()

    rec1 = run_sample(sample, cfg, MockClient(planner_script()), MockClient(editor_script()),
                      lib, out, learner=StaticLearner())
    print(json.dumps({k: rec1[k] for k in ("status", "first", "edit", "final")}, indent=1)[:3000])

    # replay: cached plan + same (empty) library => identical first-shot figure, no planner call
    planner2 = MockClient([])
    (out / "replay").mkdir(parents=True, exist_ok=True)
    shutil.copytree(out / "samples", out / "replay" / "samples", dirs_exist_ok=True)
    cfg2 = Config()
    cfg2.run_editor = False
    rec2 = run_sample(sample, cfg2, planner2, None, lib, out / "replay")
    same = rec1["first"]["svg_sha"] == rec2["first"]["svg_sha"] and \
        rec1["first"]["png_sha"] == rec2["first"]["png_sha"]
    print(f"\nreplay from cached plan: planner calls={planner2.calls}, "
          f"first-shot identical={same}")
    if not same or planner2.calls:
        sys.exit(1)


if __name__ == "__main__":
    main()
