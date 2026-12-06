"""Offline end-to-end test with a scripted mock model (no API key needed).

Checks first-shot generation, cache replay and invalidation, and visual references.

  python scripts/demo_mock.py --out runs/mock_demo
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from figevo.config import Config  # noqa: E402
from figevo.data import load_reference_pngs, load_samples  # noqa: E402
from figevo.library import ExperienceLibrary  # noqa: E402
from figevo.llm import MockClient  # noqa: E402
from figevo.pipeline import run_sample, summarize_planner_colors  # noqa: E402
from figevo.planner import SUBMIT_SCHEMA  # noqa: E402
from figevo.shapes import BUILTIN  # noqa: E402


def planner_script() -> list:
    scene = json.loads((ROOT / "examples" / "scene_example.json").read_text(encoding="utf-8"))
    scene["elements"][1]["style"] = {"fill": "#abcdef"}
    return [
        [{"type": "text", "text": "Checking the router label width."},
         {"type": "tool_use", "name": "measure_text",
          "input": {"text": "Sparse router with confidence-calibrated top-k gating",
                    "font_size": 16, "max_width": 120}}],
        [{"type": "tool_use", "name": "submit_scene",
          "input": {"elements": scene["elements"], "edges": scene["edges"]}}],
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

    first = run_sample(sample, cfg, MockClient(planner_script()), lib, out)
    assert first["status"] == "ok" and not {"edit", "final"} & first.keys(), first
    assert summarize_planner_colors([first]) == {"explicit": 1, "total": 14, "fraction": 1 / 14}
    assert "[person asking" not in (out / "samples" / sample.id / "first.svg").read_text(encoding="utf-8")

    replay_client = MockClient(planner_script())
    replay = run_sample(sample, cfg, replay_client, lib, out)
    assert replay["plan"]["from_cache"] and replay_client.calls == 0
    assert first["first"] == replay["first"]

    model_change = run_sample(sample, cfg, MockClient(planner_script(), model="mock-v2"), lib, out)
    assert model_change["status"] == "ok" and model_change["plan"]["cache_mismatch"] == ["model"]

    with patch("figevo.pipeline.PLANNER_PROMPT_SHA", "changed-prompt"):
        prompt_change = run_sample(sample, cfg, MockClient(planner_script(), model="mock-v2"), lib, out)
    assert prompt_change["status"] == "ok" and prompt_change["plan"]["cache_mismatch"] == ["prompt_sha"]

    reference = out / "samples" / sample.id / "first.png"
    refs = load_reference_pngs([str(reference)], [])

    def with_refs(messages: list) -> list:
        assert sum(block["type"] == "image" for block in messages[0]["content"]) == 1
        return planner_script()[-1]

    with patch("figevo.pipeline.PLANNER_PROMPT_SHA", "changed-prompt"):
        ref_change = run_sample(sample, cfg, MockClient([with_refs], model="mock-v2"), lib, out,
                                planner_reference_pngs=refs)
    assert ref_change["status"] == "ok" and ref_change["plan"]["cache_mismatch"] == ["reference_hashes"]
    sample.gt_image = str(reference)
    try:
        load_reference_pngs([str(reference)], [sample])
    except ValueError:
        pass
    else:
        raise AssertionError("target author figure was accepted as a reference")

    validator = Draft202012Validator(SUBMIT_SCHEMA)
    element = {"id": "item", "type": "data", "bbox": [0, 0, 20, 20]}
    assert len(BUILTIN) == 10
    for shape in BUILTIN:
        assert validator.is_valid({"elements": [{**element, "shape": shape}]})
    for invalid in ({"type": "visual"}, {"visual": {"mode": "raster"}}, {"shape": "custom"}):
        assert not validator.is_valid({"elements": [{**element, **invalid}]})
    print("First shot, color stats, cache replay/invalidation, references, and planner schema: OK")


if __name__ == "__main__":
    main()
