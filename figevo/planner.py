"""Planner: paper text + caption -> scene graph with absolute coordinates.

The model designs the figure (what to show and where). It can measure text with
the pinned fonts, then submits the scene. The output is cached and never
regenerated during replay.

The system prompt is part of the fixed harness. It contains no design advice
beyond the task and the format, so that B0 carries no experience.
"""

from __future__ import annotations

import hashlib
import json
from threading import Event

from .config import Config
from .llm import LLMClient, image_block, text_block
from .loop import Tool, ToolOutput, run_tool_loop
from .scene import ELEMENT_TYPES, ROLES, SceneError, scene_from_planner
from .shapes import BUILTIN
from .textfit import FontBook

PLANNER_TYPES = tuple(kind for kind in ELEMENT_TYPES if kind != "visual")
SHAPED_TYPES = ("module", "data", "op")

PLANNER_SYSTEM = f"""You design the method figure of a scientific paper.

You receive the paper's method section and the caption of the target figure. Decide
what the figure shows and lay it out on a canvas of the given size, then submit it
as a scene graph with the submit_scene tool.

Scene graph format
- elements: list of objects with
  id (short, unique), type, label (text shown), role, bbox [x, y, w, h] in pixels
  (origin top-left), parent (id of the enclosing panel/group, or null), order (integer
  reading order among siblings), optional style {{fill, stroke, text_color, dash, bold,
  font_size}}. On module, data and op elements, optional shape is one of {list(BUILTIN)}.
- type is one of {list(PLANNER_TYPES)}. "panel" and "group" are containers and must
  geometrically enclose their children. "op" is a small operator such as + or ×.
  "text" is a free-standing caption without a box.
- role is one of {list(ROLES)}.
- edges: list of {{id, src, dst, label?, style?}} connectors between element ids.
  Do not give coordinates for connectors; they are routed automatically.
- Text is rendered in DejaVu Sans. Use measure_text when you need to know how wide a
  label is at a given font size. Default label size is 16 px.

Requirements: the figure must be faithful to the method described in the paper and
readable when printed. Submit exactly once you are done; if validation fails, fix the
reported problems and submit again.
"""

_EL_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"}, "type": {"type": "string", "enum": list(PLANNER_TYPES)},
        "label": {"type": "string"}, "role": {"type": "string"},
        "bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
        "parent": {"type": ["string", "null"]}, "order": {"type": "integer"},
        "style": {"type": "object"}, "shape": {"type": "string", "enum": list(BUILTIN)},
    },
    "required": ["id", "type", "bbox"],
    "additionalProperties": False,
    "if": {"required": ["shape"]},
    "then": {"properties": {"type": {"enum": list(SHAPED_TYPES)}}},
}
SUBMIT_SCHEMA = {
    "type": "object",
    "properties": {
        "elements": {"type": "array", "items": _EL_SCHEMA, "minItems": 1},
        "edges": {"type": "array", "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "src": {"type": "string"},
                           "dst": {"type": "string"}, "label": {"type": "string"},
                           "style": {"type": "object"}},
            "required": ["src", "dst"]}},
    },
    "required": ["elements"],
}
MEASURE_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}, "font_size": {"type": "number", "minimum": 6, "maximum": 72},
                   "bold": {"type": "boolean"}, "max_width": {"type": "number", "minimum": 10}},
    "required": ["text", "font_size"],
}


REFERENCE_INSTRUCTIONS = (
    "These figures are from other papers. Use them only as visual references for "
    "layout, grouping, and graphical conventions. Use only the target method and "
    "caption for the scientific content; do not copy the examples' labels or claims."
)
PLANNER_PROMPT_SHA = hashlib.sha256(json.dumps(
    [PLANNER_SYSTEM, REFERENCE_INSTRUCTIONS, SUBMIT_SCHEMA, MEASURE_SCHEMA],
    sort_keys=True).encode()).hexdigest()[:16]


def plan_figure(client: LLMClient, method_text: str, caption: str, canvas: dict,
                cfg: Config, fonts: FontBook, log=None, *,
                reference_pngs: list[bytes] | None = None, cancel: Event | None = None) -> dict:
    """Returns {"scene": Scene | None, "stop", "turns", "usage", "prompt_sha"}."""

    def measure(a: dict) -> ToolOutput:
        size, bold = float(a["font_size"]), bool(a.get("bold", False))
        w = fonts.width(a["text"], size, bold)
        res = {"width": round(w, 1), "line_height": FontBook.line_height(size)}
        if "max_width" in a:
            lines = fonts.wrap(a["text"], float(a["max_width"]), size, bold)
            res.update({"lines": lines, "height": round(len(lines) * FontBook.line_height(size), 1)})
        return ToolOutput([text_block(str(res))])

    def submit(a: dict) -> ToolOutput:
        try:
            s = scene_from_planner(a, canvas)
        except SceneError as exc:
            return ToolOutput([text_block(f"Rejected: {exc}")], is_error=True)
        s.canvas = {"w": float(canvas["w"]), "h": float(canvas["h"])}
        errs = s.validate()
        if errs:
            return ToolOutput([text_block("Rejected, fix these problems:\n- " + "\n- ".join(errs[:15]))],
                              is_error=True)
        return ToolOutput([text_block("Scene accepted.")], finish=True, payload=s)

    tools = [
        Tool("measure_text", "Measure the rendered width of a label (and its wrapped lines if "
             "max_width is given) in the figure font.", MEASURE_SCHEMA, measure),
        Tool("submit_scene", "Submit the finished scene graph. Call once at the end.",
             SUBMIT_SCHEMA, submit),
    ]
    body = method_text[: cfg.method_max_chars]
    user = (f"Canvas: {int(canvas['w'])} x {int(canvas['h'])} px.\n\n"
            f"Figure caption:\n{caption}\n\nMethod section:\n{body}")
    content = [text_block(user)]
    if reference_pngs:
        content.append(text_block(REFERENCE_INSTRUCTIONS))
        content.extend(image_block(png) for png in reference_pngs)
    res = run_tool_loop(client, PLANNER_SYSTEM, [{"role": "user", "content": content}],
                        tools, cfg.planner_max_turns, cfg.loop_token_budget,
                        require_finish_tool=True, repeat_warn=cfg.repeat_warn,
                        repeat_stop=cfg.repeat_stop, log=log, cancel=cancel)
    scene = next((p["payload"] for p in res.payloads if p["tool"] == "submit_scene"), None)
    return {"scene": scene, "stop": res.stop, "turns": res.turns, "usage": res.usage,
            "prompt_sha": PLANNER_PROMPT_SHA}
