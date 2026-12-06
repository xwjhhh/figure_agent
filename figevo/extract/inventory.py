"""Vision-model inventory of a human-drawn figure.

The model *writes* data (shapes in the shape language, element boxes with type and
role, a style form with fixed options, and structures the harness cannot express).
It never executes anything: every shape it writes is parsed by the fixed
interpreter and checked against the pixels in ``verify.py``.
"""

from __future__ import annotations

import io
import json

from PIL import Image

from ..llm import LLMClient, image_block, text_block
from ..loop import Tool, ToolOutput, run_tool_loop
from ..scene import ELEMENT_TYPES, ROLES
from ..shapes import BUILTIN, ShapeDef, ShapeError

STYLE_FORM = {
    "fill_mode": ["light_fill_dark_stroke", "solid_fill_white_text", "outline_only"],
    "corner": ["sharp", "small", "large", "pill"],
    "stroke": ["thin", "medium", "thick"],
    "group_frame": ["dashed", "solid", "background_band", "none"],
    "emphasis_by": ["color", "bold", "thick_border", "size"],
}
LEAF_TYPES = [t for t in ELEMENT_TYPES if t not in ("panel", "group", "text")]
MAX_SIDE = 1568

SYSTEM = f"""You analyse a method figure drawn by the authors of a scientific paper and
record how it is drawn, so that its visual vocabulary and style can be reused. Report
everything through the submit_inventory tool. Coordinates are pixels of the image you
are shown, origin top-left, boxes as [x, y, w, h].

1. shapes: every distinct box shape used for elements (not icons or illustrations),
   unless it is one of the built-in shapes, which you reference by name instead:
   {", ".join("builtin:" + n for n in BUILTIN)}.
   Describe each new shape in a unit box with a path using absolute commands
   M L H V C Q Z. Coordinates: a plain number is a fraction of the width (x) or height
   (y); suffix h = fraction of the box height, w = fraction of the width, p = pixels;
   terms can be combined, e.g. 1-0.5h. Example (pill):
   M0.5h 0 L1-0.5h 0 C1-0.224h 0 1 0.224 1 0.5 C1 0.776 1-0.224h 1 1-0.5h 1
   L0.5h 1 C0.224h 1 0 0.776 0 0.5 C0 0.224 0.224h 0 0.5h 0 Z
   A shape may have several parts; a part with "fill": "none" is drawn as a line only.
   Give 1-4 example boxes where the shape occurs in the figure (tight around the shape).
2. elements: the boxed elements of the figure (not connectors, not free text), each with
   its tight box, type ({", ".join(LEAF_TYPES)}), semantic role ({", ".join(ROLES)}) and
   the shape it uses (a name from your shapes list or a builtin: name).
3. style: one option per field: {json.dumps(STYLE_FORM)}.
4. unsupported: short phrases for structures a simple box-and-arrow program cannot
   express, e.g. "overlapping dashed groups", "two connectors merging into one",
   "curved arrows", "color intensity encodes a value".
Do not copy icons or illustrations as shapes; mention them under unsupported only if
they carry structure. Be precise with boxes; they are checked against the pixels.
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "shapes": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "parts": {"type": "array", "minItems": 1, "items": {
                    "type": "object",
                    "properties": {"d": {"type": "string"},
                                   "fill": {"type": "string"}, "stroke": {"type": "string"}},
                    "required": ["d"]}},
                "text_box": {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 4},
                "examples": {"type": "array", "minItems": 1, "maxItems": 4,
                             "items": {"type": "array", "items": {"type": "number"},
                                       "minItems": 4, "maxItems": 4}},
            },
            "required": ["name", "parts", "examples"]}},
        "elements": {"type": "array", "items": {
            "type": "object",
            "properties": {"bbox": {"type": "array", "items": {"type": "number"},
                                    "minItems": 4, "maxItems": 4},
                           "type": {"type": "string", "enum": LEAF_TYPES},
                           "role": {"type": "string", "enum": list(ROLES)},
                           "shape": {"type": "string"}},
            "required": ["bbox", "type", "role", "shape"]}},
        "style": {"type": "object",
                  "properties": {k: {"type": "string", "enum": v} for k, v in STYLE_FORM.items()},
                  "required": list(STYLE_FORM)},
        "unsupported": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["shapes", "elements", "style", "unsupported"],
}


def _scaled_png(img: Image.Image) -> tuple[bytes, float]:
    im = img.convert("RGB")
    s = min(1.0, MAX_SIDE / max(im.size))
    if s < 1.0:
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue(), s


def _semantic_errors(inv: dict, W: int, H: int) -> list[str]:
    errs = []
    names = set()
    for sh in inv["shapes"]:
        name = sh["name"]
        if name in names or name.startswith("builtin:"):
            errs.append(f"shape name '{name}' is duplicated or reserved")
        names.add(name)
        for p in sh["parts"]:
            for k in ("fill", "stroke"):
                if p.get(k, "main") not in ("main", "stroke", "light", "white", "none"):
                    errs.append(f"shape '{name}': {k} must be main|stroke|light|white|none")
        try:
            ShapeDef.from_dict(name, sh)
        except ShapeError as exc:
            errs.append(f"shape '{name}': {exc}")
    for i, el in enumerate(inv["elements"]):
        x, y, w, h = el["bbox"]
        if w <= 0 or h <= 0 or x < -2 or y < -2 or x + w > W + 2 or y + h > H + 2:
            errs.append(f"element {i}: bbox {el['bbox']} is outside the {W}x{H} image")
        ref = el["shape"]
        if ref not in names and not (ref.startswith("builtin:") and ref[8:] in BUILTIN):
            errs.append(f"element {i}: unknown shape '{ref}'")
    return errs


def run_inventory(client: LLMClient, img: Image.Image, caption: str = "",
                  max_turns: int = 4, log=None) -> dict:
    png, s = _scaled_png(img)
    W, H = int(round(img.width * s)), int(round(img.height * s))

    def submit(a: dict) -> ToolOutput:
        errs = _semantic_errors(a, W, H)
        if errs:
            return ToolOutput([text_block("Rejected, fix and resubmit:\n- " + "\n- ".join(errs[:15]))],
                              is_error=True)
        return ToolOutput([text_block("Accepted.")], finish=True, payload=a)

    user = [text_block(f"Image size: {W} x {H} px." + (f"\nCaption: {caption}" if caption else "")),
            image_block(png)]
    res = run_tool_loop(client, SYSTEM, [{"role": "user", "content": user}],
                        [Tool("submit_inventory", "Submit the inventory of the figure.", SCHEMA, submit)],
                        max_turns, 400_000, require_finish_tool=True, log=log)
    inv = next((p["payload"] for p in res.payloads if p["tool"] == "submit_inventory"), None)
    if inv is None:
        return {"ok": False, "stop": res.stop, "usage": res.usage}
    inv = json.loads(json.dumps(inv))  # deep copy
    k = 1.0 / s  # back to original image pixels
    for sh in inv["shapes"]:
        sh["examples"] = [[v * k for v in bb] for bb in sh["examples"]]
    for el in inv["elements"]:
        el["bbox"] = [v * k for v in el["bbox"]]
    return {"ok": True, "inventory": inv, "scale": s, "stop": res.stop, "usage": res.usage}
