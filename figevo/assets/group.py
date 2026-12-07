"""Grouping: masks -> semantic elements (one vision-model call per figure, cached).

The model sees the figure and a copy with numbered masks (set-of-marks), plus the
mask table, and returns elements built from masks. Element boxes are the union of
their masks' pixel boxes, so geometry comes from segmentation, semantics from the
model.

Element fields
  type       panel | group | module | data | op | text | visual | connector | decoration
  masks      mask ids that make up the element (may be empty if no mask covers it;
             then bbox must be given in the coordinates of the shown image)
  concept    from the fixed taxonomy (concepts.py)
  label      the text the element shows (if any)
  role       input | output | data | model | ours | baseline | loss | process | annotation | other
  shape      for module/data/op boxes: closest built-in shape or "other"
  placement  for visual: figure (standalone picture) | icon (small symbol inside a box)
  host       for icons: index (in this list) of the box that contains it
  rendering  for visual: flat | shaded | photo | plot   (hint for the discriminator)
  description  one short sentence: what is drawn and how
"""

from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image

from ..concepts import CONCEPT_NAMES
from ..extract.inventory import STYLE_FORM
from ..llm import LLMClient, image_block, text_block
from ..loop import Tool, ToolOutput, run_tool_loop
from ..scene import ROLES
from ..shapes import BUILTIN
from .segment import Mask, overlay

TYPES = ("panel", "group", "module", "data", "op", "text", "visual", "connector", "decoration")

SYSTEM = f"""You analyse a method figure from a scientific paper so that its visual vocabulary
can be reused. You get the figure, a copy with numbered region outlines (masks), and the
table of masks. List the figure's elements; build each from the masks that belong to it.

Rules
- Every box, picture, icon and free-standing text is one element. Arrows are "connector"
  (just list them; they are not reconstructed). Ornaments are "decoration".
- "visual" means anything that is *drawn* rather than a labelled box: example images,
  stacks of feature maps, cubes, plots, curves, icons of people/robots/documents,
  molecules, etc. For each visual say whether it stands alone in the figure
  (placement "figure") or is a small symbol inside a box (placement "icon", with "host"
  the index of that box in your list), and how it is rendered (flat / shaded / photo /
  plot).
- concept: what the element is about, from {list(CONCEPT_NAMES)}.
- If no mask covers an element, give "bbox" [x, y, w, h] in the shown image's pixels.
- style: the figure's overall style form, using these enums: {json.dumps(STYLE_FORM)}.
- unsupported: drawing idioms you see that are not captured by the elements above.
Submit once with submit_elements."""

_EL = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": list(TYPES)},
        "masks": {"type": "array", "items": {"type": "integer"}},
        "bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
        "concept": {"type": "string", "enum": list(CONCEPT_NAMES)},
        "label": {"type": "string"},
        "role": {"type": "string", "enum": list(ROLES)},
        "shape": {"type": "string", "enum": list(BUILTIN) + ["other"]},
        "placement": {"type": "string", "enum": ["figure", "icon"]},
        "host": {"type": "integer"},
        "rendering": {"type": "string", "enum": ["flat", "shaded", "photo", "plot"]},
        "description": {"type": "string"},
    },
    "required": ["type", "masks"],
}
SCHEMA = {
    "type": "object",
    "properties": {
        "elements": {"type": "array", "items": _EL},
        "style": {"type": "object", "properties": {k: {"type": "string", "enum": list(v)}
                                                   for k, v in STYLE_FORM.items()}},
        "unsupported": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["elements"],
}


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def group_elements(client: LLMClient, img: Image.Image, masks: list[Mask], caption: str,
                   log=None, max_side: int = 1568) -> dict:
    view, r = overlay(img, masks, max_side)
    plain = img.convert("RGB").resize(view.size, Image.LANCZOS)
    table = [{"id": m.id, "bbox": [round(v * r) for v in m.bbox]} for m in masks]
    by_id = {m.id: m for m in masks}

    def submit(a: dict) -> ToolOutput:
        errs = []
        for i, e in enumerate(a["elements"]):
            bad = [k for k in e.get("masks", []) if k not in by_id]
            if bad:
                errs.append(f"element {i}: unknown mask ids {bad}")
            if not e.get("masks") and not e.get("bbox") and e["type"] not in ("connector", "decoration"):
                errs.append(f"element {i}: needs masks or a bbox")
            if e["type"] == "visual" and e.get("placement") == "icon":
                h = e.get("host")
                if h is None or not 0 <= h < len(a["elements"]) or h == i:
                    errs.append(f"element {i}: icon needs host = index of its box")
        if errs:
            return ToolOutput([text_block("Rejected:\n- " + "\n- ".join(errs[:12]))], is_error=True)
        return ToolOutput([text_block("ok")], finish=True, payload=a)

    tool = Tool("submit_elements", "Submit the element list.", SCHEMA, submit)
    content = [text_block(f"Caption: {caption}"), text_block("Figure:"), image_block(_png(plain)),
               text_block("With numbered masks:"), image_block(_png(view)),
               text_block("MASKS_JSON: " + json.dumps(table))]
    res = run_tool_loop(client, SYSTEM, [{"role": "user", "content": content}], [tool],
                        max_turns=4, token_budget=300_000, require_finish_tool=True, log=log)
    payload = next((p["payload"] for p in res.payloads), None)
    if payload is None:
        return {"ok": False, "stop": res.stop, "usage": res.usage}
    els = []
    for i, e in enumerate(payload["elements"]):
        if e.get("masks"):
            ms = [by_id[k] for k in e["masks"]]
            x0 = min(m.bbox[0] for m in ms)
            y0 = min(m.bbox[1] for m in ms)
            x1 = max(m.bbox[0] + m.bbox[2] for m in ms)
            y1 = max(m.bbox[1] + m.bbox[3] for m in ms)
            bb = [x0, y0, x1 - x0, y1 - y0]
        elif e.get("bbox"):
            bb = [v / r for v in e["bbox"]]
        else:
            bb = None
        els.append({"index": i, **e, "bbox": bb})
    return {"ok": True, "elements": els, "style": payload.get("style", {}),
            "unsupported": payload.get("unsupported", []), "scale": r, "usage": res.usage}


def group_cached(client: LLMClient | None, img: Image.Image, masks: list[Mask], caption: str,
                 out_dir: Path) -> dict:
    p = out_dir / "elements.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    if client is None:
        return {"ok": False, "stop": "no_client"}

    def log(rec):
        with (out_dir / "group_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    res = group_elements(client, img, masks, caption, log)
    if res.get("ok"):
        p.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res
