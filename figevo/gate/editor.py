"""Editor: proposes typed ops that fix the critics' diagnoses.

It sees the rendering with id tags, the scene as JSON (no provenance), the diagnoses,
and can browse the asset library (``list_assets``). Every op says which diagnoses it
addresses; the gate accepts an op group only if the issuing critic confirms that its
diagnosis is gone.
"""

from __future__ import annotations

import io
import json

from PIL import Image, ImageDraw

from ..glyph import render_png
from ..llm import LLMClient, image_block, text_block
from ..loop import Tool, ToolOutput, run_tool_loop
from ..ops import OP_SCHEMA, __doc__ as OPS_DOC
from ..shapes import BUILTIN

SYSTEM = f"""You are the author of a scientific paper, fixing the method figure after a review.
You see the figure (each element has an id tag), the scene as JSON and the reviewers'
diagnoses. Propose edits as typed ops; each op must list in "addresses" the diagnosis ids
it fixes. Fix design problems; do not rewrite the science.

Op vocabulary:
{OPS_DOC}
Shapes: {list(BUILTIN)}. Colors are #RRGGBB. For depiction problems, look for a fitting
picture with list_assets and attach it with use_asset (placement "figure" for a standalone
picture with the label below it, "icon" for a small symbol inside the box).
Submit all ops at once with submit_ops."""

LIST_SCHEMA = {"type": "object", "properties": {"concept": {"type": "string"}}}
SUBMIT_SCHEMA = {"type": "object", "properties": {"ops": {"type": "array", "items": OP_SCHEMA}},
                 "required": ["ops"]}


def catalog(library, concept: str | None = None) -> tuple[list[dict], bytes | None]:
    items = [a for a in library.active("asset") if not concept or a.payload.get("concept") == concept]
    rows = [{"asset": a.id, "concept": a.payload.get("concept"), "mode": a.payload.get("mode"),
             "placement": a.payload.get("placement"), "description": a.payload.get("description", ""),
             "used_by_papers": a.support} for a in items[:24]]
    vec = [a for a in items[:24] if a.payload.get("mode") == "vector"]
    if not vec:
        return rows, None
    cell = 110
    cols = min(6, len(vec))
    img = Image.new("RGB", (cols * cell, ((len(vec) + cols - 1) // cols) * (cell + 14)), "#FFFFFF")
    d = ImageDraw.Draw(img)
    for i, a in enumerate(vec):
        x, y = (i % cols) * cell, (i // cols) * (cell + 14)
        g = Image.open(io.BytesIO(render_png(a.payload["glyph"], None, cell - 10, cell - 10)))
        img.paste(g, (x + 5, y + 14))
        d.text((x + 4, y + 1), a.id, fill="#000000")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return rows, buf.getvalue()


def propose(client: LLMClient, sample, png_ids: bytes, scene_desc: dict, diagnoses: list[dict],
            library, max_turns: int = 6, log=None) -> dict:
    def list_assets(a: dict) -> ToolOutput:
        rows, grid = catalog(library, a.get("concept"))
        out = [text_block("ASSETS_JSON: " + json.dumps(rows, ensure_ascii=False))]
        if grid:
            out.append(image_block(grid))
        return ToolOutput(out)

    diag_ids = {d["id"] for d in diagnoses}

    def submit(a: dict) -> ToolOutput:
        bad = [i for i, op in enumerate(a["ops"]) if not set(op.get("addresses", [])) & diag_ids]
        if bad:
            return ToolOutput([text_block(f"ops {bad} do not address any diagnosis id")], is_error=True)
        return ToolOutput([text_block("ok")], finish=True, payload=a["ops"])

    tools = [Tool("list_assets", "List library assets (optionally of one concept), with previews.",
                  LIST_SCHEMA, list_assets),
             Tool("submit_ops", "Submit the edit ops.", SUBMIT_SCHEMA, submit)]
    content = [text_block(f"Caption:\n{sample.caption}\n\nMethod (excerpt):\n{sample.method[:4000]}"),
               text_block("Figure:"), image_block(png_ids),
               text_block("SCENE_JSON: " + json.dumps(scene_desc, ensure_ascii=False)),
               text_block("DIAGNOSES_JSON: " + json.dumps(diagnoses, ensure_ascii=False))]
    res = run_tool_loop(client, SYSTEM, [{"role": "user", "content": content}], tools, max_turns,
                        400_000, require_finish_tool=True, log=log)
    ops = next((p["payload"] for p in res.payloads if p["tool"] == "submit_ops"), None)
    return {"ops": ops or [], "stop": res.stop, "turns": res.turns, "usage": res.usage}
