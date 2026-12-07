"""Rebuild one human element as a reusable asset.

vector  an agent writes a parametric glyph (glyph.py). Each try is rendered and shown
        next to the original with the deterministic fidelity score; the agent revises
        and submits. It also declares which parameters a new paper may change.
raster  an agent writes a prompt *template* with named slots and fills them; images
        are generated (cached) and shown next to the original. Slots are marked
        "content" (filled from the new element's label when the asset is reused)
        or "style" (kept, this is the learned part).

Both return a candidate; admission is decided afterwards by fidelity.metric and an
independent fidelity.judge.
"""

from __future__ import annotations

import io
import json

from PIL import Image

from ..glyph import GLYPH_DOC, GlyphError, render_png, validate
from ..imagegen import ImageCache, ImageGen, fill_template, pick_size
from ..llm import LLMClient, image_block, text_block
from ..loop import Tool, ToolOutput, run_tool_loop
from .fidelity import background_hex, metric, side_by_side

VECTOR_SYSTEM = f"""You redraw one element cut out of a scientific figure as a parametric vector
glyph, so it can be reused in other figures.

Glyph language:
{GLYPH_DOC}

Guidelines
- Reproduce the structure, colors and proportions of the element; leave out its exact
  text (a new figure will have its own label) unless the text is a symbol that belongs to
  the drawing (e.g. "z", "+").
- Expose as parameters what a new figure may need to change (count of repeated parts,
  main colors). A color parameter may carry "bind": "main" to follow the host element's
  color in the new figure.
- Use render_glyph to see your glyph next to the original with a similarity score, then
  improve it; submit with submit_glyph when it matches (score >= {{target}}) or when it
  cannot get closer."""

RASTER_SYSTEM = """You write an image-generation prompt that reproduces one element cut out of a
scientific figure (a picture that cannot be drawn with simple vector shapes), so that the
same kind of picture can be generated for other papers.

Write the prompt as a template with named {slots}. Mark each slot as "content" (what is
depicted; it will be replaced by the new element's subject) or "style" (how it looks:
medium, palette with hex colors, viewpoint, background, framing; kept as learned). Always
ask for a plain white background and no text.
Use generate_image to try a filled template (shown next to the original), then submit
with submit_template."""

GLYPH_SCHEMA = {"type": "object", "properties": {"glyph": {"type": "object"}}, "required": ["glyph"]}
SUBMIT_GLYPH = {"type": "object", "properties": {
    "glyph": {"type": "object"}, "name": {"type": "string"}, "description": {"type": "string"}},
    "required": ["glyph", "name"]}
GEN_SCHEMA = {"type": "object", "properties": {
    "template": {"type": "string"}, "slots": {"type": "object"}, "seed": {"type": "integer"}},
    "required": ["template", "slots"]}
SUBMIT_TEMPLATE = {"type": "object", "properties": {
    "template": {"type": "string"}, "slots": {"type": "object"}, "slot_roles": {"type": "object"},
    "name": {"type": "string"}, "description": {"type": "string"}},
    "required": ["template", "slots", "slot_roles", "name"]}


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _size(crop: Image.Image, max_side: int = 200) -> tuple[int, int]:
    r = max_side / max(crop.size)
    return max(8, int(crop.width * r)), max(8, int(crop.height * r))


def vector_agent(client: LLMClient, crop: Image.Image, info: dict, target: float = 0.75,
                 max_turns: int = 8, log=None) -> dict:
    crop_png = _png(crop)
    w, h = _size(crop)
    bg = background_hex(crop)
    best: dict = {"score": -1.0}

    def try_glyph(g: dict) -> tuple[dict | None, str, bytes | None]:
        errs = validate(g)
        if errs:
            return None, "; ".join(errs[:5]), None
        try:
            png = render_png(g, None, w, h, bg=bg)
        except GlyphError as exc:
            return None, str(exc), None
        m = metric(crop_png, png)
        if m["score"] > best["score"]:
            best.update({"score": m["score"], "glyph": g, "metric": m})
        return m, "", png

    def render(a: dict) -> ToolOutput:
        m, err, png = try_glyph(a["glyph"])
        if m is None:
            return ToolOutput([text_block(f"Invalid glyph: {err}")], is_error=True)
        return ToolOutput([text_block(f"similarity {json.dumps(m)} (left original, right yours)"),
                           image_block(side_by_side(crop_png, png))])

    def submit(a: dict) -> ToolOutput:
        m, err, _ = try_glyph(a["glyph"])
        if m is None:
            return ToolOutput([text_block(f"Invalid glyph: {err}")], is_error=True)
        return ToolOutput([text_block("submitted")], finish=True,
                          payload={"glyph": a["glyph"], "name": a["name"],
                                   "description": a.get("description", ""), "metric": m})

    tools = [Tool("render_glyph", "Render a glyph next to the original and score it.", GLYPH_SCHEMA, render),
             Tool("submit_glyph", "Submit the final glyph.", SUBMIT_GLYPH, submit)]
    content = [text_block(f"Element: {json.dumps(info, ensure_ascii=False)}\nOriginal crop:"),
               image_block(crop_png)]
    res = run_tool_loop(client, VECTOR_SYSTEM.replace("{target}", str(target)),
                        [{"role": "user", "content": content}], tools, max_turns, 400_000,
                        require_finish_tool=True, log=log)
    out = next((p["payload"] for p in res.payloads if p["tool"] == "submit_glyph"), None)
    if out is None and best.get("glyph") is not None:     # ran out of turns: keep the best try
        out = {"glyph": best["glyph"], "name": info.get("concept", "glyph"), "description": "",
               "metric": best["metric"], "unsubmitted": True}
    return {"ok": out is not None, "candidate": out, "stop": res.stop, "turns": res.turns,
            "usage": res.usage}


def raster_agent(client: LLMClient, gen: ImageGen | None, cache: ImageCache, crop: Image.Image,
                 info: dict, max_turns: int = 6, log=None) -> dict:
    if gen is None:
        return {"ok": False, "stop": "no_image_model"}
    crop_png = _png(crop)
    size = pick_size(*crop.size)

    def make(template: str, slots: dict, seed: int = 0) -> bytes:
        prompt = fill_template(template, {k: str(v) for k, v in slots.items()})
        p = cache.get_or_make(gen, gen.model, prompt, seed, size)
        return p.read_bytes()

    def generate(a: dict) -> ToolOutput:
        png = make(a["template"], a["slots"], int(a.get("seed", 0)))
        m = metric(crop_png, png)
        return ToolOutput([text_block(f"similarity {json.dumps(m)} (left original, right generated)"),
                           image_block(side_by_side(crop_png, png))])

    def submit(a: dict) -> ToolOutput:
        roles = {k: a["slot_roles"].get(k, "style") for k in a["slots"]}
        if not any(v == "content" for v in roles.values()):
            return ToolOutput([text_block("Mark at least one slot as content.")], is_error=True)
        if any(v not in ("content", "style") for v in roles.values()):
            return ToolOutput([text_block("slot roles must be content or style")], is_error=True)
        png = make(a["template"], a["slots"], 0)
        return ToolOutput([text_block("submitted")], finish=True,
                          payload={"template": a["template"], "slots": a["slots"], "slot_roles": roles,
                                   "name": a["name"], "description": a.get("description", ""),
                                   "metric": metric(crop_png, png), "gen_model": gen.model,
                                   "gen_size": list(size)})

    tools = [Tool("generate_image", "Generate an image from a filled template.", GEN_SCHEMA, generate),
             Tool("submit_template", "Submit the final template.", SUBMIT_TEMPLATE, submit)]
    content = [text_block(f"Element: {json.dumps(info, ensure_ascii=False)}\nOriginal crop:"),
               image_block(crop_png)]
    res = run_tool_loop(client, RASTER_SYSTEM, [{"role": "user", "content": content}], tools,
                        max_turns, 400_000, require_finish_tool=True, log=log)
    out = next((p["payload"] for p in res.payloads if p["tool"] == "submit_template"), None)
    return {"ok": out is not None, "candidate": out, "stop": res.stop, "turns": res.turns,
            "usage": res.usage}


def candidate_png(cand: dict, mode: str, cache: ImageCache | None, size=(200, 200),
                  bg: str = "#FFFFFF") -> bytes | None:
    """Rendering of an admitted/candidate asset at its default parameters."""
    if mode == "vector":
        return render_png(cand["glyph"], None, *size, bg=bg)
    if cache is None:
        return None
    prompt = fill_template(cand["template"], cand["slots"])
    p = cache.path(cache.key(cand.get("gen_model", "?"), prompt, 0, tuple(cand.get("gen_size", [512, 512]))))
    return p.read_bytes() if p.exists() else None
