"""Editor: plays an author preparing the figure for submission.

It sees the rendered figure with element-id tags, an element table and the
deterministic check report, plus (optionally) published figures from *other*
papers as a quality reference. It proposes typed design-level edits; geometric
hygiene is handled automatically and is not its job.

The editor never sees provenance, so it cannot hand attribution to the learner.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from threading import Event

from .checks import run_checks, summarize
from .config import Config
from .edits import CATEGORIES, EditError, apply_edit, describe_ops, edit_cost, tool_schema
from .llm import LLMClient, image_block, text_block
from .loop import Tool, ToolOutput, run_tool_loop
from .realize import realize
from .render import to_png
from .scene import Scene
from .textfit import FontBook

_CATS = "\n".join(f"- {k}: {v}" for k, v in sorted(CATEGORIES.items()))

EDITOR_SYSTEM = f"""You are the author of a scientific paper, preparing its method figure for
submission. You are shown the current figure (each element has a small id tag; tags are
only for you and are not part of the figure), a table of its elements, and an automatic
geometry report.

Your job is to find the design problems that would stop you from submitting this figure,
and fix them with edits. Work at the level of design, in these categories:
{_CATS}

Alignment, overlaps, text fitting and arrow routing are fixed automatically after every
edit. Do not spend edits on pixel-level adjustments.

Available operations (use apply_edits; each edit needs op, category, reason, args):
{describe_ops()}

Rules
- Every edit must name one category and give a short reason tied to a visible problem.
- Prefer few, meaningful edits. You have a budget of {{budget}} edits for this figure.
- After each apply_edits call you get the new figure. Check that the edit had the intended
  effect.
- If reference figures are provided, they are published figures from other papers. Use
  them only as a standard for quality and style; never copy their content.
- Call finish when the figure is ready for submission, or when no edit would clearly make
  it better, or when the budget is used up.
"""

FINISH_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["submittable", "needs_more_work"]},
                   "summary": {"type": "string"}},
    "required": ["verdict", "summary"],
}


def editor_system(budget: int) -> str:
    return EDITOR_SYSTEM.replace("{budget}", str(budget))


EDITOR_PROMPT_SHA = hashlib.sha256(EDITOR_SYSTEM.encode()).hexdigest()[:16]


def element_table(s: Scene) -> str:
    rows = ["id | type | role | parent | label | bbox | visual"]
    for e in sorted(s.el.values(), key=lambda e: (s.depth(e.id), e.y, e.x, e.id)):
        vis = e.visual.get("concept", "") if e.visual.get("mode") == "raster" else ""
        emph = " (emphasized)" if e.style.get("emphasis") else ""
        bbox = ",".join(f"{v:g}" for v in e.bbox)
        rows.append(f"{e.id} | {e.type} | {e.role}{emph} | {e.parent or '-'} | "
                    f"{e.label!r} | [{bbox}] | {vis}")
    rows.append("connectors:")
    for x in sorted(s.edges, key=lambda x: x.id):
        lab = f" ({x.label})" if x.label else ""
        rows.append(f"{x.id}: {x.src} -> {x.dst}{lab}")
    return "\n".join(rows)


def run_editor(client: LLMClient, scene: Scene, method_text: str, caption: str, cfg: Config,
               fonts: FontBook, reference_pngs: list[bytes] | None = None,
               target_aspect: float | None = None, log=None, *, cancel: Event | None = None) -> dict:
    """Runs the edit loop on an already realized scene.

    Returns {"scene", "edits", "edit_cost", "verdict", "stop", "turns", "usage", "prompt_sha"}.
    """
    state = {"scene": scene, "edits": [], "verdict": None, "round": 0}
    refs = reference_pngs or []

    def render_view(s: Scene) -> tuple[bytes, dict]:
        rz = realize(s, fonts, cfg)
        return to_png(rz, fonts, cfg, annotate_ids=True), run_checks(rz, target_aspect)

    def apply_edits(a: dict) -> ToolOutput:
        remaining = cfg.edit_budget - len(state["edits"])
        if remaining <= 0:
            return ToolOutput([text_block("Edit budget exhausted. Call finish.")], is_error=True)
        state["round"] += 1
        results, cur = [], state["scene"]
        for i, ed in enumerate(a["edits"][:remaining]):
            try:
                er = apply_edit(cur, {"op": ed["op"], "args": ed["args"]},
                                (cfg.new_element_w, cfg.new_element_h))
            except EditError as exc:
                results.append(f"edit {i + 1} ({ed['op']}): REJECTED - {exc}")
                continue
            rz = realize(er.scene, fonts, cfg, dirty=er.dirty)
            cur = rz.scene
            rec = {"round": state["round"], "op": ed["op"], "category": ed["category"],
                   "reason": ed["reason"], "args": ed["args"], "cost": edit_cost(ed["op"]),
                   "info": er.info, "dirty": sorted(er.dirty)}
            state["edits"].append(rec)
            state["scene"] = cur
            extra = f" -> {er.info}" if er.info else ""
            results.append(f"edit {i + 1} ({ed['op']}): applied{extra}")
        skipped = len(a["edits"]) - min(len(a["edits"]), remaining)
        if skipped:
            results.append(f"{skipped} edit(s) not applied: budget exhausted")
        png, rep = render_view(cur)
        left = cfg.edit_budget - len(state["edits"])
        txt = ("\n".join(results) + f"\n\nEdits left: {left}\nGeometry report: {summarize(rep)}"
               f"\n\nElement table:\n{element_table(cur)}")
        return ToolOutput([text_block(txt), image_block(png)])

    def finish(a: dict) -> ToolOutput:
        state["verdict"] = {"verdict": a["verdict"], "summary": a["summary"]}
        return ToolOutput([text_block("Finished.")], finish=True, payload=a)

    tools = [
        Tool("apply_edits", "Apply a list of typed design edits, then return the new figure.",
             tool_schema(cfg.max_edits_per_call), apply_edits),
        Tool("finish", "Declare the figure finished.", FINISH_SCHEMA, finish),
    ]
    png, rep = render_view(scene)
    first: list = [text_block(f"Figure caption:\n{caption}\n\nMethod section:\n"
                              f"{method_text[: cfg.method_max_chars]}")]
    if refs:
        first.append(text_block(f"Reference figures from other published papers ({len(refs)}):"))
        first += [image_block(r) for r in refs]
    first += [text_block("Current figure:"), image_block(png),
              text_block(f"Geometry report: {summarize(rep)}\n\nElement table:\n"
                         f"{element_table(scene)}\n\nEdit budget: {cfg.edit_budget}")]
    n_refs = len(refs)

    def compact(messages: list) -> list:
        # keep reference images and only the newest render
        out, seen_render = [], 0
        for idx in range(len(messages) - 1, -1, -1):
            m = messages[idx]
            blocks = []
            for b in reversed(m["content"]):
                if b["type"] == "tool_result":
                    inner = []
                    for c in reversed(b["content"]):
                        if c["type"] == "image":
                            seen_render += 1
                            c = c if seen_render <= 1 else text_block("[older render omitted]")
                        inner.append(c)
                    blocks.append({**b, "content": list(reversed(inner))})
                else:
                    blocks.append(b)
            blocks.reverse()
            if idx == 0 and seen_render >= 1:
                imgs = [i for i, b in enumerate(blocks) if b["type"] == "image"]
                if len(imgs) > n_refs:  # last image of the first message is the initial render
                    blocks[imgs[-1]] = text_block("[initial render omitted]")
            out.append({"role": m["role"], "content": blocks})
        return list(reversed(out))

    res = run_tool_loop(client, editor_system(cfg.edit_budget),
                        [{"role": "user", "content": first}], tools, cfg.editor_max_turns,
                        cfg.loop_token_budget, require_finish_tool=True, compact=compact,
                        repeat_warn=cfg.repeat_warn, repeat_stop=cfg.repeat_stop, log=log, cancel=cancel)
    return {"scene": state["scene"], "edits": state["edits"],
            "edit_cost": sum(e["cost"] for e in state["edits"]),
            "verdict": state["verdict"], "stop": res.stop, "turns": res.turns,
            "usage": res.usage, "prompt_sha": EDITOR_PROMPT_SHA}


def load_reference_pngs(paths: list[str | Path], max_side: int = 1200) -> list[bytes]:
    """Load reference figures (other papers' published figures) as PNG bytes."""
    import io

    from PIL import Image
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        r = min(1.0, max_side / max(im.size))
        if r < 1.0:
            im = im.resize((int(im.width * r), int(im.height * r)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        out.append(buf.getvalue())
    return out
