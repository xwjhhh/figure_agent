"""Critics: review a rendered figure and return typed diagnoses (B2 gate, B3 signal).

Two modes
  with reference   training: the paper's own human figure is shown as the target
  without          test time (B2/B4 inference): judged on its own

A diagnosis names the elements/edges it is about, so the editor can act on it and
attribution can follow provenance from it. ``recheck`` asks the critic that issued a
diagnosis whether it is still present in another rendering (after an edit, or in a
counterfactual replay); it is asked ``votes`` times and the majority counts.
"""

from __future__ import annotations

import json

from ..llm import LLMClient, image_block, text_block
from ..loop import Tool, ToolOutput, run_tool_loop

CATEGORIES = {
    "depiction": "something is a text box that should be drawn (picture, icon, glyph), or a drawing is wrong",
    "encoding": "visual channels do not carry meaning consistently (colors, line styles, arrow types)",
    "layout": "arrangement, alignment, balance, flow direction, grouping",
    "text": "too much or too long text, labels that should be shorter or moved out of boxes",
    "emphasis": "the paper's own contribution or the main path is not visually highlighted",
    "color": "palette is generic, clashing, or low-contrast",
    "shape": "element shapes do not fit what they represent",
    "faithfulness": "content missing, wrong or invented with respect to the method",
}
SEVERITIES = ("minor", "major", "critical")

REVIEW_SYSTEM = """You review the method figure of a scientific paper as a demanding reviewer
would before it is submitted. You see the rendered figure (each element has an id tag) and
the scene as JSON. {ref}

Report concrete problems as diagnoses. Each diagnosis:
- category: one of {cats}
- severity: minor | major | critical
- elements / edges: the ids the problem is about (required for every problem that is
  about specific parts of the figure)
- problem: what is wrong, in one sentence; suggestion: what would fix it
Then give an overall score 1-10 and pass = true if the figure could be submitted as is
(no major or critical problem left). Submit once with submit_review."""

REF_YES = ("You also see the figure the authors drew for this paper: use it as the "
           "standard for quality and visual vocabulary, not as something to copy exactly.")
REF_NO = "Judge the figure on its own."

RECHECK_SYSTEM = """You check one previously reported problem in a method figure. You see the
current rendering (with id tags), the scene as JSON, and the problem. Answer whether this
specific problem is still present. Do not report other problems. Submit with submit_recheck."""

_DIAG = {"type": "object", "properties": {
    "category": {"type": "string", "enum": list(CATEGORIES)},
    "severity": {"type": "string", "enum": list(SEVERITIES)},
    "elements": {"type": "array", "items": {"type": "string"}},
    "edges": {"type": "array", "items": {"type": "string"}},
    "problem": {"type": "string"}, "suggestion": {"type": "string"}},
    "required": ["category", "severity", "problem"]}
REVIEW_SCHEMA = {"type": "object", "properties": {
    "diagnoses": {"type": "array", "items": _DIAG},
    "score": {"type": "integer", "minimum": 1, "maximum": 10},
    "pass": {"type": "boolean"}},
    "required": ["diagnoses", "score", "pass"]}
RECHECK_SCHEMA = {"type": "object", "properties": {"present": {"type": "boolean"},
                                                   "reason": {"type": "string"}},
                  "required": ["present"]}


def _content(sample, png_ids: bytes, scene_desc: dict, reference_png: bytes | None, extra: str = "") -> list:
    c = [text_block(f"Caption:\n{sample.caption}\n\nMethod (excerpt):\n{sample.method[:6000]}"),
         text_block("Current figure:"), image_block(png_ids),
         text_block("SCENE_JSON: " + json.dumps(scene_desc, ensure_ascii=False))]
    if reference_png is not None:
        c += [text_block("Authors' figure for this paper:"), image_block(reference_png)]
    if extra:
        c.append(text_block(extra))
    return c


class Critic:
    def __init__(self, client: LLMClient, name: str, votes: int = 1, max_diagnoses: int = 8):
        self.client, self.name, self.votes, self.max_diagnoses = client, name, votes, max_diagnoses

    def review(self, sample, png_ids: bytes, scene_desc: dict, reference_png: bytes | None = None,
               log=None) -> dict:
        valid_el = {e["id"] for e in scene_desc["elements"]}
        valid_ed = {x["id"] for x in scene_desc["edges"]}

        def submit(a: dict) -> ToolOutput:
            bad = sorted({i for d in a["diagnoses"] for i in d.get("elements", []) if i not in valid_el} |
                         {i for d in a["diagnoses"] for i in d.get("edges", []) if i not in valid_ed})
            if bad:
                return ToolOutput([text_block(f"Unknown ids {bad}; use ids from the scene.")], is_error=True)
            return ToolOutput([text_block("ok")], finish=True, payload=a)
        system = REVIEW_SYSTEM.format(ref=REF_YES if reference_png is not None else REF_NO,
                                      cats=json.dumps(CATEGORIES))
        res = run_tool_loop(self.client, system,
                            [{"role": "user", "content": _content(sample, png_ids, scene_desc, reference_png)}],
                            [Tool("submit_review", "Submit the review.", REVIEW_SCHEMA, submit)],
                            max_turns=3, token_budget=300_000, require_finish_tool=True, log=log)
        p = next((x["payload"] for x in res.payloads), None)
        if p is None:
            return {"critic": self.name, "ok": False, "pass": False, "score": 0, "diagnoses": []}
        order = {"critical": 0, "major": 1, "minor": 2}
        ds = sorted(p["diagnoses"], key=lambda d: order[d["severity"]])[: self.max_diagnoses]
        for i, d in enumerate(ds, 1):
            d["id"] = f"{self.name}-d{i}"
            d["critic"] = self.name
            d.setdefault("elements", [])
            d.setdefault("edges", [])
        return {"critic": self.name, "ok": True, "pass": bool(p["pass"]), "score": int(p["score"]),
                "diagnoses": ds, "usage": res.usage}

    def recheck(self, sample, png_ids: bytes, scene_desc: dict, diagnosis: dict,
                reference_png: bytes | None = None) -> bool:
        """Majority vote over ``votes`` calls: is the problem still present?"""
        keep = {k: diagnosis.get(k) for k in ("category", "severity", "elements", "edges", "problem")}
        yes = 0
        for _ in range(self.votes):
            res = run_tool_loop(
                self.client, RECHECK_SYSTEM,
                [{"role": "user", "content": _content(sample, png_ids, scene_desc, reference_png,
                                                      "PROBLEM_JSON: " + json.dumps(keep, ensure_ascii=False))}],
                [Tool("submit_recheck", "Is the problem still present?", RECHECK_SCHEMA,
                      lambda a: ToolOutput([text_block("ok")], finish=True, payload=a))],
                max_turns=3, token_budget=200_000, require_finish_tool=True)
            p = next((x["payload"] for x in res.payloads), None) or {"present": True}
            yes += bool(p["present"])
        return yes * 2 > self.votes


def gate(reviews: list[dict]) -> bool:
    """Pass when a majority of critics pass and no critical diagnosis remains."""
    ok = [r for r in reviews if r.get("ok")]
    if not ok:
        return False
    if any(d["severity"] == "critical" for r in ok for d in r["diagnoses"]):
        return False
    return sum(r["pass"] for r in ok) * 2 > len(ok)
