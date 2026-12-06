"""Model-based evaluation used during development (use a model family that is
different from the one that plans and extracts).

pairwise       two conditions on the same paper; both presentation orders; a dimension
               counts as a win only if both orders agree, otherwise a tie
discriminator  generated figure vs the paper's author figure; "which one did the authors
               draw?"; both orders; accuracy near 50% means hard to tell apart
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

from PIL import Image

from ..llm import LLMClient, image_block, text_block
from ..loop import Tool, ToolOutput, run_tool_loop

DIMS = ("faithfulness", "readability", "aesthetics", "conciseness", "overall")

PAIR_SYSTEM = """You review two candidate method figures (A and B) for the same paper. Judge
them as a careful reviewer would, using the method text and caption.
- faithfulness: shows the method correctly, nothing invented or missing
- readability: easy to follow at print size; clear flow and labels
- aesthetics: looks like a polished figure in a published paper
- conciseness: shows what matters without clutter
- overall: which one you would rather put in the paper
For each dimension answer A, B or tie. Submit with submit_verdict."""

DISC_SYSTEM = """Two method figures for the same paper are shown. One was drawn by the paper's
authors, the other was generated automatically. Decide which one the authors drew and
submit your answer (first or second) with submit_choice."""


def _png(path: str | Path, max_side: int = 1400) -> bytes:
    im = Image.open(path).convert("RGB")
    r = min(1.0, max_side / max(im.size))
    if r < 1:
        im = im.resize((int(im.width * r), int(im.height * r)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _ask(client: LLMClient, system: str, content: list, tool: Tool) -> dict | None:
    res = run_tool_loop(client, system, [{"role": "user", "content": content}], [tool],
                        max_turns=3, token_budget=200_000, require_finish_tool=True)
    return next((p["payload"] for p in res.payloads), None)


def _pair_once(client, method: str, caption: str, a: bytes, b: bytes) -> dict | None:
    schema = {"type": "object", "properties": {d: {"type": "string", "enum": ["A", "B", "tie"]}
                                               for d in DIMS}, "required": list(DIMS)}
    tool = Tool("submit_verdict", "Submit the verdict per dimension.", schema,
                lambda x: ToolOutput([text_block("ok")], finish=True, payload=x))
    content = [text_block(f"Caption:\n{caption}\n\nMethod text:\n{method[:12000]}"),
               text_block("Figure A:"), image_block(a), text_block("Figure B:"), image_block(b)]
    return _ask(client, PAIR_SYSTEM, content, tool)


def pairwise(client: LLMClient, sample, fig_x: Path, fig_y: Path) -> dict:
    """Returns per dimension 'x', 'y' or 'tie' (x = first condition)."""
    a, b = _png(fig_x), _png(fig_y)
    v1 = _pair_once(client, sample.method, sample.caption, a, b) or {}
    v2 = _pair_once(client, sample.method, sample.caption, b, a) or {}
    out = {}
    for d in DIMS:
        r1 = {"A": "x", "B": "y"}.get(v1.get(d), "tie")
        r2 = {"A": "y", "B": "x"}.get(v2.get(d), "tie")
        out[d] = r1 if r1 == r2 else "tie"
    return {"verdict": out, "raw": [v1, v2]}


def discriminate(client: LLMClient, sample, generated: Path) -> dict:
    schema = {"type": "object", "properties": {"authors_drew": {"type": "string",
                                                                "enum": ["first", "second"]}},
              "required": ["authors_drew"]}
    tool = Tool("submit_choice", "Submit which figure the authors drew.", schema,
                lambda x: ToolOutput([text_block("ok")], finish=True, payload=x))
    gen, hum = _png(generated), _png(sample.gt_image)
    correct = []
    for first, second, human_pos in ((gen, hum, "second"), (hum, gen, "first")):
        content = [text_block(f"Caption: {sample.caption}"), text_block("First figure:"),
                   image_block(first), text_block("Second figure:"), image_block(second)]
        ans = _ask(client, DISC_SYSTEM, content, tool) or {}
        correct.append(ans.get("authors_drew") == human_pos)
    return {"correct": correct}


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(c - h, 3), round(c + h, 3)


def summarize_pairwise(rows: list[dict]) -> dict:
    out = {}
    for d in DIMS:
        w = sum(1 for r in rows if r["verdict"][d] == "y")
        l = sum(1 for r in rows if r["verdict"][d] == "x")
        t = len(rows) - w - l
        out[d] = {"wins_second": w, "wins_first": l, "ties": t, "p_sign": round(sign_test(w, l), 4)}
    return out


def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
