"""Does a reconstruction look like the human element? Two independent checks.

metric   deterministic, on foreground-normalized crops: silhouette IoU, color
         histogram intersection, structure correlation (grayscale) and aspect ratio.
judge    a vision model compares the two crops (1-5); use a different model family
         from the one that drew the reconstruction.

An element enters the asset library only if both pass.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from ..llm import LLMClient, image_block, text_block
from ..loop import Tool, ToolOutput, run_tool_loop

WEIGHTS = {"silhouette": 0.35, "color": 0.30, "structure": 0.25, "aspect": 0.10}


def _img(x) -> Image.Image:
    if isinstance(x, (bytes, bytearray)):
        return Image.open(io.BytesIO(x)).convert("RGB")
    return x.convert("RGB")


def _bg(a: np.ndarray) -> np.ndarray:
    """Background = most common color on the crop's border (white page or a box fill)."""
    b = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).astype(int) // 8 * 8
    vals, cnt = np.unique(b[:, 0] * 65536 + b[:, 1] * 256 + b[:, 2], return_counts=True)
    v = int(vals[np.argmax(cnt)])
    return np.array([v >> 16, (v >> 8) & 255, v & 255]) + 4


def _fg(a: np.ndarray, bg: np.ndarray | None = None) -> np.ndarray:
    bg = _bg(a) if bg is None else bg
    return np.abs(a.astype(int) - bg).sum(-1) > 36


def background_hex(x) -> str:
    """Background color of a crop (to draw candidates on the same ground)."""
    r, g, b = (int(min(255, v)) for v in _bg(np.asarray(_img(x))))
    return "#{:02X}{:02X}{:02X}".format(r, g, b)


def _tight(img: Image.Image) -> Image.Image:
    a = np.asarray(img)
    m = _fg(a, _bg(a))
    if not m.any():
        return img
    ys, xs = np.nonzero(m)
    return img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))


def metric(human, candidate, size: int = 96) -> dict:
    A, B = _tight(_img(human)), _tight(_img(candidate))
    ra, rb = A.width / max(1, A.height), B.width / max(1, B.height)
    aspect = min(ra, rb) / max(ra, rb)
    bga, bgb = _bg(np.asarray(_img(human))), _bg(np.asarray(_img(candidate)))
    a = np.asarray(A.resize((size, size), Image.LANCZOS))
    b = np.asarray(B.resize((size, size), Image.LANCZOS))
    ma, mb = _fg(a, bga), _fg(b, bgb)
    union = (ma | mb).sum()
    sil = float((ma & mb).sum() / union) if union else 1.0

    def hist(x, m):
        if not m.any():
            return np.zeros(64)
        q = (x[m] >> 6).astype(int)
        h = np.bincount(q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2], minlength=64).astype(float)
        return h / h.sum()
    col = float(np.minimum(hist(a, ma), hist(b, mb)).sum())
    ga = a.astype(float).mean(-1)
    gb = b.astype(float).mean(-1)
    sa, sb = ga.std(), gb.std()
    if sa < 1e-6 or sb < 1e-6:
        st = 1.0 if abs(ga.mean() - gb.mean()) < 8 else 0.0
    else:
        st = float(max(0.0, ((ga - ga.mean()) * (gb - gb.mean())).mean() / (sa * sb)))
    parts = {"silhouette": sil, "color": col, "structure": st, "aspect": aspect}
    score = sum(WEIGHTS[k] * v for k, v in parts.items())
    return {**{k: round(v, 4) for k, v in parts.items()}, "score": round(score, 4)}


def side_by_side(human, candidate, height: int = 220) -> bytes:
    A, B = _img(human), _img(candidate)
    ra, rb = height / max(1, A.height), height / max(1, B.height)
    A = A.resize((max(1, int(A.width * ra)), height), Image.LANCZOS)
    B = B.resize((max(1, int(B.width * rb)), height), Image.LANCZOS)
    out = Image.new("RGB", (A.width + B.width + 30, height + 20), "#FFFFFF")
    out.paste(A, (10, 10))
    out.paste(B, (A.width + 20, 10))
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


JUDGE_SYSTEM = """You compare two small images. LEFT is an element cut out of a published
scientific figure. RIGHT is a redrawn version. Rate how well RIGHT reproduces LEFT as a
figure element: the same kind of object, the same arrangement of parts, similar colors
and drawing style. Ignore small differences in text rendering, line width and exact
size. 5 = a reader would see them as the same depiction; 4 = clearly the same idea with
minor differences; 3 = recognizably related; 2 = different; 1 = unrelated.
Submit with submit_judgement."""


def judge(client: LLMClient, human_png: bytes, cand_png: bytes, description: str = "") -> dict:
    schema = {"type": "object", "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 5},
                                               "reason": {"type": "string"}},
              "required": ["score"]}
    tool = Tool("submit_judgement", "Submit the rating.", schema,
                lambda x: ToolOutput([text_block("ok")], finish=True, payload=x))
    content = [text_block(f"Element: {description}" if description else "Element:"),
               image_block(side_by_side(human_png, cand_png))]
    res = run_tool_loop(client, JUDGE_SYSTEM, [{"role": "user", "content": content}], [tool],
                        max_turns=3, token_budget=100_000, require_finish_tool=True)
    p = next((x["payload"] for x in res.payloads), None) or {"score": 1, "reason": "no answer"}
    return {"score": int(p.get("score", 1)), "reason": p.get("reason", "")}
