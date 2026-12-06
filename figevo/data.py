"""Sample loading. Adjust FIELD_ALIASES to the field names of your PaperBananaBench copy.

A sample needs a method text and a caption. The ground-truth figure is optional and
is only ever used by evaluators or, on the training split, by critics. It is never
passed to the planner.
"""

from __future__ import annotations

import json
from io import BytesIO
import random
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

FIELD_ALIASES = {
    "id": ("id", "sample_id", "idx", "paper_id", "uid"),
    "method": ("method", "method_text", "content", "context", "methodology", "text"),
    "caption": ("caption", "figure_caption", "visual_intent", "intent"),
    "category": ("category", "domain", "topic"),
    "gt_image": ("gt_image", "image", "image_path", "figure_path", "gt_path"),
    "aspect": ("aspect", "aspect_ratio"),
}


@dataclass
class Sample:
    id: str
    method: str
    caption: str
    category: str = ""
    gt_image: str = ""
    aspect: float | None = None
    extra: dict = field(default_factory=dict)


def _pick(d: dict, key: str):
    for k in FIELD_ALIASES[key]:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def load_samples(path: str | Path) -> list[Sample]:
    p = Path(path)
    if p.suffix == ".jsonl":
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else data.get("samples", data.get("data", []))
    out = []
    for i, r in enumerate(rows):
        method, caption = _pick(r, "method"), _pick(r, "caption")
        if not method or not caption:
            raise ValueError(f"row {i}: needs a method text and a caption; "
                             f"found keys {sorted(r)} (edit FIELD_ALIASES in data.py)")
        sid = str(_pick(r, "id") if _pick(r, "id") is not None else i)
        gt = _pick(r, "gt_image") or ""
        if gt and not Path(gt).is_absolute():
            gt = str((p.parent / gt).resolve())
        asp = _pick(r, "aspect")
        out.append(Sample(sid, str(method), str(caption), str(_pick(r, "category") or ""),
                          str(gt), float(asp) if asp else None,
                          {k: v for k, v in r.items() if not isinstance(v, (dict, list))}))
    return out


def stream_order(samples: list[Sample], seed: int | None) -> list[Sample]:
    """Deterministic stream order. seed=None keeps file order."""
    out = sorted(samples, key=lambda s: s.id) if seed is not None else list(samples)
    if seed is not None:
        random.Random(seed).shuffle(out)
    return out


def stratified_pick(samples: list[Sample], n: int, seed: int) -> list[Sample]:
    """n samples spread evenly over categories (round robin), deterministic.

    The order of the result is the learning order, so "the first d" of it is again
    spread over categories.
    """
    by_cat: dict[str, list[Sample]] = {}
    for s in sorted(samples, key=lambda s: s.id):
        by_cat.setdefault(s.category or "", []).append(s)
    rng = random.Random(seed)
    for lst in by_cat.values():
        rng.shuffle(lst)
    cats = sorted(by_cat)
    rng.shuffle(cats)
    out: list[Sample] = []
    while len(out) < n and any(by_cat.values()):
        for c in cats:
            if by_cat[c] and len(out) < n:
                out.append(by_cat[c].pop(0))
    return out


def read_ids(path: str | Path) -> list[str]:
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_reference_pngs(paths: list[str], evaluation_samples: list[Sample],
                        max_side: int = 1200) -> list[bytes]:
    """Load only other papers' figures for B0+ref."""
    evaluation_paths = {Path(sample.gt_image).resolve() for sample in evaluation_samples if sample.gt_image}
    reference_paths = [Path(path).resolve() for path in paths]
    for path in reference_paths:
        if path in evaluation_paths:
            raise ValueError(f"reference is an evaluation author figure: {path}")
    reference_bytes = {path.read_bytes() for path in reference_paths}
    for target in evaluation_paths:
        if target.is_file() and target.read_bytes() in reference_bytes:
            raise ValueError(f"reference copies an evaluation author figure: {target}")

    outputs = []
    for path in reference_paths:
        with Image.open(path) as image:
            preview = image.convert("RGB")
        preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        with BytesIO() as buf:
            preview.save(buf, format="PNG")
            outputs.append(buf.getvalue())
    return outputs
