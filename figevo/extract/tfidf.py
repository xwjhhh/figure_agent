"""Tiny deterministic TF-IDF used to pick the style of the most similar training
paper. No external dependencies."""

from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("""the and for with that this from are was were our its their which into
using use used based can also each than then these those such have has had not but
all any one two more most other over under between within while where when what how
both only very may might will would should could via per new two three model method
methods approach paper figure fig propose proposed show shows results""".split())


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z][a-z\-]{2,}", text.lower()) if t not in STOP]


def fit_idf(docs: list[str]) -> dict[str, float]:
    df = Counter()
    for d in docs:
        df.update(set(tokens(d)))
    n = len(docs)
    return {t: round(math.log((n + 1) / (c + 1)) + 1.0, 5) for t, c in sorted(df.items())}


def vector(text: str, idf: dict[str, float], top: int = 300) -> dict[str, float]:
    tf = Counter(t for t in tokens(text) if t in idf)
    w = {t: c * idf[t] for t, c in tf.items()}
    best = sorted(w.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    norm = math.sqrt(sum(v * v for _, v in best)) or 1.0
    return {t: round(v / norm, 6) for t, v in best}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(t, 0.0) for t, v in a.items())
