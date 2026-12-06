"""Experience library: the only part of the agent that is allowed to change.

Experience is *executable* and applied *after* planning by code, never placed in
a model's context:

    S0 --(templates)--> --(rewrite rules)--> --(assets)--> S, prov

Each entry that creates or modifies an element is recorded in that element's
``prov`` list, which is what makes edits attributable later.

For the A0 baseline the library is empty, so ``apply`` only resets provenance.
The entry types and the application order are fixed here so that later variants
(A1-A5) plug in without touching the rest of the harness.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .scene import Scene

KINDS = ("template", "rule", "asset")


@dataclass
class Entry:
    id: str
    kind: str                     # template | rule | asset
    payload: dict = field(default_factory=dict)
    alpha: float = 1.0            # Beta statistics (credit)
    beta: float = 1.0             # Beta statistics (blame)
    created_at: int = 0           # index of the figure that created it
    retired: bool = False

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)


class ExperienceLibrary:
    def __init__(self, entries: list[Entry] | None = None):
        self.entries: dict[str, Entry] = {e.id: e for e in (entries or [])}

    def active(self, kind: str) -> list[Entry]:
        items = [e for e in self.entries.values() if e.kind == kind and not e.retired]
        return sorted(items, key=lambda e: (-e.mean, e.id))

    def __len__(self) -> int:
        return sum(1 for e in self.entries.values() if not e.retired)

    # ---- application (deterministic; order is part of the fixed harness) ----
    def apply(self, plan: Scene) -> Scene:
        s = plan.copy()
        for e in s.el.values():
            e.prov = []
        self._apply_templates(s)
        self._apply_rules(s)
        self._apply_assets(s)
        s.meta["library_size"] = len(self)
        return s

    def _apply_templates(self, s: Scene) -> None:
        for _entry in self.active("template"):
            pass  # A0: no templates. Later: match containers, set layout, record prov.

    def _apply_rules(self, s: Scene) -> None:
        for _entry in self.active("rule"):
            pass  # A0: no rules. Later: match condition, apply edit op, record prov.

    def _apply_assets(self, s: Scene) -> None:
        for _entry in self.active("asset"):
            pass  # A0: no assets. Later: fill raster slots by retrieval, record prov.

    # ---- persistence ----------------------------------------------------------
    def save(self, path: str | Path) -> None:
        data = [asdict(self.entries[k]) for k in sorted(self.entries)]
        Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "ExperienceLibrary":
        p = Path(path)
        if not p.exists():
            return cls()
        return cls([Entry(**d) for d in json.loads(p.read_text())])


class StaticLearner:
    """A0: observes every figure but never updates the library."""

    name = "A0-static"

    def update(self, library: ExperienceLibrary, record: dict) -> dict:
        return {"updated": False}
