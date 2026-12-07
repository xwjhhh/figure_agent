"""Cross-sample learning from attributed edits (B3 / M2).

After each training paper:

credit      every library entry that changed the first-shot figure (provenance) is
            "used"; blamed entries get beta += 1, used and not blamed get alpha += 1
            (Beta statistics: mean = alpha / (alpha + beta))
induction   every accepted edit made of inducible ops becomes an item: the op's
            content-free signature plus the target's features in the plan
            (element: type / role / concept; edge: label concept / roles). Items that
            corrected a blamed entry are correction pairs.
            Candidate rules = (feature pattern, signature) seen in >= k papers.
            Each candidate is validated by deterministic replay on all seen plans:
            precision = firings that match an edit made on that paper / all firings.
            Admitted if coverage >= k papers and precision >= min_precision; the most
            general pattern that passes wins.
retirement  an entry with enough observations whose upper confidence bound on the
            mean is below ``retire_upper`` is retired (kept in the file, inactive)
snapshots   the library after every paper (for rollback by the training script)
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import asdict, dataclass

from ..library import Entry, ExperienceLibrary, _tuplify
from ..ops import INDUCIBLE, edge_features, element_features, signature
from ..scene import Scene

ELEMENT_KEYS = ("type", "role", "concept")
EDGE_KEYS = ("label_concept", "src_role", "dst_role")


@dataclass
class LearnConfig:
    k_rule: int = 2              # papers needed before a rule is considered
    min_precision: float = 0.6   # replay precision needed to admit a rule
    max_replay: int = 3          # counterfactual replays per edit (b)
    retire_upper: float = 0.4    # retire when the upper bound on the mean falls below
    retire_min_obs: int = 3      # ... after at least this many observations
    z: float = 1.0               # width of the upper bound


def _patterns(kind: str, feats: dict) -> list[dict]:
    keys = ELEMENT_KEYS if kind == "element" else EDGE_KEYS
    out = []
    for n in range(1, len(keys) + 1):
        for combo in itertools.combinations(keys, n):
            pat = {k: feats[k] for k in combo}
            if any(v in ("other", "none", "") for v in pat.values()):
                continue          # "no concept" is not a property a rule should key on
            out.append(pat)
    return out


class Learner:
    def __init__(self, library: ExperienceLibrary, cfg: LearnConfig | None = None):
        self.lib = library
        self.cfg = cfg or LearnConfig()
        self.pool: list[dict] = []
        self.plans: dict[str, dict] = {}          # paper -> {"plan": scene dict, "ctx": ctx}
        self.edit_sigs: dict[str, set] = {}       # paper -> {(kind, target, sig)}
        self.step = 0

    # ---------------------------------------------------------------------------
    def observe(self, paper: str, plan: Scene, ctx: dict, first: Scene, edits: list[dict],
                attributions: list[dict]) -> dict:
        self.step += 1
        self.plans[paper] = {"plan": plan.to_dict(), "ctx": ctx}
        used = self.lib.used_entries(first)
        blamed = sorted({b for a in attributions for b in a["blamed"]})
        # an entry that a learned correction rule had to override was wrong again,
        # even though the editor no longer had to fix it
        corrected = sorted({o["entry"] for o in first.meta.get("overridden", [])
                            if o["entry"] in self.lib.entries and
                            o["entry"] in self.lib.entries[o["by"]].payload.get("corrects", [])})
        for b in sorted(set(blamed) | set(corrected)):
            self.lib.entries[b].beta += 1
        for u in used:
            if u not in blamed:
                self.lib.entries[u].alpha += 1
        sigs = self.edit_sigs.setdefault(paper, set())
        for ed, att in zip(edits, attributions):
            for op in ed["ops"]:
                if op["op"] not in INDUCIBLE:
                    continue
                sig = signature(op)
                if op["op"] == "set_edge_style":
                    x = next((x for x in plan.edges if x.id == op["target"]), None)
                    if x is None:
                        continue
                    kind, feats = "edge", edge_features(plan, x)
                else:
                    e = plan.el.get(op["target"])
                    if e is None:
                        continue
                    kind, feats = "element", element_features(plan, e)
                sigs.add((kind, op["target"], sig))
                self.pool.append({"paper": paper, "kind": kind, "target": op["target"], "feats": feats,
                                  "sig": list(sig), "corrects": att["blamed"],
                                  "diagnosis": ed["diagnosis"].get("category")})
        admitted = self.induce()
        retired = self.retire()
        return {"step": self.step, "used": used, "blamed": blamed, "corrected_by_rules": corrected,
                "admitted_rules": admitted,
                "retired": retired, "pool": len(self.pool)}

    # ---------------------------------------------------------------------------
    def _existing(self) -> set:
        return {(json.dumps(r.payload["when"], sort_keys=True), json.dumps(r.payload["do"]))
                for r in self.lib.entries.values() if r.kind == "rule"}

    def replay_precision(self, rule: Entry) -> dict:
        lib = ExperienceLibrary(list(self.lib.entries.values()) + [rule], self.lib.meta)
        tp = fp = 0
        covered = set()
        sig = tuple(_tuplify(rule.payload["do"]))
        kind = rule.payload["when"]["target"]
        for paper, rec in sorted(self.plans.items()):
            s = lib.apply(Scene.from_dict(rec["plan"]), rec["ctx"])
            fired = [x.id for x in s.edges if rule.id in x.prov.get("edge", [])] if kind == "edge" else \
                [e.id for e in s.el.values() if any(rule.id in v for v in e.prov.values())]
            for t in sorted(fired):
                if (kind, t, sig) in self.edit_sigs.get(paper, set()):
                    tp += 1
                    covered.add(paper)
                else:
                    fp += 1
        n = tp + fp
        return {"tp": tp, "fp": fp, "precision": round(tp / n, 4) if n else 0.0, "coverage": len(covered)}

    def induce(self) -> list[str]:
        groups: dict[tuple, set] = {}
        for it in self.pool:
            for pat in _patterns(it["kind"], it["feats"]):
                key = (it["kind"], json.dumps(pat, sort_keys=True), json.dumps(it["sig"]))
                groups.setdefault(key, set()).add(it["paper"])
        existing = self._existing()
        done_sigs: set = set()
        admitted = []
        # most general first (fewest keys), then most support
        for (kind, pat, sig), papers in sorted(groups.items(),
                                               key=lambda kv: (len(json.loads(kv[0][1])), -len(kv[1]), kv[0])):
            if len(papers) < self.cfg.k_rule or (kind, sig) in done_sigs:
                continue
            when = {"target": kind, **json.loads(pat)}
            if (json.dumps(when, sort_keys=True), sig) in existing:
                done_sigs.add((kind, sig))
                continue
            rid = f"rul_{sum(1 for e in self.lib.entries.values() if e.kind == 'rule') + 1:03d}"
            cand = Entry(rid, "rule", {"when": when, "do": json.loads(sig), "sources": sorted(papers)},
                         created_at=self.step)
            val = self.replay_precision(cand)
            if val["coverage"] >= self.cfg.k_rule and val["precision"] >= self.cfg.min_precision:
                corrects = sorted({c for it in self.pool if json.dumps(it["sig"]) == sig for c in it["corrects"]})
                cand.payload.update({"precision": val["precision"], "replay": val, "corrects": corrects})
                self.lib.entries[rid] = cand
                admitted.append(rid)
                done_sigs.add((kind, sig))
                existing.add((json.dumps(when, sort_keys=True), sig))
        return admitted

    def retire(self) -> list[str]:
        out = []
        for e in sorted(self.lib.entries.values(), key=lambda e: e.id):
            if e.retired:
                continue
            n = e.alpha + e.beta - 2
            if n < self.cfg.retire_min_obs:
                continue
            m = e.mean
            upper = m + self.cfg.z * math.sqrt(m * (1 - m) / (e.alpha + e.beta + 1))
            if upper < self.cfg.retire_upper:
                e.retired = True
                e.payload["retired_at"] = self.step
                out.append(e.id)
        return out

    def state(self) -> dict:
        return {"step": self.step, "pool": self.pool, "plans": self.plans,
                "edit_sigs": {p: sorted([list(x[:2]) + [list(x[2])] for x in v]) for p, v in self.edit_sigs.items()},
                "config": asdict(self.cfg)}

    def load_state(self, st: dict) -> None:
        self.step = st["step"]
        self.pool = st["pool"]
        self.plans = st["plans"]
        self.edit_sigs = {p: {(k, t, tuple(_tuplify(s))) for k, t, s in v} for p, v in st["edit_sigs"].items()}
