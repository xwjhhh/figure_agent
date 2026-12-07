"""B2 (M3): per-sample gate with iterative improvement.

    S = Φ(S0)                           first shot (what B0/B1 evaluate)
    repeat up to R rounds:
        critics review render(S)        diagnoses with element / edge ids
        stop if the gate passes
        editor proposes ops, grouped by the diagnosis they address
        for each group: apply to a copy, render, and ask the issuing critic whether its
                        diagnosis is gone (majority of votes); keep the group only if so
    -> final S and the list of accepted edits

An accepted edit records, for every attribute it touched, the value and provenance
*before* the edit, so B3 can tell which library entries produced what was fixed.
Edited attributes get provenance "edit:<n>" (not a library entry).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..config import Config
from ..imagegen import ImageCache, ImageGen, materialize
from ..ops import OPS, OpError, apply_op, describe, snapshot_attr
from ..realize import realize
from ..render import to_png
from ..scene import Scene
from ..textfit import FontBook
from .critic import Critic, gate
from .editor import propose


@dataclass
class GateConfig:
    rounds: int = 3              # editing rounds after the first review
    max_diagnoses: int = 6       # per round, most severe first
    editor_turns: int = 6


def render(scene: Scene, fonts: FontBook, cfg: Config, gen: ImageGen | None = None,
           cache: ImageCache | None = None):
    s = scene.copy()
    materialize(s, gen, cache)
    rz = realize(s, fonts, cfg)
    return rz, to_png(rz, fonts, cfg), to_png(rz, fonts, cfg, annotate_ids=True)


def _touches(op: dict) -> list[tuple[str, str, str]]:
    name = op.get("op")
    if name not in OPS or name == "add":
        return []
    kind, attr, _ = OPS[name]
    t = op.get("target", "")
    if name == "merge":
        return [("element", t, "geo"), ("element", t, "label")] + [("element", o, "geo") for o in op.get("others", [])]
    return [(kind, t, attr)]


def refine(sample, scene0: Scene, library, critics: list[Critic], editor, fonts: FontBook, cfg: Config,
           gcfg: GateConfig, reference_png: bytes | None = None, gen: ImageGen | None = None,
           cache: ImageCache | None = None, out_dir: Path | None = None) -> dict:
    by_name = {c.name: c for c in critics}
    S = scene0.copy()
    rounds, edits = [], []
    passed = False

    def log_to(name):
        if out_dir is None:
            return None

        def w(rec):
            with (out_dir / name).open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return w

    first_reviews = None
    for r in range(gcfg.rounds + 1):
        rz, png, png_ids = render(S, fonts, cfg, gen, cache)
        desc = describe(rz.scene)
        reviews = [c.review(sample, png_ids, desc, reference_png, log_to("critic_log.jsonl")) for c in critics]
        if first_reviews is None:
            first_reviews = reviews
        passed = gate(reviews)
        rec = {"round": r, "pass": passed, "scores": {x["critic"]: x["score"] for x in reviews},
               "n_diagnoses": sum(len(x["diagnoses"]) for x in reviews), "accepted": [], "rejected": []}
        rounds.append(rec)
        if out_dir is not None:
            (out_dir / f"round{r}.png").write_bytes(png)
        if passed or r == gcfg.rounds:
            break
        order = {"critical": 0, "major": 1, "minor": 2}
        diags = sorted((d for x in reviews for d in x["diagnoses"]),
                       key=lambda d: (order[d["severity"]], d["id"]))[: gcfg.max_diagnoses]
        if not diags:
            break
        prop = propose(editor, sample, png_ids, desc, diags, library, gcfg.editor_turns,
                       log_to("editor_log.jsonl"))
        if not prop["ops"]:
            rec["stop"] = "no_ops"
            break
        for d in diags:
            group = [op for op in prop["ops"] if d["id"] in op.get("addresses", [])]
            group = [op for op in group if not op.get("_used")]
            if not group:
                continue
            T = S.copy()
            before, touched = {}, []
            try:
                for op in group:
                    for k, tid, attr in _touches(op):
                        before.setdefault(f"{k}:{tid}:{attr}", snapshot_attr(T, k, tid, attr))
                    touched += apply_op(T, {k: v for k, v in op.items() if k != "addresses"}, library)
            except OpError as exc:
                rec["rejected"].append({"diagnosis": d["id"], "reason": f"invalid: {exc}"})
                continue
            rzT, _, idsT = render(T, fonts, cfg, gen, cache)
            if by_name[d["critic"]].recheck(sample, idsT, describe(rzT.scene), d, reference_png):
                rec["rejected"].append({"diagnosis": d["id"], "reason": "still present"})
                continue
            n = len(edits) + 1
            for k, tid, attr in touched:
                if k == "edge":
                    x = next((x for x in T.edges if x.id == tid), None)
                    if x is not None:
                        x.prov["edge"] = [f"edit:{n}"]
                elif tid in T.el:
                    T.el[tid].prov[attr] = [f"edit:{n}"]
            for op in group:
                op["_used"] = True
            edits.append({"n": n, "round": r, "diagnosis": {k: v for k, v in d.items()},
                          "ops": [{k: v for k, v in op.items() if not k.startswith("_")} for op in group],
                          "touched": [list(t) for t in touched], "before": before})
            rec["accepted"].append(d["id"])
            S = T
    final = render(S, fonts, cfg, gen, cache)
    if out_dir is not None:
        (out_dir / "final.png").write_bytes(final[1])
        (out_dir / "final_scene.json").write_text(json.dumps(S.to_dict(), indent=1, ensure_ascii=False))
        (out_dir / "edits.json").write_text(json.dumps(edits, indent=1, ensure_ascii=False))
    return {"scene": S, "edits": edits, "rounds": rounds, "passed": passed,
            "first_reviews": first_reviews, "final_png": final[1]}
