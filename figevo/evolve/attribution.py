"""Structural attribution of accepted edits to library entries (B3).

For an accepted edit e (which fixed diagnosis d):

    candidates  library entries in the provenance of the attributes e touched,
                read *before* the edit (no model involved)
    none        the problem was not caused by experience -> induction pool only
    one         that entry is blamed directly
    several     counterfactual replay: for candidates in order of lowest mean first
                (at most b), rebuild the first-shot figure from the cached plan S0
                with that entry removed, render deterministically, and ask the critic
                that issued d whether d is still present (majority of votes).
                Entries whose removal makes d disappear are blamed.
"""

from __future__ import annotations

from ..ops import describe


def candidates(edit: dict, library) -> list[str]:
    ids = set()
    for snap in edit["before"].values():
        for p in snap.get("prov", []):
            base = p.split("#", 1)[0]
            if base in library.entries:
                ids.add(base)
    return sorted(ids)


def attribute(edit: dict, library, plan, ctx: dict, sample, critic, render_fn,
              reference_png: bytes | None = None, max_replay: int = 3) -> dict:
    cands = candidates(edit, library)
    out = {"edit": edit["n"], "candidates": cands, "blamed": [], "replays": []}
    if not cands:
        out["method"] = "none"
        return out
    if len(cands) == 1:
        out["method"] = "direct"
        out["blamed"] = cands
        return out
    out["method"] = "replay"
    order = sorted(cands, key=lambda c: (library.entries[c].mean, c))[:max_replay]
    for c in order:
        scene = library.without(c).apply(plan, ctx)
        rz, _, ids_png = render_fn(scene)
        present = critic.recheck(sample, ids_png, describe(rz.scene), edit["diagnosis"], reference_png)
        out["replays"].append({"removed": c, "present": present})
        if not present:
            out["blamed"].append(c)
    return out
