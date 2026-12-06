"""Cross-paper aggregation: per-paper records -> an experience library.

* styles       one per paper (palette + style form); a style whose palette is within
               ``style_merge_de`` of an existing one with the same form is merged into
               it (its paper is added to the sources) instead of being stored again.
               All distinct styles are kept.
* shapes       accepted new shapes are merged across papers by silhouette similarity
               and admitted once seen in at least ``k`` papers.
* conventions  (type, role) -> shape, counted once per paper, admitted at support k.
"""

from __future__ import annotations

from collections import Counter

from ..library import Entry, ExperienceLibrary
from ..shapes import BUILTIN, ShapeDef, shape_similarity
from . import tfidf
from .colors import palette_distance
from .run import ExtractConfig

CONV_TYPES = ("module", "data", "op")


def build_library(records: list[dict], texts: dict[str, str], k: int,
                  ecfg: ExtractConfig) -> tuple[ExperienceLibrary, dict]:
    ok = [r for r in records if r.get("status") == "ok"]
    entries: list[Entry] = []
    report: dict = {"papers": [r["id"] for r in ok],
                    "skipped": {r["id"]: r.get("status") for r in records if r.get("status") != "ok"}}

    # ---- styles --------------------------------------------------------------
    styles: list[dict] = []
    for r in ok:
        pal, form = r["palette"], r["style"]
        hit = None
        for st in styles:
            if st["params"] == form and palette_distance(st["palette"], pal) < ecfg.style_merge_de:
                hit = st
                break
        if hit:
            hit["sources"].append(r["id"])
            if r.get("category") and r["category"] not in hit["categories"]:
                hit["categories"].append(r["category"])
        else:
            styles.append({"palette": pal, "params": form, "sources": [r["id"]],
                           "categories": [r["category"]] if r.get("category") else []})
    for i, st in enumerate(styles):
        entries.append(Entry(id=f"sty_{i + 1:03d}", kind="style", payload=st))
    report["styles"] = {"distinct": len(styles), "merged": len(ok) - len(styles)}

    # ---- shapes --------------------------------------------------------------
    builtin_defs = {n: ShapeDef.from_dict(n, d) for n, d in BUILTIN.items()}
    learned: list[dict] = []       # {"id", "def", "sources"}
    cand_to_id: dict[str, str] = {}
    for r in ok:
        for sh in r["shapes"]:
            if sh["decision"] != "new":
                continue
            sd = ShapeDef.from_dict(sh["name"], sh["def"])
            cid = sh["resolved"]
            match = None
            for n, bd in builtin_defs.items():
                if shape_similarity(sd, bd) >= ecfg.same_shape:
                    match = f"builtin:{n}"
                    break
            if match is None:
                for ls in learned:
                    if shape_similarity(sd, ShapeDef.from_dict(ls["id"], ls["def"])) >= ecfg.same_shape:
                        match = ls["id"]
                        if r["id"] not in ls["sources"]:
                            ls["sources"].append(r["id"])
                        break
            if match is None:
                match = f"shp_{len(learned) + 1:03d}"
                learned.append({"id": match, "def": sh["def"], "sources": [r["id"]],
                                "score": sh["score"]["median_total"]})
            cand_to_id[cid] = match
    admitted_shapes = {ls["id"] for ls in learned if len(ls["sources"]) >= k}
    for ls in learned:
        if ls["id"] in admitted_shapes:
            entries.append(Entry(id=ls["id"], kind="shape",
                                 payload={"def": ls["def"], "sources": ls["sources"],
                                          "score": ls["score"]}))
    report["shapes"] = {"candidates": len(learned), "admitted": sorted(admitted_shapes),
                        "pending": {ls["id"]: len(ls["sources"]) for ls in learned
                                    if ls["id"] not in admitted_shapes}}

    # ---- conventions -----------------------------------------------------------
    exact: dict[tuple, set] = {}
    by_type: dict[tuple, set] = {}
    for r in ok:
        for el in r["elements"]:
            sid = el.get("shape")
            if not sid or el["type"] not in CONV_TYPES:
                continue
            sid = cand_to_id.get(sid, sid)
            if not (sid.startswith("builtin:") or sid in admitted_shapes):
                continue
            exact.setdefault((el["type"], el["role"], sid), set()).add(r["id"])
            by_type.setdefault((el["type"], "*", sid), set()).add(r["id"])
    convs = []
    for table in (exact, by_type):
        best: dict[tuple, tuple] = {}
        # highest support wins; ties go to the alphabetically first shape id
        for (t, role, sid), src in sorted(table.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(src) >= k and (t, role) not in best:
                best[(t, role)] = (len(src), sid, sorted(src))
        for (t, role), (sup, sid, src) in sorted(best.items()):
            convs.append(Entry(id=f"conv_{t}_{role.replace('*', 'any')}", kind="convention",
                               payload={"type": t, "role": role, "shape": sid,
                                        "support": sup, "sources": src}))
    entries += convs
    report["conventions"] = [(c.payload["type"], c.payload["role"], c.payload["shape"],
                              c.payload["support"]) for c in convs]

    # ---- metadata for style selection and analysis ----------------------------
    docs = {r["id"]: texts.get(r["id"], "") for r in ok}
    idf = tfidf.fit_idf([d for d in docs.values() if d]) if any(docs.values()) else {}
    meta = {
        "built_from": [r["id"] for r in ok], "k": k, "style_policy": "nearest",
        "idf": idf,
        "paper_vectors": {pid: tfidf.vector(t, idf) for pid, t in docs.items() if t},
        "categories": {r["id"]: r.get("category", "") for r in ok},
        "unsupported": dict(Counter(u.strip().lower() for r in ok for u in r.get("unsupported", []))
                            .most_common()),
        "builtin_support": dict(Counter(el["shape"] for r in ok for el in r["elements"]
                                        if (el.get("shape") or "").startswith("builtin:"))),
    }
    report["unsupported_top"] = list(meta["unsupported"].items())[:15]
    return ExperienceLibrary(entries, meta), report
