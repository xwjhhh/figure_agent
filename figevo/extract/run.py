"""Per-paper extraction for B1, cached under <out>/papers/<id>/.

For one human figure:
  inventory (vision model, cached) -> palette (deterministic) -> role colors
  -> shape verification against all built-in shapes (deterministic) -> record.json
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from ..data import Sample
from ..llm import LLMClient
from ..shapes import BUILTIN, ShapeDef
from .colors import assign_roles, element_palette, extract_palette, role_swatches
from .inventory import STYLE_FORM, run_inventory
from .verify import verify_shape


@dataclass
class ExtractConfig:
    palette_k: int = 6
    palette_seed: int = 0
    palette_merge_de: float = 12.0  # element colors closer than this are one palette color
    min_iou: float = 0.85          # absolute fit a new shape must reach (median IoU)
    min_score: float = 2.2         # median of IoU + boundary F + strip IoU (max 3)
    margin: float = 0.02           # a new shape must beat every built-in by this much
    same_shape: float = 0.92       # silhouette similarity for merging shapes across papers
    style_merge_de: float = 15.0   # palettes closer than this (Delta E) are the same style


def _jsonl(path: Path):
    def write(rec: dict) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return write


def extract_paper(sample: Sample, client: LLMClient | None, out_dir: Path,
                  ecfg: ExtractConfig) -> dict:
    pdir = out_dir / "papers" / sample.id
    pdir.mkdir(parents=True, exist_ok=True)
    rec_path = pdir / "record.json"
    # only the vision model's inventory is cached; everything after it is
    # deterministic and cheap, so it is recomputed (changed thresholds take effect)
    rec: dict = {"id": sample.id, "category": sample.category, "gt_image": sample.gt_image}
    if not sample.gt_image or not Path(sample.gt_image).exists():
        rec["status"] = "no_image"
        rec_path.write_text(json.dumps(rec, indent=1))
        return rec
    img = Image.open(sample.gt_image).convert("RGB")

    inv_path = pdir / "inventory.json"
    if inv_path.exists():
        inv_res = json.loads(inv_path.read_text(encoding="utf-8"))
    else:
        if client is None:
            raise RuntimeError(f"{sample.id}: no cached inventory and no vision model given")
        inv_res = run_inventory(client, img, sample.caption, log=_jsonl(pdir / "inventory_log.jsonl"))
        inv_path.write_text(json.dumps(inv_res, indent=1, ensure_ascii=False))
    rec["inventory_usage"] = inv_res.get("usage", {})
    if not inv_res.get("ok"):
        rec["status"] = "inventory_failed"
        rec_path.write_text(json.dumps(rec, indent=1))
        return rec
    inv = inv_res["inventory"]

    # palette and role colors (deterministic)
    # main colors come from the elements' most saturated pixels; the pixel-level
    # clustering is kept for inspection only
    els = inv["elements"]
    pal, clusters, meas = element_palette(img, els, ecfg.palette_merge_de, ecfg.palette_k, ecfg.palette_seed)
    roles = assign_roles(pal, [(e["role"], c) for e, c in zip(els, clusters)])
    rec["palette"] = {**pal, "roles": roles, "swatches": role_swatches(els, meas),
                      "emphasis": roles.get("ours")}
    rec["pixel_palette"] = extract_palette(img, ecfg.palette_k, ecfg.palette_seed)
    rec["style"] = {k: inv["style"].get(k, v[0]) for k, v in STYLE_FORM.items()}

    # shapes: proposed shape vs every built-in on the same crops (deterministic)
    builtins = {n: ShapeDef.from_dict(n, d) for n, d in BUILTIN.items()}
    resolved: dict[str, str | None] = {}
    shapes_out = []
    for sh in inv["shapes"]:
        sd = ShapeDef.from_dict(sh["name"], sh)
        prop = verify_shape(sd, img, sh["examples"])
        best_name, best = None, {"median_total": 0.0}
        for n, bd in builtins.items():
            r = verify_shape(bd, img, sh["examples"])
            if r["median_total"] > best["median_total"]:
                best_name, best = n, r
        if (prop["median"] >= ecfg.min_iou and prop["median_total"] >= ecfg.min_score
                and prop["median_total"] >= best["median_total"] + ecfg.margin):
            decision, target = "new", f"cand:{sample.id}:{sh['name']}"
        elif best["median_total"] >= ecfg.min_score:
            decision, target = "builtin", f"builtin:{best_name}"
        else:
            decision, target = "rejected", None
        resolved[sh["name"]] = target
        shapes_out.append({"name": sh["name"], "def": sd.to_dict(), "decision": decision,
                           "resolved": target, "examples": sh["examples"],
                           "score": prop, "best_builtin": {"name": best_name, **best}})
    rec["shapes"] = shapes_out
    rec["elements"] = [{"type": e["type"], "role": e["role"], "bbox": e["bbox"],
                        "shape": (e["shape"] if e["shape"].startswith("builtin:")
                                  else resolved.get(e["shape"])),
                        "color_cluster": c, "colors": m}
                       for e, c, m in zip(els, clusters, meas)]
    rec["unsupported"] = inv.get("unsupported", [])
    rec["status"] = "ok"
    rec["config"] = asdict(ecfg)
    rec_path.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec
