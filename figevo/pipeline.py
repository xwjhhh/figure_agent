"""One figure, end to end, with caching for exact replay.

    plan (cached) -> library.apply -> realize -> first-shot output + checks

Everything after planning is deterministic, so re-running a sample with the same
cached plan and the same library reproduces the first-shot figure byte for byte.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from threading import Event

from .checks import run_checks
from .config import Config
from .data import Sample
from .imagegen import ImageCache, ImageGen, materialize
from .library import ExperienceLibrary
from .llm import LLMClient
from .planner import PLANNER_PROMPT_SHA, plan_figure
from .realize import realize
from .render import to_png, to_svg
from .scene import Scene
from .textfit import FontBook


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def _jsonl(path: Path):
    def write(rec: dict) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return write


def canvas_for(sample: Sample, cfg: Config) -> dict:
    if sample.aspect:
        return {"w": float(cfg.canvas_w), "h": float(round(cfg.canvas_w / sample.aspect))}
    return {"w": float(cfg.canvas_w), "h": float(cfg.canvas_h)}


def emit(rz, fonts: FontBook, cfg: Config, outdir: Path, stem: str) -> dict:
    svg = to_svg(rz, fonts, cfg).encode("utf-8")
    png = to_png(rz, fonts, cfg)
    png_tag = to_png(rz, fonts, cfg, annotate_ids=True)
    (outdir / f"{stem}.svg").write_bytes(svg)
    (outdir / f"{stem}.png").write_bytes(png)
    (outdir / f"{stem}_ids.png").write_bytes(png_tag)
    (outdir / f"{stem}_scene.json").write_text(
        json.dumps(rz.scene.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")
    return {"svg_sha": _sha(svg), "png_sha": _sha(png)}


def plan_key(sample: Sample, cfg: Config, planner: LLMClient,
             reference_pngs: list[bytes] | None = None) -> dict:
    return {
        "prompt_sha": PLANNER_PROMPT_SHA,
        "model": planner.model,
        "reference_hashes": [_sha(png) for png in reference_pngs or []],
        "input_sha": _sha(json.dumps([sample.method[:cfg.method_max_chars], sample.caption,
                                      canvas_for(sample, cfg)], ensure_ascii=False).encode("utf-8")),
    }


def summarize_planner_colors(records: list[dict]) -> dict:
    stats = [record["plan"]["colors"] for record in records if record.get("status") == "ok"]
    explicit = sum(stat["explicit"] for stat in stats)
    total = sum(stat["total"] for stat in stats)
    return {"explicit": explicit, "total": total, "fraction": explicit / total if total else None}


def run_sample(sample: Sample, cfg: Config, planner: LLMClient,
               library: ExperienceLibrary, out_root: Path, index: int = 0, *,
               planner_reference_pngs: list[bytes] | None = None,
               cancel: Event | None = None, plan_dir: Path | None = None,
               imagegen: ImageGen | None = None, image_cache: ImageCache | None = None) -> dict:
    rec = first_shot(sample, cfg, planner, library, out_root, index,
                     planner_reference_pngs=planner_reference_pngs, cancel=cancel, plan_dir=plan_dir,
                     imagegen=imagegen, image_cache=image_cache)["record"]
    return rec


def first_shot(sample: Sample, cfg: Config, planner: LLMClient,
               library: ExperienceLibrary, out_root: Path, index: int = 0, *,
               planner_reference_pngs: list[bytes] | None = None,
               cancel: Event | None = None, plan_dir: Path | None = None,
               imagegen: ImageGen | None = None, image_cache: ImageCache | None = None) -> dict:
    """Plan (cached) -> experience -> first-shot figure.

    Returns {"record", "plan", "scene", "realized"}; "scene" is the scene after the
    library was applied (with provenance), before any editing.
    """
    t0 = time.time()
    fonts = FontBook(cfg.font_regular, cfg.font_bold)
    sdir = out_root / "samples" / sample.id
    sdir.mkdir(parents=True, exist_ok=True)
    canvas = canvas_for(sample, cfg)
    target_aspect = canvas["w"] / canvas["h"]
    rec: dict = {"id": sample.id, "index": index, "category": sample.category,
                 "library_size": len(library)}
    result = {"record": rec, "plan": None, "scene": None, "realized": None}

    def save_record(status: str) -> dict:
        rec.update(status=status, seconds=round(time.time() - t0, 1))
        (sdir / "record.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        return result

    def interrupted() -> bool:
        return cancel is not None and cancel.is_set()

    # 1. plan (cached => replayable) -------------------------------------------
    # plans can live in a shared cache so that every condition reuses the same S0
    pdir = (Path(plan_dir) / sample.id) if plan_dir else sdir
    pdir.mkdir(parents=True, exist_ok=True)
    plan_path = pdir / "plan.json"
    key = plan_key(sample, cfg, planner, planner_reference_pngs)
    cached = None
    mismatch = []
    if cfg.reuse_plan and plan_path.exists():
        cached = json.loads(plan_path.read_text(encoding="utf-8"))
        mismatch = [name for name, value in key.items() if cached.get("info", {}).get(name) != value]
    if cached is not None and not mismatch:
        plan = Scene.from_dict(cached["scene"])
        rec["plan"] = {**cached["info"], "from_cache": True}
    else:
        info = plan_figure(planner, sample.method, sample.caption, canvas, cfg, fonts,
                           log=_jsonl(pdir / "planner_log.jsonl"),
                           reference_pngs=planner_reference_pngs, cancel=cancel)
        plan = info["scene"]
        meta = {**{k: v for k, v in info.items() if k != "scene"}, **key}
        rec["plan"] = {**meta, "from_cache": False}
        if mismatch:
            rec["plan"]["cache_mismatch"] = mismatch
        if plan is not None:
            plan_path.write_text(json.dumps({"scene": plan.to_dict(), "info": meta},
                                            indent=1, ensure_ascii=False), encoding="utf-8")
        if info["stop"] == "interrupted" or interrupted():
            return save_record("interrupted")
        if plan is None:
            return save_record("plan_failed")

    if interrupted():
        return save_record("interrupted")

    rec["plan"]["colors"] = {
        "explicit": sum(any(e.style.get(key) for key in ("fill", "stroke", "text_color"))
                        for e in plan.el.values()),
        "total": len(plan.el),
    }

    # 2. apply experience (deterministic, after planning) -----------------------
    scene = library.apply(plan, {"id": sample.id, "category": sample.category,
                                 "method": sample.method})
    rec["applied"] = scene.meta.get("applied", {})
    rec["used_entries"] = library.used_entries(scene)

    # 3. first-shot realization (this is what gets evaluated) -------------------
    shown = scene.copy()
    missing = materialize(shown, imagegen, image_cache)
    if missing:
        rec["raster_unavailable"] = missing
    rz = realize(shown, fonts, cfg)
    rec["first"] = {**emit(rz, fonts, cfg, sdir, "first"),
                    "checks": run_checks(rz, target_aspect),
                    "hygiene_actions": len(rz.hygiene_actions)}
    result.update(plan=plan, scene=scene, realized=rz)
    return save_record("ok")
