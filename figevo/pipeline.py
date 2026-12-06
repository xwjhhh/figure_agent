"""One figure, end to end, with caching for exact replay.

    plan (cached) -> library.apply -> realize -> first-shot output + checks
                  -> editor loop -> final output + checks -> learner.update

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
from .editor import run_editor
from .library import ExperienceLibrary
from .llm import LLMClient
from .planner import plan_figure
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


def run_sample(sample: Sample, cfg: Config, planner: LLMClient, editor: LLMClient | None,
               library: ExperienceLibrary, out_root: Path, reference_pngs=None,
               learner=None, index: int = 0, *, planner_reference_pngs: list[bytes] | None = None,
               cancel: Event | None = None) -> dict:
    t0 = time.time()
    fonts = FontBook(cfg.font_regular, cfg.font_bold)
    sdir = out_root / "samples" / sample.id
    sdir.mkdir(parents=True, exist_ok=True)
    canvas = canvas_for(sample, cfg)
    target_aspect = canvas["w"] / canvas["h"]
    rec: dict = {"id": sample.id, "index": index, "category": sample.category,
                 "library_size": len(library)}

    def save_record(status: str) -> dict:
        rec.update(status=status, seconds=round(time.time() - t0, 1))
        (sdir / "record.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        return rec

    def interrupted() -> bool:
        return cancel is not None and cancel.is_set()

    # 1. plan (cached => replayable) -------------------------------------------
    plan_path = sdir / "plan.json"
    reference_hashes = [_sha(png) for png in (planner_reference_pngs or [])]
    cached = None
    if cfg.reuse_plan and plan_path.exists():
        cached = json.loads(plan_path.read_text(encoding="utf-8"))
    if cached is not None and cached["info"].get("reference_hashes", []) == reference_hashes:
        plan = Scene.from_dict(cached["scene"])
        rec["plan"] = {**cached["info"], "from_cache": True}
    else:
        info = plan_figure(planner, sample.method, sample.caption, canvas, cfg, fonts,
                           log=_jsonl(sdir / "planner_log.jsonl"),
                           reference_pngs=planner_reference_pngs, cancel=cancel)
        plan = info["scene"]
        meta = {k: v for k, v in info.items() if k != "scene"}
        meta["model"] = getattr(planner, "model", "?")
        if reference_hashes:
            meta["reference_hashes"] = reference_hashes
        rec["plan"] = {**meta, "from_cache": False}
        if plan is not None:
            plan_path.write_text(json.dumps({"scene": plan.to_dict(), "info": meta},
                                            indent=1, ensure_ascii=False), encoding="utf-8")
        if info["stop"] == "interrupted" or interrupted():
            return save_record("interrupted")
        if plan is None:
            return save_record("plan_failed")

    if interrupted():
        return save_record("interrupted")

    # 2. apply experience (deterministic, after planning) -----------------------
    scene = library.apply(plan)

    # 3. first-shot realization (this is what gets evaluated) -------------------
    rz = realize(scene, fonts, cfg)
    rec["first"] = {**emit(rz, fonts, cfg, sdir, "first"),
                    "checks": run_checks(rz, target_aspect),
                    "hygiene_actions": len(rz.hygiene_actions)}

    # 4. editing (records the edits a submitting author would make) -----------
    if interrupted():
        return save_record("interrupted")
    if cfg.run_editor and editor is not None:
        ed = run_editor(editor, rz.scene, sample.method, sample.caption, cfg, fonts,
                        reference_pngs, target_aspect, log=_jsonl(sdir / "editor_log.jsonl"), cancel=cancel)
        (sdir / "edits.json").write_text(json.dumps(ed["edits"], indent=1, ensure_ascii=False), encoding="utf-8")
        cats: dict[str, int] = {}
        for e in ed["edits"]:
            cats[e["category"]] = cats.get(e["category"], 0) + 1
        rec["edit"] = {"n_edits": len(ed["edits"]), "edit_cost": ed["edit_cost"],
                       "by_category": dict(sorted(cats.items())), "verdict": ed["verdict"],
                       "stop": ed["stop"], "turns": ed["turns"], "usage": ed["usage"],
                       "prompt_sha": ed["prompt_sha"], "model": getattr(editor, "model", "?")}
        if ed["stop"] == "interrupted" or interrupted():
            return save_record("interrupted")
        rz_final = realize(ed["scene"], fonts, cfg)
        rec["final"] = {**emit(rz_final, fonts, cfg, sdir, "final"),
                        "checks": run_checks(rz_final, target_aspect)}

    # 5. learning hook (A0: no-op) ---------------------------------------------
    if interrupted():
        return save_record("interrupted")
    if learner is not None:
        rec["learner"] = {"name": learner.name, **learner.update(library, rec)}

    return save_record("ok")
