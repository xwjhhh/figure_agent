"""The B3 / B4 training stream: one training paper at a time.

    first shot   plan (shared cache) -> Φ_L -> figure                    (library L)
    gate (B2)    critics compare with the paper's own human figure; editor fixes;
                 only edits the issuing critic confirms are kept
    attribution  each accepted edit -> candidates from provenance -> direct or replay
    learning     credit, rule induction (validated by replay), retirement
    snapshot     libs/step_XXXX.json after every paper; optional validation on a
                 held-out split every N papers with rollback to the best snapshot

Everything is resumable: rerunning with the same --out skips finished papers.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from ..config import Config
from ..gate.critic import Critic
from ..gate.refine import GateConfig, refine, render
from ..imagegen import ImageCache, ImageGen
from ..library import ExperienceLibrary
from ..llm import LLMClient
from ..pipeline import first_shot
from ..textfit import FontBook
from .attribution import attribute
from .learner import LearnConfig, Learner


@dataclass
class TrainSetup:
    planner: LLMClient
    critics: list[Critic]
    editor: LLMClient
    gate: GateConfig = field(default_factory=GateConfig)
    learn: LearnConfig = field(default_factory=LearnConfig)
    imagegen: ImageGen | None = None
    cache: ImageCache | None = None
    use_reference: bool = True


def reference_png(path: str, max_side: int = 1200) -> bytes | None:
    if not path or not Path(path).exists():
        return None
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def make_validator(val_samples, planner: LLMClient, critic: Critic, cfg: Config, out_dir: Path,
                   plan_dir: Path, gen: ImageGen | None = None, cache: ImageCache | None = None):
    """Mean critic score (no reference) of first-shot figures on held-out papers."""
    def validate(lib: ExperienceLibrary, tag: str) -> float:
        scores = []
        for s in val_samples:
            fs = first_shot(s, cfg, planner, lib, out_dir / tag, plan_dir=plan_dir,
                            imagegen=gen, image_cache=cache)
            if fs["record"]["status"] != "ok":
                continue
            fonts = FontBook(cfg.font_regular, cfg.font_bold)
            rz, _, ids = render(fs["scene"], fonts, cfg, gen, cache)
            from ..ops import describe
            rv = critic.review(s, ids, describe(rz.scene), None)
            if rv["ok"]:
                scores.append(rv["score"])
        return sum(scores) / len(scores) if scores else 0.0
    return validate


def train_stream(samples, library: ExperienceLibrary, setup: TrainSetup, cfg: Config, out: Path,
                 plan_dir: Path, validate=None, val_every: int = 0, rollback_delta: float = 0.5,
                 log=print) -> tuple[ExperienceLibrary, list[dict]]:
    out.mkdir(parents=True, exist_ok=True)
    (out / "libs").mkdir(exist_ok=True)
    fonts = FontBook(cfg.font_regular, cfg.font_bold)
    learner = Learner(library, setup.learn)
    stream = out / "stream.jsonl"
    state_p = out / "learner_state.json"
    history = [json.loads(l) for l in stream.read_text().splitlines()] if stream.exists() else []
    done = {h["id"] for h in history}
    if history and state_p.exists():
        st = json.loads(state_p.read_text())
        learner.load_state(st["learner"])
        lib = ExperienceLibrary.from_snapshot(st["library"])
        library.entries, library.meta = lib.entries, lib.meta
    best = {"score": None, "snapshot": library.snapshot()}
    if state_p.exists() and json.loads(state_p.read_text()).get("best"):
        best = json.loads(state_p.read_text())["best"]
    by_name = {c.name: c for c in setup.critics}

    def render_fn(scene):
        return render(scene, fonts, cfg, setup.imagegen, setup.cache)

    for i, s in enumerate(samples):
        if s.id in done:
            continue
        ctx = {"id": s.id, "category": s.category, "method": s.method}
        fs = first_shot(s, cfg, setup.planner, library, out / "first", i, plan_dir=plan_dir,
                        imagegen=setup.imagegen, image_cache=setup.cache)
        rec = {"id": s.id, "index": i, "status": fs["record"]["status"]}
        if rec["status"] != "ok":
            history.append(rec)
            _append(stream, rec)
            log(f"[{i + 1}/{len(samples)}] {s.id}: {rec['status']}")
            continue
        ref = reference_png(s.gt_image) if setup.use_reference else None
        sdir = out / "samples" / s.id
        sdir.mkdir(parents=True, exist_ok=True)
        res = refine(s, fs["scene"], library, setup.critics, setup.editor, fonts, cfg, setup.gate,
                     ref, setup.imagegen, setup.cache, sdir)
        atts = [attribute(ed, library, fs["plan"], ctx, s, by_name[ed["diagnosis"]["critic"]], render_fn,
                          ref, setup.learn.max_replay) for ed in res["edits"]]
        stats = learner.observe(s.id, fs["plan"], ctx, fs["scene"], res["edits"], atts)
        (sdir / "attribution.json").write_text(json.dumps(atts, indent=1))
        rec.update({"first_scores": {r["critic"]: r["score"] for r in res["first_reviews"]},
                    "rounds": len(res["rounds"]), "passed": res["passed"], "edits": len(res["edits"]),
                    "attribution": _count(a["method"] for a in atts), **stats,
                    "library_active": len(library)})
        library.save(out / "libs" / f"step_{len(history) + 1:04d}.json")
        if validate and val_every and (len(history) + 1) % val_every == 0:
            score = validate(library, f"val_step{len(history) + 1:04d}")
            rec["val_score"] = round(score, 3)
            if best["score"] is None or score > best["score"]:
                best = {"score": score, "snapshot": library.snapshot(), "step": len(history) + 1}
            elif score < best["score"] - rollback_delta:
                lib = ExperienceLibrary.from_snapshot(best["snapshot"])
                library.entries, library.meta = lib.entries, lib.meta
                rec["rollback_to"] = best.get("step")
        history.append(rec)
        _append(stream, rec)
        state_p.write_text(json.dumps({"learner": learner.state(), "library": library.snapshot(),
                                       "best": best if best["score"] is not None else None}))
        log(f"[{i + 1}/{len(samples)}] {s.id}: passed={res['passed']} edits={len(res['edits'])} "
            f"blamed={stats['blamed']} new_rules={stats['admitted_rules']} retired={stats['retired']}")
    library.save(out / "library_final.json")
    return library, history


def _append(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _count(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out
