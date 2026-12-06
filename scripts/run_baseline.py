"""Run the A0 baseline (fixed harness, empty library, no learning) on a stream.

Examples
  # Claude as planner and editor
  python scripts/run_baseline.py --data data/train.jsonl --out runs/a0_seed0 \
      --provider anthropic --model <model-id> --seed 0

  # an open model behind an OpenAI-compatible server (vLLM, SGLang, ...)
  python scripts/run_baseline.py --data data/train.jsonl --out runs/a0_qwen \
      --provider openai --base-url http://localhost:8000/v1 --model <model-id>

  # first-shot only (no editor)
  python scripts/run_baseline.py ... --no-edit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figevo.config import Config  # noqa: E402
from figevo.data import load_samples, stream_order  # noqa: E402
from figevo.editor import load_reference_pngs  # noqa: E402
from figevo.library import ExperienceLibrary, StaticLearner  # noqa: E402
from figevo.llm import make_client  # noqa: E402
from figevo.pipeline import run_sample  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--editor-model", default=None, help="defaults to --model")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default=None,
                    help="env var holding the key (default ANTHROPIC_API_KEY / OPENAI_API_KEY)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None, help="stream order seed (None = file order)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-edit", action="store_true")
    ap.add_argument("--edit-budget", type=int, default=None)
    ap.add_argument("--refs", nargs="*", default=[],
                    help="reference figures from OTHER papers shown to the editor")
    ap.add_argument("--planner-refs", nargs="+", default=[],
                    help="visual references from OTHER papers shown when planning the first figure")
    ap.add_argument("--no-reuse-plan", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    cfg.run_editor = not args.no_edit
    cfg.reuse_plan = not args.no_reuse_plan
    if args.edit_budget is not None:
        cfg.edit_budget = args.edit_budget

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    planner = make_client(args.provider, args.model, args.base_url, args.api_key_env, args.temperature)
    editor = None if args.no_edit else make_client(
        args.provider, args.editor_model or args.model, args.base_url, args.api_key_env, args.temperature)
    library = ExperienceLibrary()          # A0: empty and never updated
    learner = StaticLearner()
    refs = load_reference_pngs(args.refs) if args.refs else None
    planner_refs = load_reference_pngs(args.planner_refs) if args.planner_refs else None

    samples = stream_order(load_samples(args.data), args.seed)
    if args.limit:
        samples = samples[: args.limit]
    (out / "run_config.json").write_text(json.dumps(
        {"args": vars(args), "config": cfg.to_dict(), "learner": learner.name,
         "order": [s.id for s in samples]}, indent=1))

    stream = out / "stream.jsonl"
    done = set()
    if stream.exists():
        done = {json.loads(l)["id"] for l in stream.read_text(encoding="utf-8").splitlines() if l.strip()}
    for i, s in enumerate(samples):
        if s.id in done:
            continue
        try:
            rec = run_sample(s, cfg, planner, editor, library, out, refs, learner, index=i,
                             planner_reference_pngs=planner_refs)
        except Exception as exc:  # keep the stream going; record the failure
            rec = {"id": s.id, "index": i, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        if rec["status"] == "interrupted":
            print(f"[{i + 1}/{len(samples)}] {s.id}: interrupted; rerun with the same --out to retry.",
                  file=sys.stderr, flush=True)
            raise SystemExit(130)
        with stream.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        first_ok = rec.get("first", {}).get("checks", {}).get("hard_ok")
        print(f"[{i + 1}/{len(samples)}] {s.id}: {rec.get('status')} first_hard_ok={first_ok} "
              f"edits={rec.get('edit', {}).get('n_edits')} cost={rec.get('edit', {}).get('edit_cost')}",
              flush=True)

    summarize(stream)


def summarize(stream: Path) -> None:
    recs = [json.loads(l) for l in stream.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [r for r in recs if r.get("status") == "ok"]
    if not ok:
        print("no successful samples")
        return
    n = len(ok)
    hard = sum(1 for r in ok if r["first"]["checks"]["hard_ok"]) / n
    edited = [r for r in ok if "edit" in r]
    tok = sum(r["plan"].get("usage", {}).get("input", 0) + r["plan"].get("usage", {}).get("output", 0)
              + r.get("edit", {}).get("usage", {}).get("input", 0)
              + r.get("edit", {}).get("usage", {}).get("output", 0) for r in ok)
    print(f"\n{n}/{len(recs)} ok | first-shot hard-gate pass {hard:.1%} | tokens {tok:,}")
    if edited:
        cats: dict[str, int] = {}
        for r in edited:
            for k, v in r["edit"]["by_category"].items():
                cats[k] = cats.get(k, 0) + v
        mean_cost = sum(r["edit"]["edit_cost"] for r in edited) / len(edited)
        print(f"mean edit cost {mean_cost:.2f} | edits by category {dict(sorted(cats.items()))}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted; rerun with the same --out to retry.", file=sys.stderr)
        raise SystemExit(130) from None
