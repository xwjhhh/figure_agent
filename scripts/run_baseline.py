"""Run a first-shot baseline with an empty experience library.

Examples
  # B0: no visual examples
  python scripts/run_baseline.py --data data/val.jsonl --out runs/b0 \
      --provider anthropic --model <model-id> --seed 0

  # an open model behind an OpenAI-compatible server (vLLM, SGLang, ...)
  python scripts/run_baseline.py --data data/val.jsonl --out runs/b0_qwen \
      --provider openai --base-url http://localhost:8000/v1 --model <model-id>

  # B0+ref: first-shot planning with other papers' figures
  python scripts/run_baseline.py ... --condition B0+ref --refs ref1.png ref2.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figevo.config import Config  # noqa: E402
from figevo.data import load_reference_pngs, load_samples, stream_order  # noqa: E402
from figevo.library import ExperienceLibrary  # noqa: E402
from figevo.llm import make_client  # noqa: E402
from figevo.pipeline import plan_key, run_sample, summarize_planner_colors  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default=None,
                    help="env var holding the key (default ANTHROPIC_API_KEY / OPENAI_API_KEY)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None, help="stream order seed (None = file order)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--condition", choices=["B0", "B0+ref"], default="B0")
    ap.add_argument("--refs", "--planner-refs", dest="planner_refs", nargs="+", default=[],
                    help="B0+ref only: visual examples from OTHER papers shown to the planner")
    ap.add_argument("--no-reuse-plan", action="store_true")
    args = ap.parse_args()
    if bool(args.planner_refs) != (args.condition == "B0+ref"):
        ap.error("--refs/--planner-refs is required for B0+ref and forbidden for B0")

    cfg = Config()
    cfg.reuse_plan = not args.no_reuse_plan

    samples = stream_order(load_samples(args.data), args.seed)
    try:
        planner_refs = load_reference_pngs(args.planner_refs, samples) if args.planner_refs else []
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    if args.limit is not None:
        samples = samples[: args.limit]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "run_config.json"
    previous = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    prior_condition = previous.get("condition")
    if prior_condition is None and previous:
        prior_args = previous.get("args", {})
        prior_condition = "B0+ref" if prior_args.get("planner_refs") or prior_args.get("refs") else "B0"
    if prior_condition is not None and prior_condition != args.condition:
        ap.error("B0 and B0+ref must use separate --out directories")

    planner = make_client(args.provider, args.model, args.base_url, args.api_key_env, args.temperature)
    library = ExperienceLibrary()
    config_path.write_text(json.dumps(
        {"condition": args.condition, "args": vars(args), "config": cfg.to_dict(),
         "order": [s.id for s in samples]}, indent=1), encoding="utf-8")

    stream = out / "stream.jsonl"
    done = set()
    if stream.exists():
        keys = {s.id: plan_key(s, cfg, planner, planner_refs) for s in samples}
        lines = stream.read_text(encoding="utf-8").splitlines(keepends=True)
        retained = []
        for line in lines:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = keys.get(rec["id"])
            if (cfg.reuse_plan and key is not None and rec.get("status") == "ok"
                    and rec.get("condition") == args.condition
                    and all(rec["plan"].get(name) == value for name, value in key.items())):
                retained.append(line.rstrip("\n") + "\n")
                done.add(rec["id"])
        if retained != lines:
            stream.write_text("".join(retained), encoding="utf-8")
    for i, s in enumerate(samples):
        if s.id in done:
            continue
        try:
            rec = run_sample(s, cfg, planner, library, out, index=i,
                             planner_reference_pngs=planner_refs)
        except Exception as exc:  # keep the stream going; record the failure
            rec = {"id": s.id, "index": i, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        if rec["status"] == "interrupted":
            print(f"[{i + 1}/{len(samples)}] {s.id}: interrupted; rerun with the same --out to retry.",
                  file=sys.stderr, flush=True)
            raise SystemExit(130)
        with stream.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**rec, "condition": args.condition}, ensure_ascii=False) + "\n")
        first_ok = rec.get("first", {}).get("checks", {}).get("hard_ok")
        print(f"[{i + 1}/{len(samples)}] {s.id}: {rec.get('status')} first_hard_ok={first_ok} "
              f"edits={rec.get('edit', {}).get('n_edits')} cost={rec.get('edit', {}).get('edit_cost')}",
              flush=True)

    summarize(stream, args.condition)


def summarize(stream: Path, condition: str) -> None:
    recs = ([json.loads(l) for l in stream.read_text(encoding="utf-8").splitlines() if l.strip()]
            if stream.exists() else [])
    ok = [r for r in recs if r.get("status") == "ok"]
    colors = summarize_planner_colors(ok)
    stream.with_name("summary.json").write_text(json.dumps(
        {"condition": condition, "successful": len(ok), "total": len(recs),
         "planner_colors": colors}, indent=1), encoding="utf-8")
    if not ok:
        print("no successful samples")
        return
    n = len(ok)
    hard = sum(1 for r in ok if r["first"]["checks"]["hard_ok"]) / n
    tok = sum(r["plan"].get("usage", {}).get("input", 0) + r["plan"].get("usage", {}).get("output", 0) for r in ok)
    print(f"\n{n}/{len(recs)} ok | first-shot hard-gate pass {hard:.1%} | tokens {tok:,}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted; rerun with the same --out to retry.", file=sys.stderr)
        raise SystemExit(130) from None
