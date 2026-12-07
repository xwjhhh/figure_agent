"""Render first shots for B0, B1, and optionally B0+ref.

  python scripts/b1_apply.py --data data/val.jsonl --out runs/b1_eval --n 20 \
      --libs B1_n1=runs/b1/libs/b1_n1.json B1_n10=runs/b1/libs/b1_n10.json \
      --plans runs/plans --provider anthropic --model <planner-model-id>

B0 and B1 share plans; B0+ref uses its own cache and no library. Writes
compare.html (blind), compare_named.html, key.json, annotation.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figevo.cli import add_image_args, image_from_args  # noqa: E402
from figevo.config import Config  # noqa: E402
from figevo.data import load_reference_pngs, load_samples, read_ids, stratified_pick  # noqa: E402
from figevo.eval.pages import write_compare  # noqa: E402
from figevo.library import ExperienceLibrary  # noqa: E402
from figevo.llm import make_client  # noqa: E402
from figevo.pipeline import run_sample, summarize_planner_colors  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="validation split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--libs", nargs="*", default=[], help="NAME=path/to/library.json")
    ap.add_argument("--plans", required=True, help="shared plan cache directory")
    ap.add_argument("--refs", "--planner-refs", dest="planner_refs", nargs="+", default=[],
                    help="add B0+ref using visual examples from OTHER papers")
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai"])
    ap.add_argument("--model", required=True, help="planner model (also used to validate cached plans)")
    add_image_args(ap)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = load_samples(args.data)
    try:
        planner_refs = load_reference_pngs(args.planner_refs, samples) if args.planner_refs else []
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    if args.ids:
        by_id = {s.id: s for s in samples}
        chosen = [by_id[i] for i in read_ids(args.ids) if i in by_id][: args.n]
    else:
        chosen = stratified_pick(samples, args.n, args.seed)
    (out / "eval_ids.txt").write_text("\n".join(s.id for s in chosen))

    conds = [("B0", ExperienceLibrary())]
    if planner_refs:
        conds.append(("B0+ref", ExperienceLibrary()))
    for spec in args.libs:
        name, path = spec.split("=", 1)
        if name == "B0+ref" or any(name == condition for condition, _ in conds):
            ap.error(f"reserved or duplicate condition name: {name}")
        conds.append((name, ExperienceLibrary.load(path)))
    planner = make_client(args.provider, args.model, args.base_url, args.api_key_env)

    cfg = Config()
    gen, cache = image_from_args(args)
    summary = {}
    for name, lib in conds:
        rows = []
        refs = planner_refs if name == "B0+ref" else None
        plan_dir = Path(args.plans) / "with_refs" if refs else Path(args.plans)
        for s in chosen:
            rec = run_sample(s, cfg, planner, lib, out / name, plan_dir=plan_dir, planner_reference_pngs=refs,
                             imagegen=gen, image_cache=cache)
            rows.append(rec)
            ap_ = rec.get("applied", {})
            print(f"{name:10s} {s.id}: {rec.get('status')} style={ap_.get('style')} "
                  f"conventions={ap_.get('conventions')} assets={ap_.get('assets')} rules={ap_.get('rules')} hard_ok={rec.get('first', {}).get('checks', {}).get('hard_ok')}",
                  flush=True)
        ok = [r for r in rows if r.get("status") == "ok"]
        summary[name] = {"n": len(ok),
                         "planner_colors": summarize_planner_colors(ok),
                         "hard_ok": sum(r["first"]["checks"]["hard_ok"] for r in ok),
                         "with_style": sum(1 for r in ok if r.get("applied", {}).get("style")),
                         "mean_assets": round(sum(r.get("applied", {}).get("assets", 0) for r in ok) / max(1, len(ok)), 2),
                         "mean_conventions": round(sum(r.get("applied", {}).get("conventions", 0)
                                                       for r in ok) / max(1, len(ok)), 2)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    write_compare(chosen, [c for c, _ in conds], out, out)
    print(json.dumps(summary, indent=1))
    print(f"compare pages: {out / 'compare.html'} (blind), {out / 'compare_named.html'}")


if __name__ == "__main__":
    main()
