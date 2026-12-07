"""Evaluate one condition on a split (validation or test).

  B0   empty library, first shot
  B1   --library <B1 library>, first shot
  B2   empty library + --gate (critics without reference, editor), final figure
  B3   --library <final library of train_b3 from empty>, first shot
  B4   --library <final library of train_b3 from B1> + --gate

  python scripts/run_condition.py --name B2 --data data/val.jsonl --out runs/eval --plans runs/plans \
      --planner anthropic:<model> --gate --critic anthropic:<model> --editor anthropic:<model>

Every condition reads the same cached plans, so differences come from the library and
the gate only. Writes <out>/<name>/samples/<id>/first.png (and final.png with --gate),
<out>/<name>/summary.json. Use b1_judge.py / compare pages on the results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figevo.cli import MODEL_HELP, add_image_args, image_from_args  # noqa: E402
from figevo.config import Config  # noqa: E402
from figevo.data import load_samples, read_ids, stratified_pick  # noqa: E402
from figevo.gate.critic import Critic  # noqa: E402
from figevo.gate.refine import GateConfig, refine  # noqa: E402
from figevo.library import ExperienceLibrary  # noqa: E402
from figevo.llm import client_from_spec  # noqa: E402
from figevo.pipeline import first_shot  # noqa: E402
from figevo.textfit import FontBook  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="condition name, e.g. B0 B1 B2 B3 B4")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plans", required=True)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--n", type=int, default=None, help="stratified subset size (default: all)")
    ap.add_argument("--library", default=None)
    ap.add_argument("--planner", required=True, help=MODEL_HELP)
    ap.add_argument("--gate", action="store_true", help="run critics + editor after the first shot")
    ap.add_argument("--critic", action="append", default=[], help=MODEL_HELP)
    ap.add_argument("--critic-votes", type=int, default=3)
    ap.add_argument("--editor", default=None, help=MODEL_HELP)
    ap.add_argument("--rounds", type=int, default=3)
    add_image_args(ap)
    args = ap.parse_args()
    if args.gate and (not args.critic or not args.editor):
        ap.error("--gate needs --critic and --editor")

    cfg = Config()
    fonts = FontBook(cfg.font_regular, cfg.font_bold)
    gen, cache = image_from_args(args)
    samples = load_samples(args.data)
    if args.ids:
        by_id = {s.id: s for s in samples}
        samples = [by_id[i] for i in read_ids(args.ids) if i in by_id]
    elif args.n:
        samples = stratified_pick(samples, args.n, 0)
    lib = ExperienceLibrary.load(args.library)
    planner = client_from_spec(args.planner)
    critics = [Critic(client_from_spec(sp), f"C{i + 1}", votes=args.critic_votes) for i, sp in enumerate(args.critic)]
    editor = client_from_spec(args.editor)
    out = Path(args.out) / args.name
    rows = []
    for i, s in enumerate(samples):
        fs = first_shot(s, cfg, planner, lib, out, i, plan_dir=Path(args.plans), imagegen=gen, image_cache=cache)
        row = {"id": s.id, "status": fs["record"]["status"], "applied": fs["record"].get("applied"),
               "used_entries": fs["record"].get("used_entries")}
        if row["status"] == "ok" and args.gate:
            sdir = (out / "samples" / s.id).resolve()
            res = refine(s, fs["scene"], lib, critics, editor, fonts, cfg, GateConfig(rounds=args.rounds),
                         None, gen, cache, sdir)
            row.update({"passed": res["passed"], "edits": len(res["edits"]), "rounds": len(res["rounds"]),
                        "first_scores": {r["critic"]: r["score"] for r in res["first_reviews"]}})
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    ok = [r for r in rows if r["status"] == "ok"]
    summary = {"name": args.name, "library": args.library, "gate": args.gate, "n": len(ok),
               "passed": sum(1 for r in ok if r.get("passed")) if args.gate else None,
               "mean_edits": round(sum(r.get("edits", 0) for r in ok) / max(1, len(ok)), 2) if args.gate else None}
    (out / "summary.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
