"""Model-based evaluation of B1 against B0 on the validation papers.

  # pairwise: B0 vs B1_n10, and the human-vs-generated discriminator for both
  python scripts/b1_judge.py --data data/val.jsonl --run runs/b1_eval \
      --pairs B0:B1_n10 B0:B1_n1 --disc B0 B1_n10 \
      --provider openai --model <judge-model-id>     # a different family from the planner

Results go to <run>/judge/*.jsonl and <run>/judge/summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figevo.data import load_samples, read_ids  # noqa: E402
from figevo.eval.judge import (append_jsonl, discriminate, pairwise,  # noqa: E402
                               summarize_pairwise, wilson)
from figevo.llm import make_client  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True, help="output dir of b1_apply.py")
    ap.add_argument("--pairs", nargs="*", default=[], help="X:Y condition pairs")
    ap.add_argument("--disc", nargs="*", default=[], help="conditions for the discriminator")
    ap.add_argument("--provider", default="openai", choices=["anthropic", "openai"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default=None)
    args = ap.parse_args()

    run = Path(args.run)
    jdir = run / "judge"
    jdir.mkdir(exist_ok=True)
    ids = read_ids(run / "eval_ids.txt")
    by_id = {s.id: s for s in load_samples(args.data)}
    samples = [by_id[i] for i in ids if i in by_id]
    client = make_client(args.provider, args.model, args.base_url, args.api_key_env)
    summary: dict = {"judge_model": args.model, "pairs": {}, "discriminator": {}}

    for pair in args.pairs:
        x, y = pair.split(":")
        path = jdir / f"pair_{x}_vs_{y}.jsonl"
        done = {json.loads(l)["id"] for l in path.read_text().splitlines()} if path.exists() else set()
        rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
        for s in samples:
            fx = run / x / "samples" / s.id / "first.png"
            fy = run / y / "samples" / s.id / "first.png"
            if s.id in done or not fx.exists() or not fy.exists():
                continue
            r = {"id": s.id, **pairwise(client, s, fx, fy)}
            append_jsonl(path, r)
            rows.append(r)
            print(f"{x} vs {y} {s.id}: {r['verdict']}", flush=True)
        summary["pairs"][pair] = summarize_pairwise(rows)

    for c in args.disc:
        path = jdir / f"disc_{c}.jsonl"
        done = {json.loads(l)["id"] for l in path.read_text().splitlines()} if path.exists() else set()
        rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
        for s in samples:
            fg = run / c / "samples" / s.id / "first.png"
            if s.id in done or not fg.exists() or not s.gt_image:
                continue
            r = {"id": s.id, **discriminate(client, s, fg)}
            append_jsonl(path, r)
            rows.append(r)
        k = sum(sum(r["correct"]) for r in rows)
        n = sum(len(r["correct"]) for r in rows)
        summary["discriminator"][c] = {"accuracy": round(k / n, 3) if n else None,
                                       "ci95": wilson(k, n), "n_judgements": n}
    (jdir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
