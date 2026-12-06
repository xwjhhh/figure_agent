"""B1 learning: extract shapes and styles from human figures of training papers.

  python scripts/b1_learn.py --data data/train.jsonl --out runs/b1 --n 10 --doses 1,3,5,10 \
      --k 2 --provider anthropic --model <vision-model-id>

Outputs
  runs/b1/papers/<id>/   inventory.json (vision model, cached) and record.json
  runs/b1/libs/b1_n<d>.json   one library per dose (built from the first d papers)
  runs/b1/libs/b1_n<d>_report.json
  runs/b1/gallery.html        what the largest dose learned, for checking by eye
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figevo.data import load_samples, read_ids, stratified_pick  # noqa: E402
from figevo.eval.pages import write_gallery  # noqa: E402
from figevo.extract.aggregate import build_library  # noqa: E402
from figevo.extract.run import ExtractConfig, extract_paper  # noqa: E402
from figevo.llm import make_client  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="training split (jsonl/json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default=None, help="file with paper ids in learning order")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--doses", default="1,3,5,10")
    ap.add_argument("--k", type=int, default=2, help="papers needed to admit a shape/convention")
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai"])
    ap.add_argument("--model", default=None, help="vision model (only needed for uncached papers)")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--style-merge-de", type=float, default=None)
    ap.add_argument("--min-iou", type=float, default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = load_samples(args.data)
    if args.ids:
        by_id = {s.id: s for s in samples}
        order = [by_id[i] for i in read_ids(args.ids) if i in by_id][: args.n]
    else:
        order = stratified_pick(samples, args.n, args.seed)
    (out / "learn_order.json").write_text(json.dumps([s.id for s in order], indent=1))

    ecfg = ExtractConfig()
    if args.style_merge_de is not None:
        ecfg.style_merge_de = args.style_merge_de
    if args.min_iou is not None:
        ecfg.min_iou = args.min_iou
    client = make_client(args.provider, args.model, args.base_url, args.api_key_env) if args.model else None

    records = []
    for i, s in enumerate(order, 1):
        rec = extract_paper(s, client, out, ecfg)
        records.append(rec)
        if rec.get("status") == "ok":
            dec = {}
            for sh in rec["shapes"]:
                dec[sh["decision"]] = dec.get(sh["decision"], 0) + 1
            print(f"[{i}/{len(order)}] {s.id}: palette {len(rec['palette']['colors'])} colors, "
                  f"style {rec['style']}, shapes {dec}, elements {len(rec['elements'])}", flush=True)
        else:
            print(f"[{i}/{len(order)}] {s.id}: {rec.get('status')}", flush=True)

    texts = {s.id: s.method for s in order}
    (out / "libs").mkdir(exist_ok=True)
    doses = sorted({min(int(d), len(records)) for d in args.doses.split(",")})
    for d in doses:
        lib, report = build_library(records[:d], texts, args.k, ecfg)
        lib.save(out / "libs" / f"b1_n{d}.json")
        (out / "libs" / f"b1_n{d}_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
        print(f"dose {d}: {report['styles']['distinct']} styles, "
              f"{len(report['shapes']['admitted'])} shapes, {len(report['conventions'])} conventions")
    write_gallery(lib, records[: doses[-1]], report, out / "gallery.html")
    print(f"gallery: {out / 'gallery.html'}")


if __name__ == "__main__":
    main()
