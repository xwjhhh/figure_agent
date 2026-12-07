"""B1: learn visual vocabulary (assets) and styles from human figures of training papers.

  python scripts/b1_learn.py --data data/train.jsonl --out runs/b1 --n 10 --doses 1,3,5,10 \
      --segmenter sam_api --sam-url http://<host>/segment \
      --group-model anthropic:<vision-model> --builder-model anthropic:<model> \
      --judge-model openai:<other-family-model> --image-model <image-model>

Outputs
  runs/b1/papers/<id>/    masks.json/.npz, elements.json (+ log), assets/el*.json (+ logs), record.json
  runs/b1/libs/b1_n<d>.json and _report.json   one library per dose (first d papers)
  runs/b1/gallery.html     admitted assets next to the human crops, every attempt with scores
  runs/b1/router.json      discriminator refit on this run's outcomes (with --fit-router)
Every model step is cached: rerunning only does what is missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figevo.assets.learn import M1Config, M1Models, build_library, learn_paper, router_rows  # noqa: E402
from figevo.assets.route import Router, fit  # noqa: E402
from figevo.cli import (MODEL_HELP, add_image_args, add_segmenter_args, image_from_args,  # noqa: E402
                        segmenter_from_args)
from figevo.data import load_samples, read_ids, stratified_pick  # noqa: E402
from figevo.eval.pages import write_asset_gallery  # noqa: E402
from figevo.extract.run import ExtractConfig  # noqa: E402
from figevo.llm import client_from_spec  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="training split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default=None, help="file with paper ids in learning order")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--doses", default="1,3,5,10")
    ap.add_argument("--group-model", default=None, help="masks -> elements; " + MODEL_HELP)
    ap.add_argument("--builder-model", default=None, help="writes glyphs / prompt templates; " + MODEL_HELP)
    ap.add_argument("--judge-model", default=None, help="verifies reconstructions (other family); " + MODEL_HELP)
    ap.add_argument("--router", default=None, help="discriminator weights (router.json)")
    ap.add_argument("--fit-router", action="store_true", help="refit the discriminator on this run")
    ap.add_argument("--k-asset", type=int, default=1)
    ap.add_argument("--k-convention", type=int, default=2)
    ap.add_argument("--max-visuals", type=int, default=12)
    ap.add_argument("--no-styles", action="store_true", help="assets only, no palettes/conventions")
    add_segmenter_args(ap)
    add_image_args(ap)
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

    gen, cache = image_from_args(args)
    models = M1Models(client_from_spec(args.group_model), client_from_spec(args.builder_model),
                      client_from_spec(args.judge_model), gen)
    m1 = M1Config(k_asset=args.k_asset, k_convention=args.k_convention, max_visuals=args.max_visuals)
    ecfg = ExtractConfig()
    seg = segmenter_from_args(args)
    router = Router.load(args.router)

    records = []
    for i, s in enumerate(order, 1):
        rec = learn_paper(s, models, seg, router, cache, out, m1, ecfg)
        records.append(rec)
        vis = rec.get("visuals", [])
        print(f"[{i}/{len(order)}] {s.id}: {rec['status']} masks={rec.get('masks')} "
              f"visuals={len(vis)} accepted={sum(1 for v in vis if v.get('accepted'))} "
              f"routes={[v.get('route', {}).get('route') for v in vis]}", flush=True)

    texts = {s.id: s.method for s in order}
    (out / "libs").mkdir(exist_ok=True)
    doses = sorted({min(int(d), len(records)) for d in args.doses.split(",")})
    for d in doses:
        lib, report = build_library(records[:d], texts, m1, ecfg, cache, with_styles=not args.no_styles)
        lib.save(out / "libs" / f"b1_n{d}.json")
        (out / "libs" / f"b1_n{d}_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
        print(f"dose {d}: assets {report['assets']['by_concept']}, styles {report.get('styles')}, "
              f"conventions {len(report.get('conventions', []))}")
    write_asset_gallery(lib, records[: doses[-1]], cache, report, out / "gallery.html")
    print(f"gallery: {out / 'gallery.html'}")
    if args.fit_router:
        rows = router_rows(records)
        if len({r['label'] for r in rows}) == 2:
            Router(fit(rows)).save(out / "router.json")
            print(f"router refit on {len(rows)} outcomes -> {out / 'router.json'}")
        else:
            print(f"router not refit: need both outcomes, have {len(rows)} rows")


if __name__ == "__main__":
    main()
