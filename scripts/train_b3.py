"""B3 / B4 training: cross-sample learning from attributed edits on the training split.

  # B3: start from an empty library (B0 + M2)
  python scripts/train_b3.py --data data/train.jsonl --out runs/b3 --plans runs/plans \
      --planner anthropic:<model> --critic anthropic:<model> --critic openai:<model> \
      --editor anthropic:<model> --val data/val.jsonl --val-n 10 --val-every 20 \
      --dev-critic openai:<model>

  # B4: start from a B1 library (B1 + M2; add the gate at test time with run_condition.py)
  python scripts/train_b3.py ... --init-library runs/b1/libs/b1_n10.json --out runs/b4

The critics see each training paper's own human figure (--no-reference to disable).
Resumable: rerun with the same --out. Snapshots: <out>/libs/step_XXXX.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figevo.cli import MODEL_HELP, add_image_args, image_from_args  # noqa: E402
from figevo.config import Config  # noqa: E402
from figevo.data import load_samples, stratified_pick, stream_order  # noqa: E402
from figevo.evolve.learner import LearnConfig  # noqa: E402
from figevo.evolve.train import TrainSetup, make_validator, train_stream  # noqa: E402
from figevo.gate.critic import Critic  # noqa: E402
from figevo.gate.refine import GateConfig  # noqa: E402
from figevo.library import ExperienceLibrary  # noqa: E402
from figevo.llm import client_from_spec  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="training split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--plans", required=True, help="shared plan cache (same as for evaluation)")
    ap.add_argument("--init-library", default=None, help="empty = B3; a B1 library = B4")
    ap.add_argument("--planner", required=True, help=MODEL_HELP)
    ap.add_argument("--critic", action="append", required=True, help="repeat for several critics; " + MODEL_HELP)
    ap.add_argument("--critic-votes", type=int, default=3, help="votes per recheck (majority)")
    ap.add_argument("--editor", required=True, help=MODEL_HELP)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="stream order")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k-rule", type=int, default=2)
    ap.add_argument("--min-precision", type=float, default=0.6)
    ap.add_argument("--max-replay", type=int, default=3)
    ap.add_argument("--retire-upper", type=float, default=0.4)
    ap.add_argument("--val", default=None, help="held-out split for validation and rollback")
    ap.add_argument("--val-n", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=0)
    ap.add_argument("--dev-critic", default=None, help="validation critic (no reference); " + MODEL_HELP)
    ap.add_argument("--rollback-delta", type=float, default=0.5)
    add_image_args(ap)
    args = ap.parse_args()

    cfg = Config()
    gen, cache = image_from_args(args)
    critics = [Critic(client_from_spec(spec), f"C{i + 1}", votes=args.critic_votes)
               for i, spec in enumerate(args.critic)]
    setup = TrainSetup(planner=client_from_spec(args.planner), critics=critics,
                       editor=client_from_spec(args.editor), gate=GateConfig(rounds=args.rounds),
                       learn=LearnConfig(k_rule=args.k_rule, min_precision=args.min_precision,
                                         max_replay=args.max_replay, retire_upper=args.retire_upper),
                       imagegen=gen, cache=cache, use_reference=not args.no_reference)
    samples = stream_order(load_samples(args.data), args.seed)
    if args.limit:
        samples = samples[: args.limit]
    validate = None
    if args.val and args.val_every:
        if not args.dev_critic:
            raise SystemExit("--val-every needs --dev-critic")
        vals = stratified_pick(load_samples(args.val), args.val_n, 0)
        validate = make_validator(vals, setup.planner, Critic(client_from_spec(args.dev_critic), "dev"),
                                  cfg, Path(args.out) / "val", Path(args.plans), gen, cache)
    library = ExperienceLibrary.load(args.init_library)
    train_stream(samples, library, setup, cfg, Path(args.out), Path(args.plans), validate,
                 args.val_every, args.rollback_delta)


if __name__ == "__main__":
    main()
