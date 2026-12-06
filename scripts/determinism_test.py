"""Check that realization and rendering are byte-identical across processes.

Runs realize + render in N fresh Python processes, each with a different
PYTHONHASHSEED, and compares the SHA-256 of the SVG, PNG and realized scene.
Run it on every machine you use; the result belongs in the paper's appendix.

  python scripts/determinism_test.py examples/scene_example.json --runs 5
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = r"""
import hashlib, json, sys
sys.path.insert(0, sys.argv[2])
from figevo.config import Config
from figevo.scene import Scene
from figevo.textfit import FontBook
from figevo.realize import realize
from figevo.render import to_png, to_svg
cfg = Config(); fonts = FontBook(cfg.font_regular, cfg.font_bold)
s = Scene.from_dict(json.load(open(sys.argv[1], encoding="utf-8")))
rz = realize(s, fonts, cfg)
h = lambda b: hashlib.sha256(b).hexdigest()[:16]
print(h(to_svg(rz, fonts, cfg).encode()), h(to_png(rz, fonts, cfg)), rz.scene.digest())
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    outs = []
    for i in range(a.runs):
        env = {**os.environ, "PYTHONHASHSEED": str(1000 + 17 * i)}
        r = subprocess.run([sys.executable, "-c", CHILD, a.scene, str(ROOT)], env=env,
                           capture_output=True, text=True, check=True)
        outs.append(r.stdout.strip())
        print(f"run {i + 1} (PYTHONHASHSEED={env['PYTHONHASHSEED']}): svg png scene = {outs[-1]}")
    same = len(set(outs)) == 1
    print("DETERMINISTIC" if same else "NOT DETERMINISTIC")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
