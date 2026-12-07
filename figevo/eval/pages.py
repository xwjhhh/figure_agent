"""Static HTML pages for checking B1 by eye.

gallery.html   what was learned: styles (swatches), shapes (rendering next to the
               crops they were extracted from, with scores), per-paper decisions,
               conventions, unsupported structures
compare.html   per validation paper: the author figure, then each condition's figure
               under a blind letter; key.json maps letters to conditions;
               annotation.csv is a template for the D1-D7 defect labels
"""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from ..library import ExperienceLibrary
from ..shapes import BUILTIN, ShapeDef

DEFECTS = [
    ("D1", "visual vocabulary monotonous"),
    ("D2", "palette generic / no emphasis color"),
    ("D3", "layout unbalanced"),
    ("D4", "content selection (too much text, redundant, missing)"),
    ("D5", "emphasis / hierarchy unclear"),
    ("D6", "geometry problems"),
    ("D7", "text too small"),
]

CSS = """body{font-family:system-ui,sans-serif;margin:24px;color:#222}
h2{margin-top:32px;border-bottom:1px solid #ddd}table{border-collapse:collapse}
td,th{border:1px solid #e0e0e0;padding:6px;vertical-align:top;font-size:13px}
.sw{display:inline-block;width:28px;height:18px;border:1px solid #999;margin-right:2px}
img{max-width:100%}.fig{max-width:760px}.small{color:#666;font-size:12px}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-start}"""


def _b64(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _img_b64(path: str, max_side: int = 900) -> str:
    im = Image.open(path).convert("RGB")
    r = min(1.0, max_side / max(im.size))
    if r < 1:
        im = im.resize((int(im.width * r), int(im.height * r)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return _b64(buf.getvalue())


def shape_preview(defn: dict, w: int = 150, h: int = 70, color: str = "#4A6FA5") -> str:
    sd = ShapeDef.from_dict("preview", defn)
    k = 2
    img = Image.new("RGB", ((w + 20) * k, (h + 20) * k), "#FFFFFF")
    d = ImageDraw.Draw(img)
    for part in sd.geometry(w * k, h * k, {"r": 7 * k}):
        for sp in part["subpaths"]:
            pts = [(x + 10 * k, y + 10 * k) for x, y in sp["points"]]
            if sp["closed"] and part["fill"] != "none" and len(pts) >= 3:
                d.polygon(pts, fill="#E3ECF7")
            seq = pts + [pts[0]] if sp["closed"] else pts
            d.line(seq, fill=color, width=2 * k, joint="curve")
    img = img.resize((w + 20, h + 20), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return _b64(buf.getvalue())


def _crop_b64(path: str, bb, pad: int = 6) -> str:
    im = Image.open(path).convert("RGB")
    x, y, w, h = bb
    c = im.crop((max(0, int(x) - pad), max(0, int(y) - pad),
                 min(im.width, int(x + w) + pad), min(im.height, int(y + h) + pad)))
    c.thumbnail((180, 120))
    buf = io.BytesIO()
    c.save(buf, format="PNG")
    return _b64(buf.getvalue())


def write_gallery(lib: ExperienceLibrary, records: list[dict], report: dict, path: Path) -> None:
    recs = {r["id"]: r for r in records}
    out = [f"<html><head><meta charset='utf-8'><style>{CSS}</style><title>B1 gallery</title></head><body>",
           "<h1>B1: learned shapes and styles</h1>",
           f"<p>Built from {len(report['papers'])} papers (k = {lib.meta.get('k')}). "
           f"Skipped: {html.escape(json.dumps(report.get('skipped', {})))}</p>"]

    out.append("<h2>Styles</h2><p class='small'>Colors are measured on the author figure: the fill is the "
               "dominant color inside each box, the line color the outline pixels farthest from both fill and "
               "background. Thin outlines in JPEG or heavily downscaled figures come out lighter than drawn; "
               "fills are reliable.</p><table><tr><th>id</th><th>main colors / swatches by role</th><th>style form</th>"
               "<th>sources</th></tr>")
    for st in lib.active("style"):
        pal = st.payload["palette"]
        sws = pal.get("swatches", {})
        roles = "".join(
            f"<div><span class='sw' style='background:{v['fill']};border:2px solid {v.get('stroke') or v['fill']}'>"
            f"</span>{html.escape(r)} fill {v['fill']} / line {v.get('stroke') or '-'}</div>"
            for r, v in sws.items()) or "".join(
            f"<div><span class='sw' style='background:{c}'></span>{html.escape(r)} {c}</div>"
            for r, c in pal.get("roles", {}).items())
        cols = "".join(f"<span class='sw' style='background:{c}' title='{s}'></span>"
                       for c, s in zip(pal.get("colors", []), pal.get("shares", [])))
        out.append(f"<tr><td>{st.id}</td><td>{cols}<br>{roles}</td>"
                   f"<td><pre>{html.escape(json.dumps(st.payload['params'], indent=1))}</pre></td>"
                   f"<td>{', '.join(st.payload['sources'])}</td></tr>")
    out.append("</table>")

    out.append("<h2>Learned shapes (admitted)</h2>")
    shapes = lib.active("shape")
    if not shapes:
        out.append("<p class='small'>none admitted yet</p>")
    for sh in shapes:
        crops = []
        for pid in sh.payload["sources"]:
            r = recs.get(pid)
            if not r:
                continue
            for s in r["shapes"]:
                if s["decision"] == "new":
                    for bb in s["examples"][:2]:
                        crops.append(f"<img src='{_crop_b64(r['gt_image'], bb)}' title='{pid}'>")
        out.append(f"<div class='row'><div><b>{sh.id}</b><br><img src='{shape_preview(sh.payload['def'])}'>"
                   f"<div class='small'>support {sh.support}</div></div>{''.join(crops[:6])}</div>")

    out.append("<h2>Per-paper shape decisions</h2><table><tr><th>paper</th><th>shape</th><th>rendered</th>"
               "<th>crop</th><th>decision</th><th>own score</th><th>best built-in</th></tr>")
    for r in records:
        if r.get("status") != "ok":
            out.append(f"<tr><td>{r['id']}</td><td colspan=6>{r.get('status')}</td></tr>")
            continue
        for s in r["shapes"]:
            bb = s["examples"][0]
            out.append(
                f"<tr><td>{r['id']}</td><td>{html.escape(s['name'])}</td>"
                f"<td><img src='{shape_preview(s['def'])}'></td><td><img src='{_crop_b64(r['gt_image'], bb)}'></td>"
                f"<td>{s['decision']} {html.escape(str(s['resolved']))}</td>"
                f"<td>{s['score']['median_total']:.2f} (IoU {s['score']['median']:.2f})</td>"
                f"<td>{s['best_builtin']['name']} {s['best_builtin']['median_total']:.2f}</td></tr>")
    out.append("</table>")

    out.append("<h2>Conventions</h2><table><tr><th>type</th><th>role</th><th>shape</th><th>support</th></tr>")
    for c in lib.active("convention"):
        p = c.payload
        prev = BUILTIN.get(p["shape"].split(":", 1)[-1]) if p["shape"].startswith("builtin:") \
            else lib.entries[p["shape"]].payload["def"] if p["shape"] in lib.entries else None
        img = f"<img src='{shape_preview(prev, 90, 44)}'>" if prev else ""
        out.append(f"<tr><td>{p['type']}</td><td>{p['role']}</td><td>{p['shape']} {img}</td>"
                   f"<td>{p['support']}</td></tr>")
    out.append("</table><h2>Unsupported structures (gap log)</h2><table>")
    for k, v in list(lib.meta.get("unsupported", {}).items())[:40]:
        out.append(f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>")
    out.append("</table></body></html>")
    path.write_text("\n".join(out), encoding="utf-8")


def write_compare(samples, conds: list[str], run_root: Path, out_dir: Path, seed: int = 0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    letters = "ABCDEFGHIJ"
    key: dict = {}
    rows_blind, rows_named = [], []
    with (out_dir / "annotation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["paper_id", "figure"] + [d for d, _ in DEFECTS] + ["notes"])
        for s in samples:
            rng = random.Random(int(hashlib.sha256(f"{seed}:{s.id}".encode()).hexdigest()[:8], 16))
            order = list(conds)
            rng.shuffle(order)
            key[s.id] = {letters[i]: c for i, c in enumerate(order)}
            gt = f"<div><div class='small'>author figure</div><img class='fig' src='{_img_b64(s.gt_image)}'></div>" \
                if s.gt_image and Path(s.gt_image).exists() else ""
            cells_b, cells_n = [], []
            for i, c in enumerate(order):
                p = run_root / c / "samples" / s.id / "first.png"
                img = f"<img class='fig' src='{_img_b64(str(p))}'>" if p.exists() else "<i>missing</i>"
                cells_b.append(f"<div><b>{letters[i]}</b><br>{img}</div>")
                w.writerow([s.id, letters[i]] + [""] * len(DEFECTS) + [""])
            for c in conds:
                p = run_root / c / "samples" / s.id / "first.png"
                img = f"<img class='fig' src='{_img_b64(str(p))}'>" if p.exists() else "<i>missing</i>"
                cells_n.append(f"<div><b>{html.escape(c)}</b><br>{img}</div>")
            head = f"<h2>{html.escape(s.id)} <span class='small'>{html.escape(s.category)}</span></h2>"
            rows_blind.append(head + f"<div class='row'>{gt}{''.join(cells_b)}</div>")
            rows_named.append(head + f"<div class='row'>{gt}{''.join(cells_n)}</div>")
    legend = "<p class='small'>" + "; ".join(f"{d}: {t}" for d, t in DEFECTS) + "</p>"
    for name, rows in (("compare.html", rows_blind), ("compare_named.html", rows_named)):
        (out_dir / name).write_text(
            f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>"
            f"<h1>{'Blind comparison' if name == 'compare.html' else 'Named comparison'}</h1>{legend}"
            + "".join(rows) + "</body></html>", encoding="utf-8")
    (out_dir / "key.json").write_text(json.dumps(key, indent=1))


# ---------------------------------------------------------------------------
# B1 asset gallery
# ---------------------------------------------------------------------------
def _png_b64(png: bytes | None) -> str:
    return _b64(png) if png else ""


def write_asset_gallery(lib: ExperienceLibrary, records: list[dict], cache, report: dict, path: Path) -> None:
    """What B1 learned and why: every admitted asset next to the crops it came from,
    then every attempted element with its route, scores and outcome."""
    from ..assets.reconstruct import candidate_png
    recs = {r["id"]: r for r in records}
    out = [f"<html><head><meta charset='utf-8'><style>{CSS}</style><title>B1 assets</title></head><body>",
           "<h1>B1: learned assets</h1>",
           f"<p class='small'>{html.escape(json.dumps({k: report.get(k) for k in ('assets', 'routes', 'outcomes')}))}</p>",
           "<h2>Admitted assets</h2><table><tr><th>id</th><th>rendering</th><th>from (human crops)</th>"
           "<th>concept / placement / mode</th><th>fidelity</th><th>sources</th></tr>"]
    for a in lib.active("asset"):
        p = a.payload
        cand = {"glyph": p.get("glyph"), "template": p.get("template"), "slots": p.get("slots", {}),
                "gen_model": p.get("gen_model"), "gen_size": p.get("gen_size")}
        png = candidate_png(cand, p["mode"], cache, (150, 110))
        crops = []
        for ex in p.get("examples", [])[:4]:
            r = recs.get(ex["paper"])
            if r and r.get("gt_image"):
                crops.append(f"<img src='{_crop_b64(r['gt_image'], ex['bbox'])}' title='{ex['paper']}'>")
        extra = f"<br><span class='small'>{html.escape(p.get('template', ''))}</span>" if p["mode"] == "raster" else ""
        out.append(f"<tr><td>{a.id}</td><td><img style='max-width:180px;max-height:140px' src='{_png_b64(png)}'></td><td>{''.join(crops)}</td>"
                   f"<td>{p['concept']} / {p['placement']} / {p['mode']}{extra}</td>"
                   f"<td>{json.dumps(p.get('fidelity'))}</td><td>{', '.join(p['sources'])}</td></tr>")
    out.append("</table><h2>All attempted elements</h2><table><tr><th>paper</th><th>crop</th>"
               "<th>concept</th><th>route (p raster)</th><th>attempts: metric / judge</th><th>outcome</th></tr>")
    for r in records:
        for v in r.get("visuals", []):
            atts = "; ".join(f"{a['mode']}: {a.get('metric', {}).get('score', '-')} / "
                             f"{a.get('judge', {}).get('score', '-')}" for a in v.get("attempts", []))
            rt = v.get("route", {})
            out.append(f"<tr><td>{r['id']}</td><td><img src='{_crop_b64(r['gt_image'], v['bbox'])}'></td>"
                       f"<td>{v['concept']}<br><span class='small'>{html.escape(v.get('description', ''))}</span></td>"
                       f"<td>{rt.get('route', v.get('skipped', '-'))} ({rt.get('p_raster', '-')})</td>"
                       f"<td>{html.escape(atts)}</td><td>{v.get('accepted') or 'rejected'}</td></tr>")
    out.append("</table><h2>Not captured (gap log)</h2><ul>")
    for r in records:
        for u in r.get("unsupported", []):
            out.append(f"<li>{r['id']}: {html.escape(u)}</li>")
    out.append("</ul></body></html>")
    path.write_text("\n".join(out), encoding="utf-8")
