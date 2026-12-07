"""Rendering: realized scene -> draw list -> SVG and PNG.

Both outputs are emitted from the same draw list, so the PNG used for evaluation
and the SVG that is delivered have identical geometry. The PNG renderer is pure
Pillow, so it runs the same way on Windows, macOS and Linux.
"""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw

from .config import CONTAINER_COLORS, EDGE_COLOR, ROLE_PALETTE, TEXT_COLOR, Config
from .glyph import GlyphError, compile_glyph
from .realize import Realized, asset_layout
from .shapes import resolve as resolve_shape
from .textfit import FontBook


def tint(hex_color: str, amount: float) -> str:
    """Mix a color with white; amount=0.85 keeps 15% of the color."""
    if not (isinstance(hex_color, str) and hex_color.startswith("#") and len(hex_color) == 7):
        return hex_color
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    mix = lambda c: int(round(c + (255 - c) * amount))  # noqa: E731
    return "#{:02X}{:02X}{:02X}".format(mix(r), mix(g), mix(b))


def _token_color(token: str, fill: str, stroke: str, for_stroke: bool = False) -> str:
    if token == "main":
        return stroke if for_stroke else fill
    if token == "stroke":
        return stroke
    if token == "light":
        return tint(stroke, 0.85)
    if token == "white":
        return "#FFFFFF"
    return "none"


def _shift_svg(d: str, dx: float, dy: float) -> str:
    out = []
    for tok in d.split(" "):
        cmd = tok[0] if tok and tok[0].isalpha() else ""
        body = tok[1:] if cmd else tok
        if body and "," in body:
            x, y = body.split(",")
            body = f"{float(x) + dx:.2f},{float(y) + dy:.2f}"
        out.append(cmd + body)
    return " ".join(out)


def prov_string(prov: dict) -> str:
    return ";".join(k + ":" + ",".join(v) for k, v in sorted(prov.items()))


def _colors(e) -> tuple[str, str]:
    if e.is_container:
        fill, stroke = CONTAINER_COLORS
    else:
        fill, stroke = ROLE_PALETTE.get(e.role, ROLE_PALETTE["other"])
    if e.type == "text":
        fill, stroke = "none", "none"
    return e.style.get("fill", fill), e.style.get("stroke", stroke)


def build_drawlist(rz: Realized, fonts: FontBook, cfg: Config, annotate_ids: bool = False) -> list[dict]:
    s = rz.scene
    items: list[dict] = []
    order = sorted(s.el.values(), key=lambda e: (0 if e.is_container else 1, s.depth(e.id), e.id))
    containers = [e for e in order if e.is_container]
    leaves = [e for e in order if not e.is_container]

    def shape(e) -> dict:
        fill, stroke = _colors(e)
        emph = bool(e.style.get("emphasis", False))
        sw = float(e.style.get("stroke_width", 2.6 if emph else 1.4))
        dash = bool(e.style.get("dash", e.is_container and e.type == "group"))
        base = {"id": e.id, "x": e.x, "y": e.y, "w": e.w, "h": e.h, "fill": fill,
                "stroke": stroke, "sw": sw, "dash": dash}
        if e.is_container:
            return {**base, "kind": "rect", "r": float(e.style.get("radius", 10.0))}
        sd, params = resolve_shape(s, e)
        if sd is None:
            return {**base, "kind": "rect", "r": 0.0}
        parts = []
        for part in sd.geometry(e.w, e.h, params):
            pf = _token_color(part["fill"], fill, stroke)
            ps = _token_color(part["stroke"], fill, stroke, for_stroke=True)
            subs = [{"points": [(e.x + px, e.y + py) for px, py in sp["points"]],
                     "closed": sp["closed"],
                     "svg": _shift_svg(sp["svg"], e.x, e.y)} for sp in part["subpaths"]]
            parts.append({"fill": pf, "stroke": ps, "subpaths": subs})
        return {**base, "kind": "path", "parts": parts}

    def text(e) -> dict | None:
        t = rz.texts.get(e.id)
        if not t:
            return None
        color = e.style.get("text_color", TEXT_COLOR)
        lh = FontBook.line_height(t["size"])
        asc, desc = fonts.metrics(t["size"], t["bold"])
        lead = (lh - (asc + desc)) / 2
        if t["kind"] == "title":
            top = e.y + 6
            return {"kind": "text", "id": e.id, "lines": t["lines"], "size": t["size"],
                    "bold": True, "color": color, "anchor": "start",
                    "x": e.x + cfg.text_hpad, "baselines": [top + lead + asc]}
        block_h = len(t["lines"]) * lh
        cx, cy = e.cx, e.cy
        if t.get("box"):
            bx, by, bw, bh = t["box"]
            cx, cy = bx + bw / 2, by + bh / 2
        if t["kind"] == "caption":
            top = e.bottom - cfg.text_vpad - block_h
        else:
            top = cy - block_h / 2
        bases = [top + i * lh + lead + asc for i in range(len(t["lines"]))]
        return {"kind": "text", "id": e.id, "lines": t["lines"], "size": t["size"],
                "bold": t["bold"], "color": color, "anchor": "middle", "x": cx,
                "baselines": bases}

    for e in containers:
        items.append(shape(e))
        t = text(e)
        if t:
            items.append(t)
    for x in sorted(s.edges, key=lambda x: x.id):
        r = rz.routes.get(x.id)
        if not r:
            continue
        items.append({"kind": "poly", "id": x.id, "points": r["points"],
                      "color": x.style.get("color", EDGE_COLOR),
                      "width": float(x.style.get("width", cfg.edge_width)),
                      "dash": bool(x.style.get("dash", False)),
                      "arrow": x.style.get("arrow", "end")})
        if x.label:
            size = 12
            w = fonts.width(x.label, size)
            asc, _ = fonts.metrics(size)
            lx, ly = r["label_at"]
            items.append({"kind": "rect", "id": f"{x.id}-lbg", "x": lx - w / 2 - 3,
                          "y": ly - 9, "w": w + 6, "h": 18, "fill": "#FFFFFF",
                          "stroke": "none", "sw": 0, "dash": False, "r": 3})
            items.append({"kind": "text", "id": f"{x.id}-lbl", "lines": [x.label], "size": size,
                          "bold": False, "color": "#424242", "anchor": "middle", "x": lx,
                          "baselines": [ly - 9 + (18 - asc) / 2 + asc - 1]})
    for e in leaves:
        lay = asset_layout(s, e, cfg)
        if lay is not None:
            if lay["frame"]:
                items.append(shape(e))
            v = e.visual
            if v.get("mode") == "raster":
                gx, gy, gw, gh = lay["glyph"]
                items.append({"kind": "image", "id": e.id, "path": v["asset_path"],
                              "x": gx, "y": gy, "w": gw, "h": gh})
            else:
                try:
                    items.extend(compile_glyph(s.meta["glyphs"][v["asset"]], v.get("params"),
                                               lay["glyph"], eid=e.id))
                except GlyphError:
                    pass
            t = text(e)
            if t:
                items.append(t)
            continue
        if e.type == "visual":
            fill, stroke = _colors(e)
            asset = e.visual.get("asset_path")
            items.append({"kind": "rect", "id": e.id, "x": e.x, "y": e.y, "w": e.w, "h": e.h,
                          "fill": "#FFFFFF", "stroke": stroke, "sw": 1.2,
                          "dash": not asset, "r": 7})
            cap_h = FontBook.line_height(cfg.font_size) + 2 * cfg.text_vpad if e.label else 0
            ix, iy, iw, ih = e.x + 6, e.y + 6, e.w - 12, e.h - 12 - cap_h
            if asset and Path(asset).exists():
                items.append({"kind": "image", "id": e.id, "path": asset,
                              "x": ix, "y": iy, "w": iw, "h": ih})
            else:
                concept = e.visual.get("concept") or e.label or "image"
                ph = fonts.truncate(f"[{concept}]", max(10.0, iw - 4), 11)
                items.append({"kind": "text", "id": f"{e.id}-ph", "lines": [ph],
                              "size": 11, "bold": False, "color": "#9E9E9E",
                              "anchor": "middle", "x": e.cx,
                              "baselines": [iy + ih / 2 + 4]})
        else:
            items.append(shape(e))
        t = text(e)
        if t:
            items.append(t)
    if annotate_ids:
        for e in sorted(s.el.values(), key=lambda e: e.id):
            w = fonts.width(e.id, 10) + 6
            items.append({"kind": "rect", "id": f"{e.id}-tag", "x": e.x, "y": e.y - 13,
                          "w": w, "h": 13, "fill": "#263238", "stroke": "none", "sw": 0,
                          "dash": False, "r": 2})
            items.append({"kind": "text", "id": f"{e.id}-tagt", "lines": [e.id], "size": 10,
                          "bold": False, "color": "#FFFFFF", "anchor": "start",
                          "x": e.x + 3, "baselines": [e.y - 3]})
    return items


# ---------------------------------------------------------------------------
def _arrowhead(p_from, p_to, length, half_w):
    dx, dy = p_to[0] - p_from[0], p_to[1] - p_from[1]
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    bx, by = p_to[0] - ux * length, p_to[1] - uy * length
    return [p_to, (bx - uy * half_w, by + ux * half_w), (bx + uy * half_w, by - ux * half_w)]


def to_svg(rz: Realized, fonts: FontBook, cfg: Config) -> str:
    W, H = rz.scene.canvas["w"], rz.scene.canvas["h"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:g}" height="{H:g}" '
           f'viewBox="0 0 {W:g} {H:g}">']
    if cfg.embed_font_in_svg:
        reg = base64.b64encode(Path(cfg.font_regular).read_bytes()).decode()
        bold = base64.b64encode(Path(cfg.font_bold).read_bytes()).decode()
        out.append("<style>@font-face{font-family:'FigFont';src:url(data:font/ttf;base64,"
                   f"{reg})}}@font-face{{font-family:'FigFont';font-weight:bold;"
                   f"src:url(data:font/ttf;base64,{bold})}}</style>")
        family = "FigFont"
    else:
        family = "DejaVu Sans, Verdana, sans-serif"
    out.append(f'<rect x="0" y="0" width="{W:g}" height="{H:g}" fill="#FFFFFF"/>')
    s = rz.scene
    for it in build_drawlist(rz, fonts, cfg):
        k = it["kind"]
        eid = escape(it["id"])
        meta = ""
        if it["id"] in s.el:
            e = s.el[it["id"]]
            meta = (f' data-type="{e.type}" data-role="{e.role}"'
                    f' data-shape="{escape(e.shape)}"'
                    f' data-prov="{escape(prov_string(e.prov))}"')
        if k in ("rect", "ellipse"):
            dash = ' stroke-dasharray="6 4"' if it["dash"] else ""
            stroke = it["stroke"] if it["sw"] > 0 else "none"
            if k == "rect":
                out.append(f'<rect id="{eid}"{meta} x="{it["x"]:g}" y="{it["y"]:g}" '
                           f'width="{it["w"]:g}" height="{it["h"]:g}" rx="{it["r"]:g}" '
                           f'fill="{it["fill"]}" stroke="{stroke}" stroke-width="{it["sw"]:g}"{dash}/>')
            else:
                out.append(f'<ellipse id="{eid}"{meta} cx="{it["x"] + it["w"] / 2:g}" '
                           f'cy="{it["y"] + it["h"] / 2:g}" rx="{it["w"] / 2:g}" ry="{it["h"] / 2:g}" '
                           f'fill="{it["fill"]}" stroke="{stroke}" stroke-width="{it["sw"]:g}"{dash}/>')
        elif k == "path":
            dash = ' stroke-dasharray="6 4"' if it["dash"] else ""
            first = True
            for part in it["parts"]:
                dstr = " ".join(sp["svg"] for sp in part["subpaths"])
                idattr = f' id="{eid}"{meta}' if first else ""
                first = False
                out.append(f'<path{idattr} d="{dstr}" fill="{part["fill"]}" '
                           f'stroke="{part["stroke"] if it["sw"] > 0 else "none"}" '
                           f'stroke-width="{it["sw"]:g}" stroke-linejoin="round"{dash}/>')
        elif k == "poly":
            pts = " ".join(f"{x:g},{y:g}" for x, y in it["points"])
            dash = ' stroke-dasharray="6 4"' if it["dash"] else ""
            out.append(f'<polyline id="{eid}" points="{pts}" fill="none" stroke="{it["color"]}" '
                       f'stroke-width="{it["width"]:g}"{dash}/>')
            heads = []
            if it["arrow"] in ("end", "both"):
                heads.append(_arrowhead(it["points"][-2], it["points"][-1], cfg.arrow_len, cfg.arrow_half_w))
            if it["arrow"] in ("start", "both"):
                heads.append(_arrowhead(it["points"][1], it["points"][0], cfg.arrow_len, cfg.arrow_half_w))
            for hd in heads:
                p = " ".join(f"{x:g},{y:g}" for x, y in hd)
                out.append(f'<polygon points="{p}" fill="{it["color"]}"/>')
        elif k == "text":
            weight = ' font-weight="bold"' if it["bold"] else ""
            anchor = "middle" if it["anchor"] == "middle" else "start"
            spans = "".join(f'<tspan x="{it["x"]:g}" y="{b:g}">{escape(l)}</tspan>'
                            for l, b in zip(it["lines"], it["baselines"]))
            out.append(f'<text font-family="{family}" font-size="{it["size"]}"{weight} '
                       f'fill="{it["color"]}" text-anchor="{anchor}">{spans}</text>')
        elif k == "image":
            data = base64.b64encode(Path(it["path"]).read_bytes()).decode()
            out.append(f'<image x="{it["x"]:g}" y="{it["y"]:g}" width="{it["w"]:g}" '
                       f'height="{it["h"]:g}" preserveAspectRatio="xMidYMid meet" '
                       f'href="data:image/png;base64,{data}"/>')
    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------------------
def _dashed(draw, p0, p1, fill, width, dash=6.0, gap=4.0):
    (x0, y0), (x1, y1) = p0, p1
    n = math.hypot(x1 - x0, y1 - y0)
    if n == 0:
        return
    ux, uy = (x1 - x0) / n, (y1 - y0) / n
    t = 0.0
    while t < n:
        t2 = min(t + dash, n)
        draw.line([(x0 + ux * t, y0 + uy * t), (x0 + ux * t2, y0 + uy * t2)], fill=fill, width=width)
        t = t2 + gap


def to_png(rz: Realized, fonts: FontBook, cfg: Config, annotate_ids: bool = False) -> bytes:
    k = cfg.png_scale * cfg.supersample
    W, H = rz.scene.canvas["w"], rz.scene.canvas["h"]
    img = Image.new("RGB", (int(round(W * k)), int(round(H * k))), "#FFFFFF")
    d = ImageDraw.Draw(img)
    S = lambda v: v * k  # noqa: E731
    for it in build_drawlist(rz, fonts, cfg, annotate_ids):
        kind = it["kind"]
        if kind in ("rect", "ellipse"):
            box = [S(it["x"]), S(it["y"]), S(it["x"] + it["w"]), S(it["y"] + it["h"])]
            fill = None if it["fill"] == "none" else it["fill"]
            outline = None if (it["stroke"] == "none" or it["sw"] <= 0) else it["stroke"]
            width = max(1, int(round(S(it["sw"]))))
            if kind == "ellipse":
                d.ellipse(box, fill=fill, outline=None if it["dash"] else outline, width=width)
            else:
                d.rounded_rectangle(box, radius=S(it.get("r", 0)), fill=fill,
                                    outline=None if it["dash"] else outline, width=width)
            if it["dash"] and outline:
                x0, y0, x1, y1 = box
                for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                             ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
                    _dashed(d, a, b, outline, width, S(6), S(4))
        elif kind == "path":
            width = max(1, int(round(S(it["sw"]))))
            for part in it["parts"]:
                for sp in part["subpaths"]:
                    pts = [(S(x), S(y)) for x, y in sp["points"]]
                    if sp["closed"] and part["fill"] != "none" and len(pts) >= 3:
                        d.polygon(pts, fill=part["fill"])
                    if part["stroke"] == "none" or it["sw"] <= 0:
                        continue
                    seq = pts + [pts[0]] if sp["closed"] else pts
                    if it["dash"]:
                        for a, b in zip(seq, seq[1:]):
                            _dashed(d, a, b, part["stroke"], width, S(6), S(4))
                    else:
                        d.line(seq, fill=part["stroke"], width=width, joint="curve")
        elif kind == "poly":
            pts = [(S(x), S(y)) for x, y in it["points"]]
            width = max(1, int(round(S(it["width"]))))
            for a, b in zip(pts, pts[1:]):
                if it["dash"]:
                    _dashed(d, a, b, it["color"], width, S(6), S(4))
                else:
                    d.line([a, b], fill=it["color"], width=width)
            if it["arrow"] in ("end", "both"):
                d.polygon(_arrowhead(pts[-2], pts[-1], S(cfg.arrow_len), S(cfg.arrow_half_w)), fill=it["color"])
            if it["arrow"] in ("start", "both"):
                d.polygon(_arrowhead(pts[1], pts[0], S(cfg.arrow_len), S(cfg.arrow_half_w)), fill=it["color"])
        elif kind == "text":
            font = fonts.font(it["size"] * k, it["bold"])
            anchor = "ms" if it["anchor"] == "middle" else "ls"
            for line, base in zip(it["lines"], it["baselines"]):
                d.text((S(it["x"]), S(base)), line, font=font, fill=it["color"], anchor=anchor)
        elif kind == "image":
            src = Image.open(it["path"]).convert("RGBA")
            bw, bh = S(it["w"]), S(it["h"])
            r = min(bw / src.width, bh / src.height)
            src = src.resize((max(1, int(src.width * r)), max(1, int(src.height * r))), Image.LANCZOS)
            ox = int(S(it["x"]) + (bw - src.width) / 2)
            oy = int(S(it["y"]) + (bh - src.height) / 2)
            img.paste(src, (ox, oy), src)
    out_size = (int(round(W * cfg.png_scale)), int(round(H * cfg.png_scale)))
    if cfg.supersample > 1:
        img = img.resize(out_size, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()
