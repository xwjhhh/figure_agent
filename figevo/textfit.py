"""Deterministic text measurement with pinned font files."""

from __future__ import annotations

from PIL import ImageFont


class FontBook:
    def __init__(self, regular: str, bold: str):
        self.paths = {False: regular, True: bold}
        self._cache: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}

    def font(self, size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
        key = (max(1, int(round(size))), bool(bold))
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(self.paths[key[1]], key[0])
        return self._cache[key]

    def width(self, text: str, size: float, bold: bool = False) -> float:
        if not text:
            return 0.0
        return float(self.font(size, bold).getlength(text))

    @staticmethod
    def line_height(size: float) -> float:
        return round(size * 1.25, 2)

    def metrics(self, size: float, bold: bool = False) -> tuple[float, float]:
        asc, desc = self.font(size, bold).getmetrics()
        return float(asc), float(desc)

    # ---- wrapping and fitting -------------------------------------------------
    def wrap(self, text: str, max_w: float, size: float, bold: bool = False) -> list[str]:
        return self._wrap(text, max_w, size, bold)[0]

    def _wrap(self, text: str, max_w: float, size: float, bold: bool) -> tuple[list[str], bool]:
        out: list[str] = []
        broke = False
        for para in text.split("\n"):
            lines, b = self._wrap_para(para, max_w, size, bold)
            out.extend(lines)
            broke = broke or b
        return (out or [""]), broke

    @staticmethod
    def _tokens(text: str) -> list[tuple[str, str]]:
        """Split into (token, joiner) pairs; hyphens are break opportunities."""
        toks: list[tuple[str, str]] = []
        for w in text.split():
            parts = w.split("-")
            for i, p in enumerate(parts):
                last = i == len(parts) - 1
                toks.append((p + ("" if last else "-"), " " if last else ""))
        return toks

    def _wrap_para(self, text: str, max_w: float, size: float, bold: bool) -> tuple[list[str], bool]:
        toks = self._tokens(text)
        if not toks:
            return [""], False
        lines: list[str] = []
        cur, cur_join, broke = "", "", False
        for tok, join in toks:
            cand = tok if not cur else f"{cur}{cur_join}{tok}"
            if self.width(cand, size, bold) <= max_w:
                cur, cur_join = cand, join
                continue
            if cur:
                lines.append(cur)
                cur = ""
            if self.width(tok, size, bold) <= max_w:
                cur, cur_join = tok, join
            else:  # last resort: break an over-long token by characters
                broke = True
                piece = ""
                for ch in tok:
                    if not piece or self.width(piece + ch, size, bold) <= max_w:
                        piece += ch
                    else:
                        lines.append(piece)
                        piece = ch
                cur, cur_join = piece, join
        if cur:
            lines.append(cur)
        return lines, broke

    def block_size(self, lines: list[str], size: float, bold: bool = False) -> tuple[float, float]:
        w = max((self.width(l, size, bold) for l in lines), default=0.0)
        return w, len(lines) * self.line_height(size)

    def fit(self, text: str, box_w: float, box_h: float, pref: int, min_size: int,
            bold: bool = False, wrap: bool = True) -> dict:
        """Largest size in [min_size, pref] at which ``text`` fits the box.

        Returns {"lines", "size", "overflow", "w", "h"}; at ``min_size`` the text is
        returned even if it still overflows (overflow=True).
        """
        box_w = max(1.0, box_w)
        for size in range(int(pref), int(min_size) - 1, -1):
            lines, broke = self._wrap(text, box_w, size, bold) if wrap else ([text], False)
            if broke:  # a word had to be split mid-word: try a smaller size instead
                continue
            w, h = self.block_size(lines, size, bold)
            if w <= box_w + 0.01 and h <= box_h + 0.01:
                return {"lines": lines, "size": size, "overflow": False, "w": w, "h": h}
        size = int(min_size)
        lines = self.wrap(text, box_w, size, bold) if wrap else [text]
        w, h = self.block_size(lines, size, bold)
        return {"lines": lines, "size": size, "overflow": True, "w": w, "h": h}

    def truncate(self, text: str, max_w: float, size: float, bold: bool = False) -> str:
        if self.width(text, size, bold) <= max_w:
            return text
        ell = "…"
        out = text
        while out and self.width(out + ell, size, bold) > max_w:
            out = out[:-1]
        return out.rstrip() + ell
