"""Image generation for raster assets, behind one small interface, with a cache.

Raster assets are prompt *templates* with slots; filling the slots for a new paper
gives a prompt. Image models are not deterministic, so every image is cached under
the hash of (model, prompt, seed, size); replay (including counterfactual replay)
reads the cache and never calls the model again.

Implementations
  HttpImageGen   OpenAI-compatible /images/generations endpoint (also many proxies);
                 adapt ``_request`` if your service differs
  MockImageGen   deterministic offline stand-in (tests)
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
from pathlib import Path

import requests
from PIL import Image, ImageDraw


# sizes most image APIs accept; the closest aspect ratio is used
SIZES = ((1024, 1024), (1536, 1024), (1024, 1536))


def pick_size(w: float, h: float) -> tuple[int, int]:
    import math
    a = math.log(max(1e-6, w) / max(1e-6, h))
    return min(SIZES, key=lambda s: (abs(math.log(s[0] / s[1]) - a), s))


class ImageGen:
    model: str = "?"

    def generate(self, prompt: str, size: tuple[int, int], seed: int) -> bytes:  # pragma: no cover
        raise NotImplementedError


class HttpImageGen(ImageGen):
    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1",
                 api_key_env: str = "OPENAI_API_KEY", timeout: float = 300.0):
        self.model = model
        self.url = base_url.rstrip("/") + "/images/generations"
        self.key = os.environ.get(api_key_env, "")
        self.timeout = timeout

    def _request(self, prompt: str, size: tuple[int, int], seed: int) -> dict:
        w, h = size
        body = {"model": self.model, "prompt": prompt, "n": 1, "size": f"{w}x{h}"}
        if seed is not None:
            body["seed"] = seed  # ignored by services without seeds; the cache keeps replay exact
        r = requests.post(self.url, headers={"Authorization": f"Bearer {self.key}"},
                          json=body, timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"image API HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def generate(self, prompt: str, size: tuple[int, int], seed: int) -> bytes:
        data = self._request(prompt, size, seed)["data"][0]
        if data.get("b64_json"):
            return _to_png(base64.b64decode(data["b64_json"]))
        if data.get("url"):
            return _to_png(requests.get(data["url"], timeout=self.timeout).content)
        raise RuntimeError("image API returned neither b64_json nor url")


class MockImageGen(ImageGen):
    """Draws a deterministic picture from the prompt; hex colors in the prompt are used."""
    model = "mock-image"

    def __init__(self):
        self.calls = 0

    def generate(self, prompt: str, size: tuple[int, int], seed: int) -> bytes:
        self.calls += 1
        h = int(hashlib.sha256(f"{prompt}|{seed}".encode()).hexdigest()[:8], 16)
        cols = re.findall(r"#[0-9A-Fa-f]{6}", prompt) or ["#4A90D9", "#E07B39", "#43A047"]
        w, hh = size
        img = Image.new("RGB", (w, hh), "#FFFFFF")
        d = ImageDraw.Draw(img)
        n = 6 + h % 5
        for k in range(n):
            x0 = (h >> (k % 16)) % max(1, w // 2)
            y0 = (h >> ((k + 3) % 16)) % max(1, hh // 2)
            d.ellipse([x0, y0, x0 + w // 2, y0 + hh // 2], fill=cols[k % len(cols)])
        return _to_png_img(img)


def _to_png(raw: bytes) -> bytes:
    return _to_png_img(Image.open(io.BytesIO(raw)).convert("RGB"))


def _to_png_img(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class ImageCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(model: str, prompt: str, seed: int, size: tuple[int, int]) -> str:
        blob = json.dumps([model, prompt, seed, list(size)], ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:20]

    def path(self, key: str) -> Path:
        return self.root / f"{key}.png"

    def get_or_make(self, gen: ImageGen | None, model: str, prompt: str, seed: int,
                    size: tuple[int, int]) -> Path | None:
        k = self.key(model, prompt, seed, size)
        p = self.path(k)
        if p.exists():
            return p
        if gen is None:
            return None
        p.write_bytes(gen.generate(prompt, size, seed))
        (self.root / f"{k}.json").write_text(json.dumps(
            {"model": model, "prompt": prompt, "seed": seed, "size": list(size)}, ensure_ascii=False))
        return p


def fill_template(template: str, slots: dict) -> str:
    """Replace {slot} markers; unknown markers are left as they are."""
    out = template
    for k, v in sorted(slots.items()):
        out = out.replace("{" + k + "}", str(v))
    return out


def materialize(scene, gen: ImageGen | None, cache: ImageCache | None, model: str | None = None) -> list[str]:
    """Give every raster asset in the scene an image file (cached).

    Elements whose image cannot be produced fall back to their plain box (their
    visual is cleared) and are returned, so the figure never shows a placeholder.
    """
    missing = []
    for e in sorted(scene.el.values(), key=lambda e: e.id):
        v = e.visual or {}
        if v.get("mode") != "raster" or not v.get("prompt"):
            continue
        size = tuple(v.get("gen_size", [512, 512]))
        path = None
        if cache is not None:
            path = cache.get_or_make(gen, model or (gen.model if gen else v.get("gen_model", "?")),
                                     v["prompt"], int(v.get("seed", 0)), size)
        if path is None:
            missing.append(e.id)
            e.visual = {"mode": "vector"}
            continue
        e.visual["asset_path"] = str(path)
    return missing
