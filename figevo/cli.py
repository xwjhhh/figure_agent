"""Shared command-line options for the scripts."""

from __future__ import annotations

from pathlib import Path

from .imagegen import HttpImageGen, ImageCache, MockImageGen

MODEL_HELP = ('model spec "provider:model[@base_url][#KEY_ENV]", e.g. anthropic:<id> or '
              'openai:<id>@http://localhost:8000/v1')


def add_image_args(ap) -> None:
    g = ap.add_argument_group("image generation (raster assets)")
    g.add_argument("--image-model", default=None, help='image model id; "mock" for offline tests')
    g.add_argument("--image-base-url", default="https://api.openai.com/v1")
    g.add_argument("--image-key-env", default="OPENAI_API_KEY")
    g.add_argument("--image-cache", default="runs/image_cache",
                   help="shared cache of generated images (keeps replay exact)")


def image_from_args(args):
    cache = ImageCache(Path(args.image_cache))
    if not args.image_model:
        return None, cache
    if args.image_model == "mock":
        return MockImageGen(), cache
    return HttpImageGen(args.image_model, args.image_base_url, args.image_key_env), cache


def add_segmenter_args(ap) -> None:
    g = ap.add_argument_group("segmentation")
    g.add_argument("--segmenter", choices=["sam_api", "components"], default="components",
                   help="sam_api = your SAM service; components = local fallback without a model")
    g.add_argument("--sam-url", default=None, help="SAM endpoint (see assets/segment.py for the format)")
    g.add_argument("--sam-key-env", default="SAM_API_KEY")


def segmenter_from_args(args):
    from .assets.segment import ComponentSegmenter, SamApiSegmenter
    if args.segmenter == "sam_api":
        if not args.sam_url:
            raise SystemExit("--segmenter sam_api needs --sam-url")
        return SamApiSegmenter(args.sam_url, args.sam_key_env)
    return ComponentSegmenter()
