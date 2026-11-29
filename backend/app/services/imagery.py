"""Satellite imagery mosaic from Mapbox raster tiles (needs MAPBOX_TOKEN)."""
from __future__ import annotations

import math
import os

from ..config import CACHE_DIR
from ..geo.projection import metres_per_pixel
from .tiles import Mosaic, build_mosaic, tile_range

CACHE = CACHE_DIR / "mapbox_static_satellite"
TILE = 512  # Static Tiles API, tilesize 512: 512 px covering the standard z/x/y tile


def token() -> str:
    return (os.getenv("MAPBOX_TOKEN") or "").strip()


def choose_zoom(bbox, max_px: int = 16384, min_mpp: float = 0.6, max_zoom: int = 18) -> int:
    lat = (bbox[1] + bbox[3]) / 2
    for z in range(max_zoom, 9, -1):
        if metres_per_pixel(lat, z, TILE) < min_mpp:
            continue
        tx0, ty0, tx1, ty1 = tile_range(bbox, z, TILE)
        if max(tx1 - tx0 + 1, ty1 - ty0 + 1) * TILE <= max_px:
            return z
    return 10


def load_satellite(bbox, progress=None, max_px: int = 16384, tile_filter=None) -> Mosaic | None:
    tk = token()
    if not tk:
        return None
    w, s, e, n = bbox
    pad = 0.001
    bb = (w - pad / max(0.2, math.cos(math.radians(s))), s - pad, e + pad / max(0.2, math.cos(math.radians(n))), n + pad)
    z = choose_zoom(bb, max_px)
    # Static Tiles API (styles/v1). The legacy v4 Raster Tiles endpoint is refused (HTTP 429)
    # for newer Mapbox accounts, while this one serves the same imagery.
    url = "https://api.mapbox.com/styles/v1/mapbox/satellite-v9/tiles/512/{z}/{x}/{y}?access_token=" + tk
    return build_mosaic(
        bb, z, lambda z, x, y: url.format(z=z, x=x, y=y), CACHE, "jpg",
        tile_size=TILE, progress=progress, fill=(70, 90, 60), workers=4, tile_filter=tile_filter,
    )


def tile_source():
    """(url_for(z, x, y), cache_dir, ext, tile_size) for the satellite tiles, or None without a token."""
    tk = token()
    if not tk:
        return None
    url = "https://api.mapbox.com/styles/v1/mapbox/satellite-v9/tiles/512/{z}/{x}/{y}?access_token=" + tk
    return (lambda z, x, y: url.format(z=z, x=x, y=y)), CACHE, "jpg", TILE
