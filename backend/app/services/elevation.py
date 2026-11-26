"""Elevation from AWS Terrain Tiles (Terrarium PNG encoding, no API key).

height = R * 256 + G + B / 256 - 32768   (metres)
https://registry.opendata.aws/terrain-tiles/
"""
from __future__ import annotations

import math

import numpy as np

from ..config import CACHE_DIR
from .tiles import Mosaic, bilinear, build_mosaic, tile_range

TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
CACHE = CACHE_DIR / "terrarium"
MAX_TILES = 196


class Heightmap:
    def __init__(self, mosaic: Mosaic):
        rgb = mosaic.image.astype(np.float64)
        self.h = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768
        # Terrarium encodes ocean as large negatives near some coasts; clamp to sea level.
        self.h = np.maximum(self.h, -50.0)
        self.mosaic = mosaic

    def sample(self, lon, lat) -> np.ndarray:
        px, py = self.mosaic.pixel_of(lon, lat)
        return bilinear(self.h, px, py)


def choose_zoom(bbox) -> int:
    for z in (15, 14, 13, 12):
        tx0, ty0, tx1, ty1 = tile_range(bbox, z)
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) <= MAX_TILES:
            return z
    return 11


def load_heightmap(bbox, progress=None) -> Heightmap:
    w, s, e, n = bbox
    pad_lat = 0.002
    pad_lon = pad_lat / max(0.2, math.cos(math.radians((s + n) / 2)))
    bb = (w - pad_lon, s - pad_lat, e + pad_lon, n + pad_lat)
    z = choose_zoom(bb)
    m = build_mosaic(
        bb, z, lambda z, x, y: TERRARIUM_URL.format(z=z, x=x, y=y), CACHE, "png",
        progress=progress, fill=(128, 0, 0),  # fill decodes to 0 m
    )
    return Heightmap(m)
