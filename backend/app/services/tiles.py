"""Generic slippy-map tile mosaic with on-disk cache and parallel download."""
from __future__ import annotations

import io
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from ..geo.projection import lonlat_to_pixel
from .http import session


class TileError(RuntimeError):
    pass


@dataclass
class Mosaic:
    image: np.ndarray  # (H, W, C) uint8
    zoom: int
    tile_size: int
    origin_px: tuple[int, int]  # global pixel of image[0, 0]

    def pixel_of(self, lon, lat):
        """Image pixel coords (float, pixel centres at +0.5) of lon/lat."""
        gx, gy = lonlat_to_pixel(lon, lat, self.zoom, self.tile_size)
        return gx - self.origin_px[0], gy - self.origin_px[1]


def _safe(url: str) -> str:
    """URL without the query string (never leak access tokens into logs/UI)."""
    return url.split("?")[0]


def _fetch(url: str, path: Path, retries: int = 4) -> bytes | None:
    if path.exists():
        return path.read_bytes()
    last = None
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=30)
        except Exception as ex:  # network hiccup
            last = f"{type(ex).__name__}"
            time.sleep(0.5 * (attempt + 1))
            continue
        if r.status_code == 404:
            return None
        if r.status_code in (401, 403):
            raise TileError(f"Tile server refused access (HTTP {r.status_code}). Check your MAPBOX_TOKEN.")
        if r.status_code == 429:
            last = "HTTP 429 Too Many Requests (rate limited or account not activated)"
            if attempt >= 1:
                break
            time.sleep(1.0)
            continue
        if r.status_code >= 400:
            last = f"HTTP {r.status_code}"
            time.sleep(0.5 * (attempt + 1))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{threading.get_ident()}.part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
        return r.content
    raise TileError(f"Failed to download {_safe(url)}: {last}")


def tile_range(bbox, zoom: int, tile_size: int = 256):
    w, s, e, n = bbox
    x0, y0 = lonlat_to_pixel(w, n, zoom, tile_size)
    x1, y1 = lonlat_to_pixel(e, s, zoom, tile_size)
    tx0, ty0 = int(math.floor(x0 / tile_size)), int(math.floor(y0 / tile_size))
    tx1, ty1 = int(math.floor(x1 / tile_size)), int(math.floor(y1 / tile_size))
    return tx0, ty0, tx1, ty1


def build_mosaic(
    bbox,
    zoom: int,
    url_for: Callable[[int, int, int], str],
    cache_dir: Path,
    ext: str,
    tile_size: int = 256,
    mode: str = "RGB",
    progress: Callable[[float], None] | None = None,
    workers: int = 8,
    fill=(0, 0, 0),
    tile_filter: Callable[[int, int, int], bool] | None = None,
) -> Mosaic:
    tx0, ty0, tx1, ty1 = tile_range(bbox, zoom, tile_size)
    nx, ny = tx1 - tx0 + 1, ty1 - ty0 + 1
    channels = len(mode)
    img = np.empty((ny * tile_size, nx * tile_size, channels), dtype=np.uint8)
    img[:] = np.array(fill, dtype=np.uint8)[:channels]
    jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)
            if tile_filter is None or tile_filter(zoom, tx, ty)]
    done = 0

    failures: list[str] = []
    ok = [0]

    def work(t):
        tx, ty = t
        if len(failures) >= 4 and ok[0] == 0:
            return t, None  # server is refusing everything: stop hammering it
        try:
            data = _fetch(url_for(zoom, tx, ty), cache_dir / str(zoom) / str(tx) / f"{ty}.{ext}")
        except TileError as ex:
            if "refused access" in str(ex):
                raise
            failures.append(str(ex))
            return t, None
        if data is None:
            return t, None
        ok[0] += 1
        im = Image.open(io.BytesIO(data)).convert(mode)
        if im.size != (tile_size, tile_size):
            im = im.resize((tile_size, tile_size), Image.BILINEAR)
        return t, np.asarray(im).reshape(tile_size, tile_size, channels)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (tx, ty), arr in pool.map(work, jobs):
            if arr is not None:
                oy, ox = (ty - ty0) * tile_size, (tx - tx0) * tile_size
                img[oy:oy + tile_size, ox:ox + tile_size] = arr
            done += 1
            if progress:
                progress(done / max(1, len(jobs)))
    if jobs and len(failures) >= 4 and ok[0] == 0:
        raise TileError(f"tile server rejected every request; last error: {failures[-1]}")
    if jobs and len(failures) > max(1, 0.1 * len(jobs)):
        raise TileError(f"{len(failures)} of {len(jobs)} tiles failed; last error: {failures[-1]}")
    return Mosaic(img, zoom, tile_size, (tx0 * tile_size, ty0 * tile_size))


def bilinear(arr: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Sample a 2D float array at pixel coords where pixel i covers [i, i+1)."""
    h, w = arr.shape
    x = np.clip(np.asarray(px, dtype=np.float64) - 0.5, 0, w - 1.000001)
    y = np.clip(np.asarray(py, dtype=np.float64) - 0.5, 0, h - 1.000001)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    a = arr[y0, x0]
    b = arr[y0, x0 + 1]
    c = arr[y0 + 1, x0]
    d = arr[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def tile_bounds(zoom: int, tx: int, ty: int):
    """(w, s, e, n) lon/lat bounds of a z/x/y tile."""
    n = 2 ** zoom

    def lat(y):
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return tx / n * 360 - 180, lat(ty + 1), (tx + 1) / n * 360 - 180, lat(ty)
