"""Global 1 m tree canopy height map (Meta & World Resources Institute, CC BY 4.0).

Canopy height in metres for the whole world at ~1 m, derived from high-resolution
satellite imagery (Tolan et al. 2024, "Very high resolution canopy height maps from RGB
imagery"). Served from the AWS open-data bucket dataforgood-fb-data as 65536 x 65536 px
uint8 GeoTIFFs in Web Mercator, one per zoom-9 quadkey tile.

The files are stored in full-width row strips, so reading any window downloads whole rows:
we read row bands only, spanning just the columns we need, and cache each band.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import shapely

from ..config import CACHE_DIR

BASE = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float"
CACHE = CACHE_DIR / "canopy"
CACHE.mkdir(parents=True, exist_ok=True)
BAND = 1024  # rows per cached band
ATTRIBUTION = "Canopy height: Meta & WRI, CC BY 4.0"
_index = None


def _tiles():
    """[(quadkey, polygon lon/lat)] of all canopy tiles (index downloaded once, ~15 MB)."""
    global _index
    if _index is None:
        path = CACHE / "tiles.geojson"
        if not path.exists():
            import requests
            r = requests.get(f"{BASE}/tiles.geojson", timeout=120)
            r.raise_for_status()
            path.write_bytes(r.content)
        d = json.loads(path.read_text("utf-8"))
        geoms = shapely.from_geojson([json.dumps(f["geometry"]) for f in d["features"]])
        _index = ([f["properties"]["tile"] for f in d["features"]], shapely.STRtree(geoms), geoms)
    return _index


def _merc(lon, lat):
    x = np.radians(lon) * 6378137.0
    y = np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * 6378137.0
    return x, y


def canopy_heights(area_ll, progress=None):
    """Canopy heights covering `area_ll` (shapely polygon, lon/lat).

    Returns [(heights uint8 (H, W), (x0, y0_top, px) in EPSG:3857)] per read window: pixel
    (r, c) has its centre at x0 + (c + .5) px, y0_top - (r + .5) px. Empty if not covered.
    """
    import rasterio
    from rasterio.windows import Window

    keys, tree, geoms = _tiles()
    hits = [keys[i] for i in tree.query(area_ll) if geoms[i].intersects(area_ll)]
    out = []
    env = dict(GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MULTIPLEX="YES",
               GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_CHUNK_SIZE=str(4 << 20),
               GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")
    area_m = shapely.transform(area_ll, lambda c: np.column_stack(_merc(c[:, 0], c[:, 1])))
    jobs = []
    with rasterio.Env(**env):
        for qk in hits:
            with rasterio.open(f"/vsicurl/{BASE}/chm/{qk}.tif") as ds:
                t = ds.transform  # x0, px, 0, y0, 0, -px
                px, x0, y0 = t.a, t.c, t.f
                minx, miny, maxx, maxy = area_m.bounds
                r0 = max(0, int(math.floor((y0 - maxy) / px)))
                r1 = min(ds.height, int(math.ceil((y0 - miny) / px)))
                for b0 in range((r0 // BAND) * BAND, r1, BAND):
                    band_poly = shapely.box(x0, y0 - (b0 + BAND) * px, x0 + ds.width * px, y0 - b0 * px)
                    part = area_m.intersection(band_poly)
                    if part.is_empty:
                        continue
                    bx0, _, bx1, _ = part.bounds
                    c0 = max(0, int(math.floor((bx0 - x0) / px)) - 8)
                    c1 = min(ds.width, int(math.ceil((bx1 - x0) / px)) + 8)
                    jobs.append((qk, b0, c0, c1, x0, y0, px))
        for k, (qk, b0, c0, c1, x0, y0, px) in enumerate(jobs):
            key = hashlib.sha1(f"{qk}:{b0}:{c0}:{c1}".encode()).hexdigest()[:16]
            path = CACHE / f"band_{qk}_{key}.npz"
            if path.exists():
                a = np.load(path)["h"]
            else:
                with rasterio.open(f"/vsicurl/{BASE}/chm/{qk}.tif") as ds:
                    a = ds.read(1, window=Window(c0, b0, c1 - c0, min(BAND, ds.height - b0)))
                np.savez_compressed(path, h=a)
            out.append((a, (x0 + c0 * px, y0 - b0 * px, px)))
            if progress:
                progress((k + 1) / len(jobs))
    return out
