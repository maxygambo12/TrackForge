"""Local metric frame for a build.

We use a transverse-Mercator projection centred on the selection (scale 1 at the
centre), which is conformal and accurate to a few ppm over tens of km.

Frames:
  ENU  : x = east, y = north, z = up (metres)  - used for all geometry work
  AC   : X = east, Y = up, Z = south           - Assetto Corsa world space

ENU -> AC is a pure rotation (x, y, z) -> (x, z, -y), so triangle winding is
preserved. This matches Kunos content: official clockwise circuits have a
clockwise AI line when plotted as (X, -Z).
"""
from __future__ import annotations

import math

import numpy as np
from pyproj import CRS, Transformer

WEB_MERCATOR_HALF = 20037508.342789244


class LocalProjection:
    def __init__(self, lon0: float, lat0: float):
        self.lon0, self.lat0 = float(lon0), float(lat0)
        crs = CRS.from_proj4(
            f"+proj=tmerc +lat_0={self.lat0} +lon_0={self.lon0} +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"
        )
        self._fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        self._inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    @classmethod
    def for_points(cls, lonlat) -> "LocalProjection":
        a = np.asarray(lonlat, dtype=float).reshape(-1, 2)
        lo, hi = a.min(0), a.max(0)
        return cls((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)

    def fwd(self, lon, lat):
        x, y = self._fwd.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
        return np.asarray(x), np.asarray(y)

    def inv(self, x, y):
        lon, lat = self._inv.transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        return np.asarray(lon), np.asarray(lat)

    def fwd_pts(self, lonlat) -> np.ndarray:
        a = np.asarray(lonlat, dtype=float).reshape(-1, 2)
        x, y = self.fwd(a[:, 0], a[:, 1])
        return np.column_stack([x, y])

    def inv_pts(self, xy) -> np.ndarray:
        a = np.asarray(xy, dtype=float).reshape(-1, 2)
        lon, lat = self.inv(a[:, 0], a[:, 1])
        return np.column_stack([lon, lat])


def enu_to_ac(p: np.ndarray) -> np.ndarray:
    """(N,3) ENU -> AC. Works for positions and directions."""
    p = np.asarray(p, dtype=np.float64)
    return np.column_stack([p[:, 0], p[:, 2], -p[:, 1]])


def ac_to_enu(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])


# --- Web Mercator helpers (slippy tiles) ---------------------------------------

def lonlat_to_pixel(lon, lat, zoom: int, tile_size: int = 256):
    """Global pixel coordinates at a zoom level (float arrays)."""
    lon = np.asarray(lon, dtype=float)
    lat = np.clip(np.asarray(lat, dtype=float), -85.05112878, 85.05112878)
    n = tile_size * (2 ** zoom)
    x = (lon + 180.0) / 360.0 * n
    s = np.sin(np.radians(lat))
    y = (0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


def metres_per_pixel(lat: float, zoom: int, tile_size: int = 256) -> float:
    return 2 * WEB_MERCATOR_HALF * math.cos(math.radians(lat)) / (tile_size * 2 ** zoom)
