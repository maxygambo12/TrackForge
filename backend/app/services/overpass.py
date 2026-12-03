"""Fetch drivable OSM roads from Overpass, cached on disk per fixed grid tile.

Tiles are TILE_DEG x TILE_DEG degrees. A request for any bbox is served by the
union of the tiles it touches, so repeated clicks while drawing hit the cache.
"""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field

from ..config import CACHE_DIR, OVERPASS_URL
from .http import session

TILE_DEG = 0.02  # ~2.2 km N-S
CACHE = CACHE_DIR / "overpass"
ROADS_FRESH_DAYS = 7.0  # re-download road tiles after this (OSM edits show up)
CACHE.mkdir(parents=True, exist_ok=True)

DRIVABLE = (
    "motorway|trunk|primary|secondary|tertiary|unclassified|residential|"
    "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link|"
    "living_street|service|road"
)

_tile_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


class OverpassError(RuntimeError):
    pass


@dataclass
class Way:
    id: int
    nodes: list[int]
    coords: list[tuple[float, float]]  # (lon, lat)
    tags: dict = field(default_factory=dict)


def _tile_lock(key: str) -> threading.Lock:
    with _locks_guard:
        return _tile_locks.setdefault(key, threading.Lock())


def _query(bbox: tuple[float, float, float, float]) -> dict:
    w, s, e, n = bbox
    return _query_raw(
        "[out:json][timeout:60];"
        f'way["highway"~"^({DRIVABLE})$"]["area"!="yes"]({s},{w},{n},{e});'
        "out body geom;"
    )


# Public Overpass servers. The main one is fastest but has outages; mirrors take over.
MIRRORS = [
    OVERPASS_URL,
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
_preferred = [0]  # index of the mirror that answered last


def _query_raw(q: str) -> dict:
    """Run an Overpass query, failing over between mirrors (last good mirror first)."""
    order = list(dict.fromkeys([_preferred[0]] + list(range(len(MIRRORS)))))
    errors = []
    for rnd in range(2):
        for mi in order:
            url = MIRRORS[mi]
            try:
                r = session.post(url, data={"data": q}, timeout=(8, 180))
            except Exception as ex:  # unreachable / timed out: next mirror
                errors.append(f"{url.split('/')[2]}: {type(ex).__name__}")
                continue
            if r.status_code in (429, 502, 503, 504):
                errors.append(f"{url.split('/')[2]}: HTTP {r.status_code}")
                continue
            if r.status_code >= 400:
                errors.append(f"{url.split('/')[2]}: HTTP {r.status_code}")
                continue
            try:
                data = r.json()
            except ValueError:  # HTML error page
                errors.append(f"{url.split('/')[2]}: bad response")
                continue
            remark = str(data.get("remark") or "")
            if "runtime error" in remark or "timed out" in remark or "out of memory" in remark:
                # the server gave up part-way: the elements are incomplete, never cache them
                errors.append(f"{url.split('/')[2]}: partial result ({remark[:60]})")
                continue
            _preferred[0] = mi
            return data
        time.sleep(3 + rnd * 5)
    raise OverpassError("All Overpass servers failed: " + "; ".join(errors[-4:]))


def _tile(ix: int, iy: int) -> list[dict]:
    key = f"{ix}_{iy}"
    path = CACHE / f"roads_{key}.json"
    with _tile_lock(key):
        if path.exists() and time.time() - path.stat().st_mtime < ROADS_FRESH_DAYS * 86400:
            return json.loads(path.read_text("utf-8"))
        w, s = ix * TILE_DEG, iy * TILE_DEG
        try:
            data = _query((w, s, w + TILE_DEG, s + TILE_DEG))
        except Exception:
            if path.exists():  # unreachable: the older copy beats failing the build
                return json.loads(path.read_text("utf-8"))
            raise
        ways = [
            {
                "id": el["id"],
                "nodes": el["nodes"],
                "tags": el.get("tags", {}),
                "coords": [[p["lon"], p["lat"]] for p in el["geometry"]],
            }
            for el in data.get("elements", [])
            if el.get("type") == "way" and el.get("geometry")
        ]
        path.write_text(json.dumps(ways), "utf-8")
        return ways


def tile_box(ix: int, iy: int) -> tuple[float, float, float, float]:
    return ix * TILE_DEG, iy * TILE_DEG, (ix + 1) * TILE_DEG, (iy + 1) * TILE_DEG


def roads_in_bbox(bbox: tuple[float, float, float, float], max_tiles: int = 64, tile_filter=None) -> list[Way]:
    """Roads in a bbox. tile_filter(w, s, e, n) -> bool skips cache tiles the caller doesn't need
    (e.g. tiles a long diagonal route never touches)."""
    w, s, e, n = bbox
    x0, x1 = math.floor(w / TILE_DEG), math.floor(e / TILE_DEG)
    y0, y1 = math.floor(s / TILE_DEG), math.floor(n / TILE_DEG)
    tiles = [(ix, iy) for ix in range(x0, x1 + 1) for iy in range(y0, y1 + 1)
             if tile_filter is None or tile_filter(*tile_box(ix, iy))]
    if len(tiles) > max_tiles:
        raise OverpassError(
            f"Selection too large ({len(tiles)} map tiles, max {max_tiles}). Draw a smaller area."
        )
    from concurrent.futures import ThreadPoolExecutor

    seen: dict[int, Way] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:  # public servers allow two at a time
        results = list(pool.map(lambda t: _tile(*t), tiles))
    for ways in results:
        for wd in ways:
            if wd["id"] not in seen:
                seen[wd["id"]] = Way(wd["id"], wd["nodes"], [tuple(c) for c in wd["coords"]], wd["tags"])
    return list(seen.values())
