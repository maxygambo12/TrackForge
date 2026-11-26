"""Street routing between user-placed points.

Providers, in order:
  1. Mapbox Directions (driving), when MAPBOX_TOKEN is set; supports "avoid motorways"
  2. OSRM public demo server (OSM car profile), fair-use only
  3. Local Dijkstra over Overpass road data (short distances only)

All return the same shape: the street-following polyline, the snapped position and
street name of each point, and the length of each leg between consecutive points.
Google Directions is deliberately not used: it needs billing, and its terms forbid
using its routes to create other content.
"""
from __future__ import annotations

import math
import time

from .http import session
from .imagery import token as mapbox_token
from .overpass import roads_in_bbox
from .routing import LocalFrame, RoadGraph, bbox_around, snap_path

MAPBOX_URL = "https://api.mapbox.com/directions/v5/mapbox/driving/"
OSRM_URL = "https://router.project-osrm.org/route/v1/driving/"
MAX_POINTS_PER_REQUEST = 25  # Mapbox limit
_down_until: dict[str, float] = {}


class RouteError(RuntimeError):
    pass


def _haversine(a, b) -> float:
    p = math.pi / 180
    h = (math.sin((b[1] - a[1]) * p / 2) ** 2
         + math.cos(a[1] * p) * math.cos(b[1] * p) * math.sin((b[0] - a[0]) * p / 2) ** 2)
    return 12_742_000 * math.asin(min(1.0, math.sqrt(h)))


def _coords(pts) -> str:
    return ";".join(f"{lon:.6f},{lat:.6f}" for lon, lat in pts)


def _parse(d: dict, provider: str) -> dict:
    if d.get("code") != "Ok" or not d.get("routes"):
        raise RouteError(d.get("message") or d.get("code") or "no route")
    r = d["routes"][0]
    return {
        "path": [[round(x, 7), round(y, 7)] for x, y in r["geometry"]["coordinates"]],
        "snapped": [[round(w["location"][0], 7), round(w["location"][1], 7)] for w in d["waypoints"]],
        "names": [w.get("name") or "" for w in d["waypoints"]],
        "legs": [round(leg["distance"], 1) for leg in r["legs"]],
        "provider": provider,
    }


def _mapbox(pts, avoid_motorways: bool) -> dict:
    tk = mapbox_token()
    if not tk:
        raise RouteError("no token")
    params = {"geometries": "geojson", "overview": "full", "steps": "false", "access_token": tk}
    if avoid_motorways:
        params["exclude"] = "motorway"
    r = session.get(MAPBOX_URL + _coords(pts), params=params, timeout=(3, 15))
    if r.status_code in (401, 403, 429):
        raise RouteError(f"Mapbox HTTP {r.status_code}")
    return _parse(r.json(), "mapbox")


def _osrm(pts, avoid_motorways: bool) -> dict:
    # The public server rejects "exclude"; motorway avoidance is Mapbox-only.
    r = session.get(OSRM_URL + _coords(pts), params={"overview": "full", "geometries": "geojson"}, timeout=(3, 15))
    return _parse(r.json(), "osrm")


def _local(pts, avoid_motorways: bool) -> dict:
    span = max(_haversine(a, b) for a in pts for b in pts)
    if span > 8000:
        raise RouteError("points too far apart for the offline router")
    ways = roads_in_bbox(bbox_around(pts, margin_m=600))
    if avoid_motorways:
        ways = [w for w in ways if w.tags.get("highway") not in ("motorway", "motorway_link")]
    res = snap_path(ways, pts)
    # leg lengths: split the path at the snapped points
    path, snapped = res["path"], res["snapped"]
    legs, k, acc = [], 0, 0.0
    for i in range(1, len(path)):
        acc += _haversine(path[i - 1], path[i])
        if k + 1 < len(snapped) and _haversine(path[i], snapped[k + 1]) < 1.0:
            legs.append(round(acc, 1))
            acc, k = 0.0, k + 1
    while len(legs) < len(pts) - 1:
        legs.append(round(acc, 1))
        acc = 0.0
    # street names from the nearest OSM way
    lon0 = sum(p[0] for p in pts) / len(pts)
    lat0 = sum(p[1] for p in pts) / len(pts)
    frame = LocalFrame(lon0, lat0)
    g = RoadGraph(ways, frame)
    seg_way = []
    for w in ways:
        seg_way += [w] * (len(w.nodes) - 1)
    names = []
    for lon, lat in snapped:
        x, y = frame.fwd(lon, lat)
        n = g.nearest(float(x), float(y))
        w = seg_way[n[0]] if n and n[0] < len(seg_way) else None
        names.append((w.tags.get("name") or w.tags.get("ref") or "") if w else "")
    return {"path": path, "snapped": snapped, "names": names, "legs": legs, "provider": "local"}


def _call(name, fn, pts, avoid):
    if _down_until.get(name, 0) > time.time():
        raise RouteError(f"{name} temporarily skipped")
    try:
        return fn(pts, avoid)
    except RouteError:
        raise
    except Exception as ex:  # network trouble: skip this provider for a minute
        _down_until[name] = time.time() + 60
        raise RouteError(f"{name}: {type(ex).__name__}") from ex


def route(points: list[tuple[float, float]], avoid_motorways: bool = False) -> dict:
    """Route through all points in order. One point just returns it (snapped if possible)."""
    pts = [tuple(map(float, p)) for p in points]
    if len(pts) == 1:
        return {"path": [list(pts[0])], "snapped": [list(pts[0])], "names": [""], "legs": [], "provider": "none"}
    # Long lists: route in overlapping batches of 25 and stitch.
    if len(pts) > MAX_POINTS_PER_REQUEST:
        out = None
        step = MAX_POINTS_PER_REQUEST - 1
        for s in range(0, len(pts) - 1, step):
            part = route(pts[s:s + MAX_POINTS_PER_REQUEST], avoid_motorways)
            if out is None:
                out = part
            else:
                out["path"] += part["path"][1:]
                out["snapped"] += part["snapped"][1:]
                out["names"] += part["names"][1:]
                out["legs"] += part["legs"]
        return out
    errors = []
    for name, fn in (("mapbox", _mapbox), ("osrm", _osrm), ("local", _local)):
        try:
            return _call(name, fn, pts, avoid_motorways)
        except RouteError as ex:
            errors.append(f"{name}: {ex}")
    raise RouteError("No route found (" + "; ".join(errors) + ")")
