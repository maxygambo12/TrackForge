"""Buildings, vegetation, street furniture and road barriers from Overpass, cached per bbox."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

from ..config import CACHE_DIR
from .overpass import _query_raw

CACHE = CACHE_DIR / "overpass_features"
CACHE.mkdir(parents=True, exist_ok=True)

TREE_LANDUSE = {"forest", "orchard", "vineyard"}
TREE_NATURAL = {"wood", "scrub", "tree_row"}
TREE_LEISURE = {"park", "garden", "nature_reserve"}


@dataclass
class Building:
    polygon: Polygon  # lon/lat
    height: float | None  # total height incl. roof (OSM "height")
    levels: float | None
    min_height: float = 0.0  # bottom of this part above ground (bridges, overhangs, towers)
    kind: str = "yes"  # building=* or building:part=* value
    roof_shape: str | None = None
    roof_height: float | None = None
    roof_levels: float | None = None
    is_part: bool = False


@dataclass
class Features:
    buildings: list[Building]
    tree_areas: list[tuple[Polygon, float]]  # (lon/lat polygon, density per m2)
    tree_points: list[Point]
    tree_rows: list[LineString]
    furniture: list[tuple[float, float, str, dict]] = field(default_factory=list)  # lon, lat, kind, tags
    barriers: list[tuple[LineString, str]] = field(default_factory=list)  # lon/lat line, barrier kind


FURNITURE = {"traffic_signals", "stop", "give_way", "street_lamp", "crossing", "bus_stop"}
FRESH_DAYS = 2.0  # re-download after this, so edits made in OpenStreetMap show up in builds
# barriers that line roads (fences, hedges and the like are property boundaries: not modelled)
BARRIERS = {"guard_rail", "jersey_barrier", "concrete_block", "wall", "retaining_wall"}


def _num(v) -> float | None:
    if v is None:
        return None
    try:
        return float(str(v).split(";")[0].replace("m", "").strip())
    except ValueError:
        return None


def _query(bbox) -> dict:
    w, s, e, n = (round(v, 4) for v in bbox)
    key = hashlib.sha1(f"{w},{s},{e},{n}".encode()).hexdigest()[:16]
    path = CACHE / f"feat5_{key}.json"  # v5: + traffic signs
    if path.exists() and time.time() - path.stat().st_mtime < FRESH_DAYS * 86400:
        return json.loads(path.read_text("utf-8"))
    b = f"({s},{w},{n},{e})"
    q = (
        "[out:json][timeout:180];("
        f'way["building:part"]{b};relation["building:part"]["type"="multipolygon"]{b};'
        f'way["building"]{b};relation["building"]["type"="multipolygon"]{b};'
        f'way["landuse"~"^(forest|orchard|vineyard)$"]{b};relation["landuse"="forest"]{b};'
        f'way["natural"~"^(wood|scrub|tree_row)$"]{b};relation["natural"="wood"]{b};'
        f'way["leisure"~"^(park|garden|nature_reserve)$"]{b};'
        f'node["natural"="tree"]{b};'
        f'node["highway"~"^(traffic_signals|stop|give_way|street_lamp|crossing|bus_stop)$"]{b};'
        f'way["barrier"~"^(guard_rail|jersey_barrier|concrete_block|wall|retaining_wall)$"]{b};'
        f'node["traffic_sign"]{b};'
        ");out body geom;"
    )
    try:
        data = _query_raw(q)
    except Exception:
        # Overpass unreachable: an older copy (stale, or from before signs / barriers were
        # added) still has the buildings, trees and furniture; better than losing them all
        for old in (path, CACHE / f"feat4_{key}.json", CACHE / f"feat3_{key}.json"):
            if old.exists():
                return json.loads(old.read_text("utf-8"))
        raise
    path.write_text(json.dumps(data), "utf-8")
    return data


def _ring(geom) -> list[tuple[float, float]]:
    return [(p["lon"], p["lat"]) for p in geom if p]


def fetch_features(bbox) -> Features:
    data = _query(bbox)
    buildings: list[Building] = []
    areas: list[tuple[Polygon, float]] = []
    points: list[Point] = []
    rows: list[LineString] = []
    furniture: list = []
    barriers: list = []

    def classify(tags) -> float | None:
        if tags.get("landuse") in TREE_LANDUSE or tags.get("natural") in ("wood",):
            return 1 / 35.0  # a tree every ~6 m: a wood, not a scattering
        if tags.get("natural") == "scrub":
            return 1 / 150.0
        if tags.get("leisure") in TREE_LEISURE:
            return 1 / 300.0
        return None

    for el in data.get("elements", []):
        tags = el.get("tags", {})
        t = el.get("type")
        if t == "node":
            if tags.get("highway") in FURNITURE:
                furniture.append((el["lon"], el["lat"], tags["highway"], tags))
            elif "traffic_sign" in tags:
                furniture.append((el["lon"], el["lat"], "traffic_sign", tags))
            elif tags.get("natural") == "tree":
                points.append(Point(el["lon"], el["lat"]))
            continue
        polys: list[Polygon] = []
        if t == "way" and el.get("geometry"):
            ring = _ring(el["geometry"])
            if tags.get("barrier") in BARRIERS and "building" not in tags:
                if len(ring) >= 2:
                    barriers.append((LineString(ring), tags["barrier"]))
                continue
            if tags.get("natural") == "tree_row":
                if len(ring) >= 2:
                    rows.append(LineString(ring))
                continue
            if len(ring) >= 4 and ring[0] == ring[-1]:
                polys = [Polygon(ring)]
        elif t == "relation":
            outers = [LineString(_ring(m["geometry"])) for m in el.get("members", [])
                      if m.get("role") == "outer" and m.get("geometry") and len(m["geometry"]) >= 2]
            inners = [LineString(_ring(m["geometry"])) for m in el.get("members", [])
                      if m.get("role") == "inner" and m.get("geometry") and len(m["geometry"]) >= 2]
            if outers:
                outer = unary_union(list(polygonize(unary_union(outers))))
                if inners:
                    outer = outer.difference(unary_union(list(polygonize(unary_union(inners)))))
                polys = [g for g in getattr(outer, "geoms", [outer]) if isinstance(g, Polygon)]
        polys = [p if p.is_valid else p.buffer(0) for p in polys]
        polys = [g for p in polys for g in getattr(p, "geoms", [p]) if isinstance(g, Polygon) and not g.is_empty]
        if not polys:
            continue
        is_part = "building:part" in tags and tags.get("building:part") != "no"
        if "building" in tags or is_part:
            if tags.get("building") in ("no", "roof") and not is_part:
                continue
            h = _num(tags.get("height")) or _num(tags.get("building:height"))
            lv = _num(tags.get("building:levels"))
            mh = _num(tags.get("min_height"))
            if mh is None and _num(tags.get("building:min_level")) is not None:
                mh = _num(tags.get("building:min_level")) * 3.0
            kind = tags.get("building:part") if is_part else tags.get("building", "yes")
            for p in polys:
                buildings.append(Building(
                    p, h, lv, min_height=mh or 0.0, kind=kind or "yes",
                    roof_shape=tags.get("roof:shape"), roof_height=_num(tags.get("roof:height")),
                    roof_levels=_num(tags.get("roof:levels")), is_part=is_part,
                ))
        else:
            d = classify(tags)
            if d:
                areas.extend((p, d) for p in polys)
    return Features(buildings, areas, points, rows, furniture, barriers)
