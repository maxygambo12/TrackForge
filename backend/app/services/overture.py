"""Building footprints from Overture Maps (free, open data).

Overture merges OpenStreetMap with machine-learned footprints detected from satellite
imagery (Microsoft ML Buildings, Google Open Buildings, Esri community data), so it
fills in the many areas where nobody has traced houses into OSM yet. Data is read
straight from Overture's public cloud bucket as GeoParquet; no account or key needed.
Licence: ODbL / CDLA-Permissive (see README attribution).
"""
from __future__ import annotations

import hashlib
import json
import time

import shapely
from shapely.geometry import Polygon

from ..config import CACHE_DIR
from .osm_features import Building

CACHE = CACHE_DIR / "overture"
CACHE.mkdir(parents=True, exist_ok=True)
FALLBACK_RELEASE = "2026-11-18.0"
_RELEASE_FILE = CACHE / "release.json"


def _release() -> str:
    """Latest release, looked up at most once a day (the catalog endpoint rate-limits)."""
    try:
        if _RELEASE_FILE.exists():
            d = json.loads(_RELEASE_FILE.read_text())
            if time.time() - d["t"] < 86400:
                return d["release"]
        from overturemaps import core
        rel = core.get_latest_release()
        _RELEASE_FILE.write_text(json.dumps({"release": rel, "t": time.time()}))
        return rel
    except Exception:
        try:
            return json.loads(_RELEASE_FILE.read_text())["release"]
        except Exception:
            return FALLBACK_RELEASE


def _read(bbox, release: str):
    from overturemaps import core
    try:  # spatial index: seconds
        r = core.record_batch_reader("building", bbox=bbox, release=release, stac=True)
    except Exception:
        r = None
    if r is None:  # full scan fallback: slow (~1-2 min) but dependable
        r = core.record_batch_reader("building", bbox=bbox, release=release, stac=False)
    return r.read_all() if r is not None else None


def fetch_buildings(bbox, skip_osm: bool = True) -> list[Building]:
    """Buildings in bbox (lon/lat). skip_osm drops entries that came from OSM (we have those)."""
    w, s, e, n = (round(v, 4) for v in bbox)
    release = _release()
    key = hashlib.sha1(f"{release}:{w},{s},{e},{n}".encode()).hexdigest()[:16]
    path = CACHE / f"bld_{key}.json"
    if path.exists():
        rows = json.loads(path.read_text("utf-8"))
    else:
        t = _read((w, s, e, n), release)
        rows = []
        if t is not None and t.num_rows:
            geoms = shapely.from_wkb(t.column("geometry").to_pylist())
            cols = {c: t.column(c).to_pylist() for c in
                    ("sources", "height", "min_height", "num_floors", "class", "subtype", "roof_shape", "roof_height",
                     "is_underground", "has_parts")}
            for i, g in enumerate(geoms):
                if g is None or g.is_empty or cols["is_underground"][i]:
                    continue
                src = (cols["sources"][i] or [{}])[0].get("dataset") or ""
                polys = [g] if isinstance(g, Polygon) else list(getattr(g, "geoms", []))
                for p in polys:
                    if isinstance(p, Polygon) and p.area > 0:
                        rows.append({
                            "wkt": p.wkt, "src": src, "h": cols["height"][i], "mh": cols["min_height"][i],
                            "lv": cols["num_floors"][i], "kind": cols["class"][i] or cols["subtype"][i] or "yes",
                            "roof": cols["roof_shape"][i], "rh": cols["roof_height"][i],
                        })
        path.write_text(json.dumps(rows), "utf-8")
    out = []
    for r in rows:
        if skip_osm and r["src"] == "OpenStreetMap":
            continue
        h = r["h"]
        if r["src"] != "OpenStreetMap" and h is not None and h < 3.0:
            h = None  # ML height estimates below a storey are noise; use type defaults
        out.append(Building(
            shapely.from_wkt(r["wkt"]), h, r["lv"], min_height=r["mh"] or 0.0, kind=r["kind"] or "yes",
            roof_shape=r["roof"], roof_height=r["rh"], is_part=False,
        ))
    return out
