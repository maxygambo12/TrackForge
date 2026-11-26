"""TrackForge API (FastAPI)."""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from shapely.geometry import LineString, Polygon, mapping

from .config import AC_INSTALL_PATH
from .services import geocode
from .services.overpass import OverpassError, roads_in_bbox
from .services.routing import bbox_around, snap_path

app = FastAPI(title="TrackForge API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

LonLat = tuple[float, float]


class SnapRequest(BaseModel):
    waypoints: list[LonLat] = Field(min_length=1, max_length=200)


class AreaRequest(BaseModel):
    polygon: list[LonLat] = Field(min_length=3, max_length=500)


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "ac_install_path": str(AC_INSTALL_PATH),
        "ac_found": (AC_INSTALL_PATH / "content" / "tracks").is_dir(),
        "mapbox_token": bool(os.getenv("MAPBOX_TOKEN")),
    }


@app.get("/api/geocode")
def api_geocode(q: str = Query(min_length=2, max_length=200)):
    try:
        return geocode.search(q.strip())
    except Exception as ex:
        raise HTTPException(502, f"Geocoding failed: {ex}") from ex


@app.post("/api/snap")
def api_snap(req: SnapRequest):
    pts = [tuple(p) for p in req.waypoints]
    try:
        ways = roads_in_bbox(bbox_around(pts, margin_m=400))
    except OverpassError as ex:
        raise HTTPException(502, str(ex)) from ex
    return snap_path(ways, pts)


@app.post("/api/roads-in-area")
def api_roads_in_area(req: AreaRequest):
    poly = Polygon(req.polygon)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        raise HTTPException(400, "Invalid polygon")
    w, s, e, n = poly.bounds
    try:
        ways = roads_in_bbox((w, s, e, n))
    except OverpassError as ex:
        raise HTTPException(502, str(ex)) from ex
    features = []
    for way in ways:
        if len(way.coords) < 2:
            continue
        clipped = LineString(way.coords).intersection(poly)
        if clipped.is_empty:
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(clipped),
                "properties": {
                    "id": way.id,
                    "highway": way.tags.get("highway"),
                    "name": way.tags.get("name"),
                    "lanes": way.tags.get("lanes"),
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


@app.get("/api/maps")
def api_maps():
    """Past builds. The build pipeline writes these in phase 4; until then the list is empty."""
    return []
