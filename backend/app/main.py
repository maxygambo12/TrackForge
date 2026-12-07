"""TrackForge API (FastAPI)."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from shapely.geometry import LineString, Polygon, mapping

from .config import AC_INSTALL_PATH
from .pipeline.build import BuildOptions, BuildRequest
from .services import directions, search
from .services.installer import InstallError, MARKER, install_track, uninstall_track, zip_track
from .services.jobs import build_dir, list_maps, load_meta, manager, slugify
from .services.overpass import OverpassError, roads_in_bbox
from .services.routing import bbox_around, snap_path

app = FastAPI(title="TrackForge API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

LonLat = tuple[float, float]


@app.exception_handler(Exception)
async def unhandled(_: Request, ex: Exception):
    # Never leak tokens or stack traces to the UI; keep the message short.
    msg = str(ex).split("?access_token")[0][:400] or type(ex).__name__
    return JSONResponse(status_code=500, content={"detail": msg})


class RouteRequest(BaseModel):
    waypoints: list[LonLat] = Field(min_length=1, max_length=200)
    avoid_motorways: bool = False


class SnapRequest(BaseModel):
    waypoints: list[LonLat] = Field(min_length=1, max_length=200)


class AreaRequest(BaseModel):
    polygon: list[LonLat] = Field(min_length=3, max_length=500)


class OptionsModel(BaseModel):
    buildings: bool = True
    trees: bool = True
    satellite: bool = True
    walls: bool = False
    side_roads: bool = True
    fill_buildings: bool = True
    real_3d: bool = True
    lidar_terrain: bool = True
    auto_guardrails: bool = True
    water: bool = True
    bridges: bool = True
    street_furniture: bool = True


class BuildModel(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    mode: str = Field(pattern="^(road|area)$")
    path: list[LonLat] = Field(default_factory=list, max_length=20000)
    polygon: list[LonLat] = Field(default_factory=list, max_length=500)
    width_m: float = Field(300, ge=50, le=1000)
    options: OptionsModel = Field(default_factory=OptionsModel)
    preview_only: bool = False


# ------------------------------------------------------------------ basics

@app.get("/api/health")
def health():
    return {
        "ok": True,
        "ac_install_path": str(AC_INSTALL_PATH),
        "ac_found": (AC_INSTALL_PATH / "content" / "tracks").is_dir(),
        "mapbox_token": bool(os.getenv("MAPBOX_TOKEN")),
    }


@app.get("/api/geocode")
def api_geocode(
    q: str = Query(min_length=1, max_length=300),
    lat: float | None = Query(None, ge=-90, le=90),
    lon: float | None = Query(None, ge=-180, le=180),
    deep: bool = False,
    limit: int = Query(8, ge=1, le=15),
):
    """Fuzzy search: coordinates/map links, then Photon + Mapbox (+ Nominatim when deep)."""
    return search.search(q, lat, lon, limit=limit, deep=deep)


@app.post("/api/snap")
def api_snap(req: SnapRequest):
    pts = [tuple(p) for p in req.waypoints]
    try:
        ways = roads_in_bbox(bbox_around(pts, margin_m=400))
    except OverpassError as ex:
        raise HTTPException(502, str(ex)) from ex
    return snap_path(ways, pts)


@app.post("/api/route")
def api_route(req: RouteRequest):
    """Route along streets through the points in order (Mapbox -> OSRM -> local Dijkstra)."""
    try:
        return directions.route([tuple(p) for p in req.waypoints], req.avoid_motorways)
    except directions.RouteError as ex:
        raise HTTPException(502, str(ex)) from ex


@app.post("/api/roads-in-area")
def api_roads_in_area(req: AreaRequest):
    poly = Polygon(req.polygon)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        raise HTTPException(400, "Invalid polygon")
    try:
        ways = roads_in_bbox(poly.bounds)
    except OverpassError as ex:
        raise HTTPException(502, str(ex)) from ex
    features = []
    for way in ways:
        if len(way.coords) < 2 or way.tags.get("tunnel") in ("yes", "building_passage"):
            continue
        clipped = LineString(way.coords).intersection(poly)
        if clipped.is_empty:
            continue
        features.append({
            "type": "Feature",
            "geometry": mapping(clipped),
            "properties": {"id": way.id, "highway": way.tags.get("highway"), "name": way.tags.get("name"),
                           "lanes": way.tags.get("lanes")},
        })
    return {"type": "FeatureCollection", "features": features}


# ------------------------------------------------------------------ builds

def _check_ac_conflict(track_id: str):
    dest = AC_INSTALL_PATH / "content" / "tracks" / track_id
    if dest.exists() and not (dest / MARKER).exists():
        raise HTTPException(409, f"Assetto Corsa already has a track with id '{track_id}'. Choose another name.")


@app.post("/api/builds")
def api_build(body: BuildModel):
    track_id = slugify(body.name)
    _check_ac_conflict(track_id)
    if body.mode == "road" and len(body.path) < 2:
        raise HTTPException(400, "Draw a road first.")
    if body.mode == "area" and len(body.polygon) < 3:
        raise HTTPException(400, "Draw an area first.")
    req = BuildRequest(
        name=body.name.strip(), track_id=track_id, mode=body.mode,
        path=[list(p) for p in body.path], polygon=[list(p) for p in body.polygon],
        width_m=body.width_m, options=BuildOptions(**body.options.model_dump()),
    )
    try:
        job = manager.submit(req, body.preview_only)
    except RuntimeError as ex:
        raise HTTPException(409, str(ex)) from ex
    return {"job_id": job.id, "track_id": track_id}


@app.get("/api/builds/{job_id}")
def api_job(job_id: str):
    j = manager.jobs.get(job_id)
    if not j:
        raise HTTPException(404, "Unknown job")
    return j.snapshot()


@app.post("/api/builds/{job_id}/cancel")
def api_cancel(job_id: str):
    return {"cancelled": manager.cancel(job_id)}


@app.get("/api/builds/{job_id}/events")
async def api_events(job_id: str, request: Request):
    j = manager.jobs.get(job_id)
    if not j:
        raise HTTPException(404, "Unknown job")

    async def stream():
        idx = 0
        yield f"event: snapshot\ndata: {json.dumps(j.snapshot(), default=str)}\n\n"
        idle = 0
        while True:
            if await request.is_disconnected():
                break
            evs = j.events[idx:]
            for ev in evs:
                yield f"data: {json.dumps(ev, default=str)}\n\n"
            idx += len(evs)
            if j.status in ("done", "error", "cancelled") and idx >= len(j.events):
                break
            idle = 0 if evs else idle + 1
            if idle and idle % 60 == 0:
                yield ": keep-alive\n\n"
            await asyncio.sleep(0.25)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ------------------------------------------------------------------ my maps

def _meta_or_404(track_id: str) -> dict:
    try:
        meta = load_meta(track_id)
    except ValueError as ex:
        raise HTTPException(400, str(ex)) from ex
    if not meta:
        raise HTTPException(404, "Unknown map")
    return meta


@app.get("/api/maps")
def api_maps():
    return list_maps()


@app.get("/api/maps/{track_id}/thumb.png")
def api_thumb(track_id: str):
    _meta_or_404(track_id)
    p = build_dir(track_id) / "track" / track_id / "ui" / "preview.png"
    if not p.exists():
        raise HTTPException(404, "No thumbnail yet")
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-cache"})


@app.get("/api/maps/{track_id}/preview.glb")
def api_glb(track_id: str):
    _meta_or_404(track_id)
    p = build_dir(track_id) / "preview.glb"
    if not p.exists():
        raise HTTPException(404, "No 3D preview yet")
    return FileResponse(p, media_type="model/gltf-binary", headers={"Cache-Control": "no-cache"})


@app.get("/api/maps/{track_id}/preview.json")
def api_preview_meta(track_id: str):
    _meta_or_404(track_id)
    p = build_dir(track_id) / "preview.json"
    if not p.exists():
        raise HTTPException(404, "No preview metadata")
    return FileResponse(p, media_type="application/json", headers={"Cache-Control": "no-cache"})


@app.post("/api/maps/{track_id}/install")
def api_install(track_id: str):
    _meta_or_404(track_id)
    src = build_dir(track_id) / "track" / track_id
    try:
        dest = install_track(src, track_id, AC_INSTALL_PATH)
    except InstallError as ex:
        raise HTTPException(400, str(ex)) from ex
    except PermissionError as ex:
        raise HTTPException(403, f"No permission to write to {AC_INSTALL_PATH}. Close Assetto Corsa or run as a user "
                                 f"with write access. ({ex.filename})") from ex
    return {"installed": True, "path": str(dest)}


@app.post("/api/maps/{track_id}/uninstall")
def api_uninstall(track_id: str):
    _meta_or_404(track_id)
    return {"uninstalled": uninstall_track(track_id, AC_INSTALL_PATH)}


@app.get("/api/maps/{track_id}/zip")
def api_zip(track_id: str):
    _meta_or_404(track_id)
    src = build_dir(track_id) / "track" / track_id
    if not (src / MARKER).exists():
        raise HTTPException(404, "Build the track first.")
    z = build_dir(track_id) / f"{track_id}.zip"
    newest = max(f.stat().st_mtime for f in src.rglob("*") if f.is_file())
    if not z.exists() or z.stat().st_mtime < newest:
        zip_track(src, track_id, z)
    return FileResponse(z, media_type="application/zip", filename=f"{track_id}.zip")


@app.post("/api/maps/{track_id}/open")
def api_open(track_id: str):
    _meta_or_404(track_id)
    d = build_dir(track_id) / "track" / track_id
    if not d.exists():
        d = build_dir(track_id)
    if sys.platform == "win32":
        os.startfile(str(d))  # noqa: S606 - local desktop app
    else:
        raise HTTPException(501, f"Open folder is only supported on Windows. Path: {d}")
    return {"opened": str(d)}


@app.post("/api/maps/{track_id}/rebuild")
def api_rebuild(track_id: str):
    meta = _meta_or_404(track_id)
    if "request" not in meta:
        raise HTTPException(400, "This map has no saved request.")
    req = BuildRequest.from_dict(meta["request"])
    try:
        job = manager.submit(req, preview_only=False)
    except RuntimeError as ex:
        raise HTTPException(409, str(ex)) from ex
    return {"job_id": job.id, "track_id": track_id}


@app.delete("/api/maps/{track_id}")
def api_delete(track_id: str, uninstall: bool = False):
    _meta_or_404(track_id)
    if manager.active_for(track_id):
        raise HTTPException(409, "This map is building; cancel the build first.")
    removed_install = uninstall_track(track_id, AC_INSTALL_PATH) if uninstall else False
    shutil.rmtree(build_dir(track_id), ignore_errors=True)
    return {"deleted": True, "uninstalled": removed_install}


@app.get("/api/maps/{track_id}/request")
def api_request(track_id: str):
    return _meta_or_404(track_id).get("request", {})
