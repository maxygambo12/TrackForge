# TrackForge

TrackForge is a local web app that turns real-world map data (OpenStreetMap roads and open elevation data) into a drivable **Assetto Corsa** track mod.

> **Status: Phase 1 of 5 is done.** The UI shell, map, search, road and area drawing with snapping to OSM roads, and the corridor preview all work. Mesh generation, KN5 export and packaging come in later phases (see the roadmap).

## Requirements

- Windows 10/11
- Python 3.11 or newer (tested on 3.14)
- Node.js 20 or newer (tested on 24)
- Assetto Corsa with [Content Manager](https://acstuff.club/app/) and **Custom Shaders Patch (CSP)** for testing tracks

## Setup and run

```powershell
git clone <this repo> TrackForge
cd TrackForge
.\start.bat          # or: powershell -ExecutionPolicy Bypass -File .\start.ps1
```

On the first run, `start.ps1`:
1. copies `.env.example` to `.env`
2. creates `backend\.venv` (it prefers the `py -3.11` launcher if that version is installed) and installs `requirements.txt`
3. runs `npm install` in `frontend\`

It then starts both servers:

| Service | URL |
|---|---|
| UI (Vite + React) | http://localhost:5173 |
| API (FastAPI) | http://127.0.0.1:8000 (docs at `/docs`) |

Press **Ctrl+C** to stop both.

### Running the servers by hand

```powershell
# API
cd backend; .\.venv\Scripts\python -m uvicorn app.main:app --reload --port 8000
# UI (in a second terminal)
cd frontend; npm run dev
```

### Configuration (`.env` at the repo root)

| Key | Default | Purpose |
|---|---|---|
| `MAPBOX_TOKEN` | *(empty)* | Public `pk.*` token for satellite/streets basemaps and the ground texture. Mapbox has a free tier. Without a token the map falls back to OSM raster tiles and the Satellite toggle is disabled. |
| `AC_INSTALL_PATH` | `C:\Program Files (x86)\Steam\steamapps\common\assettocorsa` | Where "Install to Assetto Corsa" copies tracks |
| `OVERPASS_URL` | `https://overpass-api.de/api/interpreter` | Overpass mirror |
| `TRACKFORGE_DATA_DIR` | `.\data` | Caches and build output |

The Mapbox token is exposed to the browser on purpose. Mapbox `pk.*` tokens are designed for client-side use; you can restrict yours to `http://localhost:5173` in the Mapbox console.

### Tests

```powershell
cd backend; .\.venv\Scripts\python -m pytest
cd frontend; npm run typecheck
```

## Using it

1. Search for a place, a road, or coordinates (`43.7384, 7.4246`).
2. **Road mode:** click along a road. Each click snaps to the nearest OSM centerline within 150 m, and consecutive points are joined along the road network using Dijkstra on the OSM graph. Points with no road nearby are joined with a straight line. The start marker is green and the finish marker is red. **Reverse** flips the driving direction. The width slider (50–1000 m each side) sets the terrain corridor, shown in translucent orange.
3. **Area mode:** click polygon corners, then click the first point or double-click to close the shape. Every drivable OSM road inside it is loaded and drawn.
4. Name the track (the slugified name becomes the folder id), pick options, and click **Build it** (available from Phase 3/4 onward).

## Architecture

```
frontend/  React + Vite + TS + MapLibre GL JS + zustand + turf (corridor buffer and area math)
backend/   FastAPI
  app/services/overpass.py   Overpass fetch, disk-cached per 0.02° tile (data/cache/overpass)
  app/services/routing.py    nearest-segment snapping + Dijkstra between waypoints
  app/services/geocode.py    Nominatim proxy (sets a proper User-Agent, throttled to 1 req/s)
```

The browser never calls OSM services directly. The backend proxies Nominatim and Overpass so it can send a proper User-Agent, throttle requests, and cache results, as both services' usage policies require.

### Mesh export choice: custom Python KN5 writer

TrackForge writes `.kn5` files **directly from Python** rather than driving Blender headless. Reasons:
- **No extra install.** Blender (about 1 GB) plus a third-party exporter add-on would be a hard dependency on every user's machine. A pure-Python writer needs only numpy.
- **Speed and reliability.** There's no 5–15 s Blender start-up per build and no add-on version drift across Blender releases.
- **Control.** We already have the meshes as numpy arrays, and the KN5 format (header, textures, materials, node tree with 16-bit-indexed meshes) is small and well documented by the modding community.

The exporter sits behind a `MeshExporter` interface (added in Phase 3), so a Blender-based exporter can be swapped in later without touching the pipeline.

## Roadmap

1. ✅ Scaffold, UI shell, search, drawing tools, snapping, corridor preview
2. OSM and elevation fetch (AWS Terrain Tiles), terrain/road mesh generation, three.js preview
3. KN5 writer and track folder packaging, validated with a flat 500 m test straight
4. Full pipeline (buildings, trees, walls), progress streaming, My maps, Install button
5. Polish: caching, error handling, unit tests (projection, road sweep, mesh splitting, KN5 writer)

## Testing in Content Manager

*(Filled in during Phase 3, once tracks are generated.)*

## Known limitations (so far)

- Road snapping ignores one-way restrictions on purpose (you can drive a track either way).
- The public Overpass server rate-limits heavy use. Requests retry with backoff, and tiles are cached on disk, so revisiting an area is instant.
- Area mode is capped at 64 cache tiles (about 12 × 12 km).

## Data attribution

- **Road, building and land-use data** © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, licensed under the **ODbL**. Generated tracks contain derived data and must keep this attribution.
- **Geocoding:** [Nominatim](https://nominatim.org/) / OpenStreetMap.
- **Basemap and satellite imagery:** © [Mapbox](https://www.mapbox.com/about/maps/), © Maxar (when a token is set); otherwise OSM standard tiles.
- **Elevation:** [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) (Terrarium encoding; sources include SRTM, USGS 3DEP, GMTED, ETOPO1 and others; see the dataset's attribution list).

TrackForge is not affiliated with Kunos Simulazioni, Assetto Corsa, BeamNG, or any track-generation service.
