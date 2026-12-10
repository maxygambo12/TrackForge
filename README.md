# TrackForge

TrackForge is a local web app that turns real-world map data (OpenStreetMap roads plus open elevation data) into a drivable **Assetto Corsa** track mod. You draw a road or an area on a satellite map, give it a name, and click **Build it**. TrackForge fetches the data, builds terrain and road meshes, writes a `.kn5`, packages a complete `content/tracks/<id>` folder, and can install it into your Assetto Corsa folder with one click.

## Requirements

- Windows 10/11
- Python 3.11 or newer (tested on 3.14)
- Node.js 20 or newer (tested on 24)
- Assetto Corsa, plus [Content Manager](https://acstuff.club/app/) and **Custom Shaders Patch (CSP)** to drive the tracks
- Optional: a free [Mapbox](https://account.mapbox.com/) public token (`pk.*`) for satellite imagery

## Setup and run

```powershell
cd TrackForge
.\start.bat          # or: powershell -ExecutionPolicy Bypass -File .\start.ps1
```

`start.ps1` does the setup on first run:
1. Copies `.env.example` to `.env`.
2. Creates `backend\.venv` (it prefers `py -3.11` when that version is installed) and installs `backend\requirements.txt`.
3. Runs `npm install` in `frontend\`.

It then starts both servers and opens the browser:

| Service | URL |
|---|---|
| UI (React + Vite) | http://localhost:5173 |
| API (FastAPI) | http://127.0.0.1:8000 (interactive docs at `/docs`) |

Press **Ctrl+C** to stop both.

You can also start the servers by hand:

```powershell
cd backend;  .\.venv\Scripts\python -m uvicorn app.main:app --reload --port 8000
cd frontend; npm run dev        # second terminal
```

### Configuration (`.env` at the repo root)

| Key | Default | Purpose |
|---|---|---|
| `MAPBOX_TOKEN` | *(empty)* | Public token for the satellite/streets basemap and the satellite ground texture. Without it, or if Mapbox refuses tiles, the map uses OSM tiles and terrain gets a procedural grass texture. |
| `AC_INSTALL_PATH` | `C:\Program Files (x86)\Steam\steamapps\common\assettocorsa` | Target folder for **Install to Assetto Corsa** |
| `OVERPASS_URL` | `https://overpass-api.de/api/interpreter` | Overpass mirror |
| `TRACKFORGE_DATA_DIR` | `.\data` | Caches and build output |

Restart `start.bat` after editing `.env`; Vite reads it only at startup. The Mapbox token reaches the browser by design: `pk.*` tokens are meant for client use, and you can restrict yours to `http://localhost:5173` in the Mapbox console.

## Using it

1. **Find a place.** Start typing and suggestions appear as you go. Search is typo-tolerant and accent-insensitive ("col de turni" finds Col de Turini, "nurburgring nordschliefe" finds the Nordschleife) and biased toward the area you're looking at. Circuits are matched explicitly. Use ↑/↓ and Enter to pick a suggestion. Pressing Enter on new text runs a deeper search that also queries Nominatim. Coordinates work in decimal (`43.7384, 7.4246`), DMS (`43°44'18"N 7°25'25"E`) or as Google Maps, OpenStreetMap or Apple Maps links. Recent searches show up when the box is empty.
2. **Draw it.**
   - *Road mode:* click a **start** point, then a **finish** point. TrackForge finds a street route between them automatically, using Mapbox Directions (with your token), the public OSRM server, or an offline Dijkstra router on OSM data, tried in that order. All of them route on OpenStreetMap roads. Google Directions isn't used: it needs billing, and its terms forbid deriving content from its routes.
     - Once start and finish are set, **every new click becomes a stop between them**, on the leg where it adds the least detour. Clicking right on the route inserts the stop exactly there. Drag **E** to move the finish.
     - **Drag** any point to move it. **Right-click** a point to remove it. **Undo** reverts any of these.
     - The side panel lists every point in driving order (S, 1, 2, …, E) with its street name, coordinates and the distance of each leg. Hover a row to highlight its marker, click it to zoom there, and use ↑/↓/× to reorder or delete.
     - **Avoid motorways** (Mapbox) keeps routes on smaller roads. **Reverse** re-routes in the opposite direction, because one-way streets differ.
     - The slider (50–1000 m each side) sets how much terrain is kept and is shown as the orange corridor. Ending near the start (closer than 25 m, on a road longer than 300 m) makes a loop.
   - *Area mode:* click polygon corners, then click the first point or double-click to close the shape. Every drivable OSM road inside it is loaded.
3. **Name it.** The slug becomes the folder id (`content/tracks/<id>`).
4. **Options:**
   - **All roads in the corridor** (on by default): every drivable street inside the width slider's corridor is modelled and joined to your road at seamless junctions.
   - **Buildings:** real OSM footprints and `building:part` sections at their tagged heights (`height`, `building:levels`, `min_height`, `roof:shape`, `roof:height`). Houses get gabled or hipped roofs, and facades match the building type. With satellite imagery, every roof is textured with its actual roof from the photo.
   - **Fill in missing buildings** (on by default): adds footprints from [Overture Maps](https://overturemaps.org/). Overture merges OSM with machine-learned footprints detected from satellite imagery (Microsoft and Google building datasets). Only footprints that don't overlap an OSM building are added.
   - **Bridges & tunnels** (on by default): OSM `bridge=*` sections get straight decks between their abutments instead of following the valley floor. A bridge over another road rises to 5.5 m clearance with 7% approach ramps. Each bridge has a concrete deck, parapet walls (with collision) and pillars down to the ground, and the terrain stays below the deck. `tunnel=*` sections run straight between portals, inside walls with a ceiling.
   - **Traffic lights & signs** (on by default): OSM traffic signals (one pole and head per direction, facing approaching traffic), stop, give-way and bus-stop signs, street lamps (plus automatic lamps every 35 m on roads tagged `lit=yes`), zebra crossings, and stop / give-way lines painted across the approaching lane at mapped stop and give-way signs. Poles have collision. Every lamp is also a real light at night (Custom Shaders Patch: a downward spot light under each head and a glowing lens, written to `extension/ext_config.ini`).
   - **Real 3D** (on by default): measured buildings and trees. Where a country publishes airborne LiDAR without an account — the United States (USGS 3DEP point clouds), the Netherlands, England, France, Flanders, North Rhine-Westphalia, Poland, Switzerland, Canada and New Zealand (national surface and terrain height grids) — every mapped building gets its measured height and roof shape (in the US, buildings no map has — often houses under trees — are added too), and every tree is placed at its real treetop with its real height. Everywhere else in the world, trees come from the global 1 m canopy height map (Meta & WRI): real treetops and heights, with the tree cover it shows filled at about one tree per 6 m. Each 600 m tile uses whichever source has data there, so a route crossing a border uses each side's survey and falls back to the canopy map where none exists. Height grids carry no laser-echo information, so in those countries they measure mapped buildings (and keep trees off roofs) but never add buildings — a dense tree crown and a small roof look too alike; Overture's ML footprints fill map gaps there. Only the US point clouds add buildings no map has. Countries that require an account or API key (Denmark, Finland, Sweden, Norway's API, …) are not included. Providers live in `backend/app/services/lidar.py` (point clouds) and `backend/app/services/dsm.py` (height grids).
   - **LiDAR ground** (on by default): wherever one of the Real 3D countries publishes laser data, the terrain and road heights come from its 1 m bare-ground model instead of the 5–30 m worldwide elevation: real embankments, cuttings, ditches and road gradients. It is matched to the worldwide data's height reference and fades into it over 30 m where coverage ends, and the road-height smoothing still applies, so roads stay smooth.
   - **Water** (on by default): lakes, ponds, reservoirs and rivers from OpenStreetMap become reflective water surfaces. Ponds and lakes are flat; rivers follow the valley down. On coasts the sea is filled in too (OpenStreetMap only draws coastlines, so TrackForge fills their sea side at sea level). The ground inside is lowered under the surface from a few metres in, so banks stay where the map draws them, and water is kept off roads.
   - **Works anywhere:** the route's country is looked up once (Photon), so signs, signal poles and stop lines go on the correct side in left-hand-traffic countries (UK, Ireland, Japan, Australia, India, South Africa, …), the line between opposing traffic is yellow where it is (the Americas, Korea, Norway, Finland, …), speed limits mapped as codes (`FR:rural`, `GB:nsl_single`, `DE:urban`, …) get their national default, and track names in any script get their own folder id.
   - **Guardrails at drop-offs** (on by default): where the ground falls away steeply beside a through road (at least 3 m down within 6.5 m of the shoulder) and the map has no barrier, a guardrail is added. Not on bridges or in tunnels, not across junctions or side roads, and never next to a mapped barrier.
   - **Tree species:** each tree is a broadleaf or a conifer: from the forest's OpenStreetMap `leaf_type` where mapped, else from its measured crown shape (narrow for its height = conifer), else from the climate (altitude and latitude). Heights come from the treetop itself, so pointed conifers keep their full height.
   - **Dirt and gravel roads:** roads OpenStreetMap tags as unpaved (`surface=gravel|dirt|unpaved|…`, rough `highway=track`) get a gravel texture without lane markings and a GRAVEL physics surface (about 80% of asphalt grip, slight vibration, dirt on the tyres).
   - **Trees**, **satellite ground texture** and **guardrails/walls** (placed where OpenStreetMap maps `barrier=guard_rail|jersey_barrier|concrete_block|wall|retaining_wall`, never on a road's lanes).
5. **Preview** builds the meshes and opens a three.js 3D viewer. **Build it** runs the whole pipeline, with live progress streamed over SSE, then offers **Install to Assetto Corsa**, **Download .zip** and **3D preview**.
6. **My maps** lists every build with its status. Each entry has buttons for 3D preview, open folder, zip, rebuild, install/reinstall and delete (delete can also uninstall).

Deep links: `http://localhost:5173/#maps` opens My maps, and `#preview=<track_id>` opens a build's 3D view.

### Downloading ahead of time

The first build of a long route in a LiDAR country downloads a lot (about 8 minutes for 24 km of US road; builds show a time-left estimate). To do that overnight, save the track in TrackForge, then from `backend/`:

```
python -m app.tools.prefetch <track_id>
```

It fetches everything the build needs into the caches and prints progress. If it is interrupted, run it again and it carries on. Afterwards, build in TrackForge as usual.

## Testing in Content Manager

1. Build a track and click **Install to Assetto Corsa**, or download the `.zip` and drop it onto Content Manager.
2. In Content Manager, go to **Drive → Practice** (or **Hotlap**), pick the track (search for its name or `trackforge`) and any car, then click **Go**.
   - Point-to-point roads use AB timing (`AC_AB_START/FINISH`). Loops use a normal timing line (`AC_TIME_0`). Hotlap mode spawns you before the start line.
3. If the track fails to load, open **Content Manager → About → Logs**, or `Documents\Assetto Corsa\logs\log.txt`, and search for the track id.

**Validation track:** `python -m app.tools.make_test_track --install` (run from `backend\` with the venv) builds and installs `trackforge_test_straight`, a flat 500 m straight with walls and no downloads. Use it to confirm KN5 loading on your machine. It was already installed during development.

## Pipeline

| Step | What happens |
|---|---|
| Search | Photon (komoot) plus Mapbox Geocoding v6 in parallel, plus Nominatim on Enter. Results are merged and re-ranked locally (fuzzy match, feature type, distance from the view). A failing provider is skipped for 60 s. |
| Fetching OSM | Overpass: drivable `highway=*` ways (cached on disk per 0.02° tile), plus buildings and vegetation for the selection |
| Elevation | AWS Terrain Tiles (Terrarium PNG, zoom 15→12 depending on size), stitched and bilinearly sampled, cached on disk |
| Centerlines | Projected to a local transverse-Mercator frame centred on the selection. Resampled every 2 m and smoothed. Widths and lane counts come from OSM `width`/`lanes`/`oneway` tags (3.5 m per lane, 5–24 m total); the route takes them from the OSM way it drives on (same direction), and lane markings match (a divider per lane, no centre line on one-way carriageways). In road mode the other carriageway of a divided road is always included. Elevation is smoothed with a moving average and grade-limited to 16%. Area mode pins heights at junctions. |
| Terrain | Delaunay mesh: about 2.5 m spacing in the road band and 6–20 m far away, plus crisp edge lines. Clipped to the corridor or area. Terrain sits 0.4 m below the road, meets the shoulder edge, then blends back to natural ground over 20 m (cuts and embankments, no bumps or gaps). UVs map to the satellite mosaic, split into ≤ 8192 px textures when larger. |
| Roads | Ribbon sweep with fold fixing on tight curves, 1.5 m shoulders, junction pads that rise out of the road (no lip), shoulder edges tucked under the roads they overlap, one surface mesh per lane marking; a slip road running alongside a bigger road is trimmed at its lane edge so it merges into it |
| Objects | Buildings: OSM footprints extruded to `height`, `building:levels` × 3.2 m, or 8 m by default. Trees: crossed alpha-tested crowns on solid trunks (with collision), from `natural=tree` nodes, tree rows, woods (a tree per ~35 m², 10–20 m tall) and parks/gardens (6–12 m); beyond 30 000 trees the ones nearest the route are kept. Buildings and trees are placed inside the corridor (`width_m` either side of the route). |
| KN5 | Pure-Python writer. Meshes are split to ≤ 65,000 vertices, textures are embedded as DDS (DXT1 or BGRA, full mip chains), shader `ksPerPixel` / `ksPerPixelAT` |
| Packaging | `<id>.kn5` (+ `<id>_objects.kn5` and `models.ini` when there are objects), `data/surfaces.ini`, `data/cameras.ini`, `data/map.ini`, `map.png`, `ui/ui_track.json`, `ui/preview.png`, `ui/outline.png`, `ai/fast_lane.ai`, `extension/ext_config.ini` |

### Assetto Corsa conventions

TrackForge follows these conventions, verified against Kunos tracks with the bundled KN5 reader:
- **Axes:** X = east, Y = up, Z = **south** (a pure rotation from east-north-up, so winding is preserved). Official clockwise circuits produce a clockwise AI line in (X, −Z).
- **Winding:** each triangle's edge cross product points along its vertex normal.
- **Physics surfaces:** `1ROAD_*` (lanes, shoulders, junctions), `1GRAVEL_*` (unpaved roads), `1GRASS_*` (terrain), `1WALL_*` (guardrails, barriers, building walls, tree trunks within 40 m of a road). Visual-only meshes such as roofs, tree crowns and distant trunks have no prefix. `surfaces.ini` defines ROAD, GRASS, KERB, GRAVEL and WALL.
- **Dummies:** `AC_START_n`, `AC_PIT_n` and `AC_HOTLAP_START_0`, placed 1 m above the surface, with local +Z along the road direction. Point-to-point roads get `AC_AB_START_L/R` and `AC_AB_FINISH_L/R`; loops get `AC_TIME_0_L/R`.

### Mesh export choice: custom Python KN5 writer

TrackForge writes `.kn5` files directly from Python (`backend/app/export/kn5_writer.py`) instead of driving Blender headless:
- **No heavy dependency.** Blender (about 1 GB) plus a third-party add-on would be required on every machine. The writer needs only numpy.
- **Fast and deterministic.** There's no Blender start-up per build and no add-on version drift. A typical 4 km road builds in seconds once data is cached.
- **Testable.** `kn5_reader.py` reads the files back, so tests check structure, winding, vertex limits and dummies.

The pipeline only talks to the `MeshExporter` protocol in `backend/app/export/exporter.py`. A Blender exporter (dump the `Scene` to FBX, then `blender --background --python export.py`) can be added in `get_exporter()` without touching anything else.

## Development

```powershell
cd backend;  .\.venv\Scripts\python -m pytest     # 35 tests, no network needed
cd frontend; npm run typecheck; npm run build
```

Tests cover projection, road sweep (winding, widths, folds, loops, walls, terrain blending), mesh splitting, the KN5 writer (round trip, splitting, groups, dummies), the DDS encoder, the AI file, and API validation, including an offline end-to-end build through the job queue.

Layout:

```
backend/app/
  main.py                 FastAPI routes (REST + SSE)
  geo/projection.py       local TM frame, ENU<->AC, slippy-tile math
  services/               overpass, osm_features, elevation, imagery, tiles, geocode, routing, jobs, installer
  pipeline/               network (centerlines), geometry (meshes), build (orchestrator), package (AC files), textures
  export/                 kn5_writer, kn5_reader, dds, exporter (interface), preview (GLB)
  tools/make_test_track.py
frontend/src/
  components/             MapView, MapControls, SidePanel, BuildModal, Preview3D, MyMaps, ...
  lib/                    store (drawing state), builds (jobs/SSE), api, geo
```

## Known limitations

- **Without a Mapbox token** the ground is textured with 10 m Sentinel-2 imagery (coarse, but real colours) and roofs keep their procedural texture.
- **Mapbox endpoints:** satellite imagery comes from the Mapbox **Static Tiles API** (`/styles/v1/mapbox/satellite-v9/tiles/512/...`). Newer accounts get HTTP 429 from the legacy v4 Raster Tiles API (`/v4/mapbox.satellite`), so TrackForge no longer uses it. If Mapbox refuses tiles anyway, the map falls back (satellite → streets → OSM) and builds use the Sentinel-2 imagery, with a warning.
- **Bridges and tunnels:** structure sections come from OSM tags. On the routed road they're matched to the OSM way running in the same direction. Tunnel portals are simply where the road meets the hillside (no portal facade). Under-bridge clearance is only enforced over roads, not over railways or rivers. Driving side and line colours come from the country the route starts in.
- **Why not reconstruct buildings from elevation data everywhere?** The free global elevation data is 5–30 m per pixel and mostly bare earth, while a house is about 10 m across. Buildings can only be measured where airborne LiDAR exists: TrackForge uses it automatically where a provider covers the route (see Real 3D above for the countries). Satellite photos can't texture walls either, since they're taken from above. TrackForge uses ML-detected footprints (Overture) plus satellite-textured roofs instead.
- **Junctions:** heights are pinned and covered by flat pads (about 2 cm above the ribbons). Complex interchanges can look rough.
- **Out-and-back routes:** if a via point sits on a dead-end side road, the route drives in and back out along the same road. The build then contains two overlapping ribbons there. Move the point onto the through road instead.
- **No pit lane:** pit boxes share the start-grid positions on the road.
- **AI:** `fast_lane.ai` is a racing line: the minimum-curvature path inside the road (1 m from each edge; it uses the whole road, including the oncoming lane), starting and finishing on the centre line at the timing gates, with a curvature-based speed profile and no spatial grid (AC builds the grid itself). Treat AI quality as experimental, especially on point-to-point roads.
- **Night lights need Custom Shaders Patch:** without CSP, lamps are just models.
- **Grass FX:** the CSP config enables grass FX on the terrain materials with roads as occluders. With satellite imagery, grass may also appear on fields, rooftops and so on visible in the imagery.
- **Elevation resolution:** outside the LiDAR countries, AWS Terrain Tiles are roughly 5–30 m per pixel depending on region, so small features are smoothed away.
- **Size limits:** selections up to 150 km². Very large areas mean large KN5s and long builds.
- **Draw distances:** trees, signs, poles, guardrails and buildings stop being drawn beyond a few hundred metres to a few kilometres (`backend/app/export/lods.py`), so long routes stay smooth in Assetto Corsa. Ground, roads, bridges and water are always drawn; collision is unaffected. Tracks built before this can be updated in place, without rebuilding: close Assetto Corsa, then from `backend/` run `python -m app.tools.set_lods --all`.
- **3D preview:** the browser preview shows every tree within 150 m of the route and a third of those further out (and no distant trunks), so it opens faster; the game gets them all.
- **Units:** the app shows miles where the browser language is US or UK English, kilometres elsewhere; click the totals to switch.
- **Trees:** a build places up to 1,500 trees per km of route (30,000–80,000), keeping the ones nearest the route when more are measured.
- **Interrupted builds:** if the app stops mid-build (the PC sleeps or shuts down), My maps shows the build as interrupted and Rebuild carries on with everything already downloaded. Keep the PC awake for long overnight builds.
- **Scale is 1:1:** geometry is in metres in a local transverse-Mercator frame with scale factor 1 (route length matches the geodesic distance to 6 decimal places). Use **Driver view** in the 3D preview to judge it from the driver's seat. In Assetto Corsa, a too-wide field of view makes everything look small: set the FOV for your monitor size and distance in Content Manager (Settings → Assetto Corsa → Video, or the in-game FOV app).
- **Buildings are not photogrammetry:** footprints, heights and roof shapes are real, but facades are procedural. Photorealistic 3D models (for example Google 3D Tiles) can't legally be extracted into a game. Buildings without OSM data are missing.
- **Side-road junctions:** side roads stop at the edge of the main road's surface and take its height. The ribbons may overlap slightly on the shoulder.
- **Playtesting:** generated tracks were validated structurally (KN5 read-back against Kunos conventions), not by driving every build in-game. Report anything odd from the AC log.

## Data attribution

- **Roads, buildings, land use:** © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, available under the **Open Database License (ODbL)**. Generated tracks contain derived data. Keep this attribution when sharing them.
- **Extra building footprints:** © [Overture Maps Foundation](https://overturemaps.org/), ODbL (OSM-derived) / CDLA-Permissive-2.0 (Microsoft ML Buildings, Google Open Buildings) as listed in each feature's sources.
- **Search:** [Photon](https://photon.komoot.io/) by komoot (OSM data), [Mapbox Geocoding](https://www.mapbox.com/), and [Nominatim](https://nominatim.org/) / OpenStreetMap. Nominatim is used only on explicit searches, never for autocomplete, and is limited to 1 request per second, per its usage policy.
- **Basemap and satellite imagery:** © [Mapbox](https://www.mapbox.com/about/maps/), © Maxar (Static Tiles API), when a token is configured; otherwise standard OSM tiles.
- **Tree canopy heights (worldwide):** Meta and World Resources Institute (WRI), [High Resolution Canopy Height Maps](https://registry.opendata.aws/dataforgood-fb-forests/), **CC BY 4.0** (Tolan et al. 2024).
- **LiDAR (United States):** U.S. Geological Survey [3D Elevation Program](https://www.usgs.gov/3d-elevation-program), public domain, via the [USGS LiDAR EPT](https://registry.opendata.aws/usgs-lidar/) open data on AWS.
- **LiDAR height grids:** Netherlands — [AHN](https://www.ahn.nl/) via PDOK, CC0. England — Environment Agency LiDAR Composite DSM/DTM, © Environment Agency, [Open Government Licence v3](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). France — IGN [LiDAR HD](https://geoservices.ign.fr/lidarhd) MNS/MNT, Licence Ouverte 2.0. Flanders — Digitaal Hoogtemodel Vlaanderen II, © Digitaal Vlaanderen, Modellicentie Gratis Hergebruik. North Rhine-Westphalia — © Geobasis NRW, dl-de/zero-2-0. Poland — NMPT/NMT, © GUGiK. Switzerland — swissSURFACE3D Raster / swissALTI3D, © swisstopo (open government data). Canada — NRCan HRDEM, Open Government Licence – Canada. New Zealand — LINZ national DSM/DEM, CC BY 4.0.
- **Fallback imagery (no Mapbox token):** Sentinel-2 cloudless 2017 — https://s2maps.eu by EOX IT Services GmbH (contains modified Copernicus Sentinel data 2017), **CC BY 4.0**.
- **Country lookup:** [Photon](https://photon.komoot.io/) reverse geocoding (OSM data).
- **Elevation:** [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) (Terrarium encoding). Sources include SRTM, USGS 3DEP/NED, GMTED2010, ETOPO1 and others; see the dataset's [attribution](https://github.com/tilezen/joerd/blob/master/docs/attribution.md).

TrackForge is an independent project and is not affiliated with Kunos Simulazioni, Assetto Corsa, BeamNG, Mapbox or any track-generation service. All textures are procedurally generated.

## License

The TrackForge code is released under the [MIT License](LICENSE). The map, elevation, LiDAR and imagery data it downloads keep their own licences (see [Data attribution](#data-attribution)), and tracks built from them contain derived data under those terms.
