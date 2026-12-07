"""Build orchestrator: request -> Scene -> KN5 + Assetto Corsa track folder."""
from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep

from ..export.dds import dds_bgra, dds_dxt1
from ..export.exporter import get_exporter
from ..export.preview import write_glb
from ..geo.projection import LocalProjection, enu_to_ac
from ..services import geocode
from ..services.country import country_at
from ..services.elevation import load_heightmap
from ..services.imagery import load_satellite, load_sentinel, tile_source as imagery_tile_source, token as imagery_token
from ..services.lidar import providers_for as lidar_providers_for
from ..services.osm_features import Building, Features, fetch_coastlines, fetch_features
from ..services.overture import fetch_buildings as fetch_overture_buildings
from ..services.overpass import roads_in_bbox
from ..services.tiles import tile_bounds
from . import furniture as F
from . import geometry as G
from .furniture import build_furniture
from . import package as PK
from . import textures as TX
from .meshutil import MeshBuilder, cumlen, grid_chunks, submesh
from .network import UNPAVED_KEY, Network, area_mode, road_mode_with_side_roads, road_samples, road_surface
from . import real3d as R3
from .sat_trees import satellite_trees
from .scene import Dummy, Material, Mesh, Scene, Texture, dummy_matrix, vertex_normals

STEPS = [
    ("osm", "Fetching OSM data"),
    ("elevation", "Elevation"),
    ("terrain", "Terrain mesh"),
    ("roads", "Roads"),
    ("objects", "Objects"),
    ("kn5", "Writing KN5"),
    ("package", "Packaging"),
]

TRACKFORGE_MARKER = "trackforge.json"


@dataclass
class BuildOptions:
    buildings: bool = True
    trees: bool = True
    satellite: bool = True
    walls: bool = False
    side_roads: bool = True  # road mode: also model every road inside the corridor
    fill_buildings: bool = True  # add Overture (ML) footprints where OSM has no building
    real_3d: bool = True  # measured buildings / trees: local LiDAR, else the worldwide canopy map
    auto_guardrails: bool = True  # guardrails where the ground drops steeply beside a through road
    lidar_terrain: bool = True  # laser-measured ground (1 m) for roads and terrain where published
    water: bool = True  # lakes, ponds and rivers as water surfaces
    bridges: bool = True
    street_furniture: bool = True  # traffic lights, signs, lamps, zebra crossings


@dataclass
class BuildRequest:
    name: str
    track_id: str
    mode: str  # "road" | "area"
    path: list[list[float]] = field(default_factory=list)  # [[lon, lat], ...]
    polygon: list[list[float]] = field(default_factory=list)
    width_m: float = 300.0
    options: BuildOptions = field(default_factory=BuildOptions)

    @staticmethod
    def from_dict(d: dict) -> "BuildRequest":
        d = dict(d)
        d["options"] = BuildOptions(**d.get("options", {}))
        return BuildRequest(**d)


class BuildCancelled(Exception):
    pass


ProgressFn = Callable[[str, float, str], None]


def _preview_img(img: Image.Image, max_side: int = 2048) -> Image.Image:
    im = img.copy()
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    return im


def _pow2(n: int, cap: int) -> int:
    return int(min(cap, 2 ** max(2, round(math.log2(max(4, n))))))


class Builder:
    def __init__(self, req: BuildRequest, out_dir: Path, progress: ProgressFn,
                 cancelled: Callable[[], bool] = lambda: False, offline: bool = False):
        """offline=True: flat ground, no OSM/imagery downloads (used for the test track)."""
        self.offline = offline
        self.req = req
        self.out = out_dir
        self.progress = progress
        self.cancelled = cancelled
        self.scene = Scene()
        self.stats: dict = {}
        self.warnings: list[str] = []
        self._eta_start: dict = {}
        self.water: list = []

    # ------------------------------------------------------------------ helpers
    def eta(self, label, f):
        """label + ' (about N min left)' for a long download loop at fraction f."""
        now = time.time()
        start = self._eta_start.setdefault(label, now)
        if f <= 0.02 or now - start < 20:
            return label
        left = (now - start) * (1 - f) / f
        return f"{label} ({f * 100:.0f}%, about {max(1, round(left / 60))} min left)"

    def p(self, step, frac, msg=""):
        if self.cancelled():
            raise BuildCancelled()
        self.progress(step, float(frac), msg)

    def add_mesh(self, name, material, pos_enu, uv, idx, normals_enu=None, chunk: float | None = 400.0, **kw):
        """ENU arrays -> AC frame Mesh(es), optionally chunked on a spatial grid."""
        if len(idx) == 0:
            return
        pos = enu_to_ac(pos_enu)
        pos[:, 1] -= self.base
        nrm = enu_to_ac(normals_enu) if normals_enu is not None else vertex_normals(pos, idx)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        groups = grid_chunks(pos, idx, chunk) if chunk else [np.arange(len(idx))]
        for k, tri_ids in enumerate(groups):
            p, n, u, t = submesh(pos, nrm, uv, idx, tri_ids) if len(groups) > 1 else (pos, nrm, uv, idx)
            self.scene.meshes.append(Mesh(f"{name}_{k}" if len(groups) > 1 else name, material,
                                          p.astype(np.float32), n.astype(np.float32),
                                          np.asarray(u, np.float32), t.astype(np.int64), **kw))

    def material(self, name, tex_name, img: Image.Image, alpha=False, **props):
        if tex_name not in self.scene.textures:
            data = dds_bgra(img) if alpha else dds_dxt1(img)
            self.scene.add_texture(Texture(tex_name, data, _preview_img(img, 1024)))
        self.scene.add_material(Material(
            name, shader="ksPerPixelAT" if alpha else "ksPerPixel",
            textures={"txDiffuse": tex_name}, props=props, alpha_tested=alpha,
        ))

    # ------------------------------------------------------------------ steps
    def run(self, preview_only: bool = False) -> dict:
        try:
            return self._run(preview_only)
        finally:  # the per-build LiDAR tile store is temporary (also on errors / cancel)
            if getattr(self, "_gc", None) is not None:
                self._gc.clear()
                self._gc = None

    def _run(self, preview_only: bool = False) -> dict:
        t0 = time.time()
        req = self.req
        opt = req.options

        # 01 OSM ------------------------------------------------------------
        self.p("osm", 0.05, "Preparing selection")
        if req.mode == "road":
            if len(req.path) < 2:
                raise ValueError("Draw a road with at least two points first.")
            sel = np.asarray(req.path, dtype=float)
        else:
            if len(req.polygon) < 3:
                raise ValueError("Draw an area with at least three corners first.")
            sel = np.asarray(req.polygon, dtype=float)
        self.proj = LocalProjection.for_points(sel)
        # which side of the road traffic keeps to (signs, signals, stop lines) and the country
        self.country = {"iso": "", "left_hand": False, "source": "offline"} if self.offline else             country_at(float(sel[0][0]), float(sel[0][1]))
        self.stats["country"] = self.country.get("iso") or "?"
        self.stats["driving_side"] = "left" if self.country.get("left_hand") else "right"
        if req.mode == "road":
            line = LineString(self.proj.fwd_pts(sel))
            domain = line.buffer(float(req.width_m), quad_segs=8)
        else:
            domain = Polygon(self.proj.fwd_pts(sel))
            if not domain.is_valid:
                domain = domain.buffer(0)
        if domain.area > 150e6:
            raise ValueError(f"Selection is {domain.area / 1e6:.0f} km²; the limit is 150 km². Draw a smaller area.")
        bb_ll = self.proj.inv_pts(np.asarray(domain.buffer(60).exterior.coords))
        bbox = (bb_ll[:, 0].min(), bb_ll[:, 1].min(), bb_ll[:, 0].max(), bb_ll[:, 1].max())
        self.p("osm", 0.2, "Downloading road network")
        # only download road tiles the corridor actually touches (long diagonal routes)
        dom_ll_poly = Polygon(self.proj.inv_pts(np.asarray(domain.buffer(80).exterior.coords)))
        dom_ll_prep = prep(dom_ll_poly)
        self._bbox = bbox
        self._tile_filter = lambda w, s, e, n: dom_ll_prep.intersects(box(w, s, e, n))
        ways = [] if self.offline else roads_in_bbox(
            bbox, max_tiles=400, tile_filter=lambda w, s, e, n: dom_ll_prep.intersects(box(w, s, e, n)))
        feats = None
        if (opt.buildings or opt.trees or opt.street_furniture or opt.walls or opt.water) and not self.offline:
            self.p("osm", 0.6, "Downloading buildings, vegetation and barriers")
            try:
                feats = fetch_features(  # only the map tiles the corridor touches
                    bbox, tile_filter=lambda w, s, e, n: dom_ll_prep.intersects(box(w, s, e, n)),
                    progress=lambda f: self.p("osm", 0.6 + 0.1 * f, self.eta(
                        "Downloading buildings, vegetation and barriers", f)))
            except Exception as ex:  # objects are optional; don't fail the build
                self.progress("osm", 0.7, f"OSM buildings/trees unavailable: {ex}")
                self.warnings.append(f"OSM buildings/trees skipped: {ex}")
                feats = Features([], [], [], [])
            if opt.buildings and opt.fill_buildings:
                self.p("osm", 0.75, "Filling missing buildings (Overture: OSM + ML footprints)")
                try:
                    extra = merge_missing_buildings(feats.buildings, fetch_overture_buildings(bbox))
                    feats.buildings.extend(extra)
                    self.stats["buildings_added_overture"] = len(extra)
                except Exception as ex:
                    self.warnings.append(f"Extra building footprints unavailable: {ex}")
        self.p("osm", 1.0, f"{len(ways)} road ways")

        # 02 Elevation ------------------------------------------------------
        self.p("elevation", 0.0, "Downloading terrain tiles")
        hm = FlatHeightmap() if self.offline else load_heightmap(
            bbox, progress=lambda f: self.p("elevation", 0.1 + 0.6 * f, "Downloading terrain tiles"))
        if opt.lidar_terrain and not self.offline:
            hm = self._lidar_terrain(hm, domain)
        self.p("elevation", 0.8, "Building road centerlines")
        if req.mode == "road":
            if opt.side_roads:
                self.p("elevation", 0.85, "Adding side roads inside the corridor")
                net = road_mode_with_side_roads(req.path, ways, self.proj, hm, domain, structures=opt.bridges)
            else:  # the route alone, plus the other carriageway wherever it is a divided road
                net = road_mode_with_side_roads(req.path, ways, self.proj, hm, domain, structures=opt.bridges,
                                                carriageways_only=True)
        else:
            net = area_mode(req.polygon, ways, self.proj, hm, structures=opt.bridges)
            domain = unary_union([domain, G_road_band(net, 25.0)])
        self.net, self.domain = net, domain
        self.p("elevation", 1.0, f"Elevation zoom {hm.mosaic.zoom}"
               + (" + LiDAR ground" if getattr(hm, "tiles", None) else ""))

        def natural(xy):
            lon, lat = self.proj.inv(xy[:, 0], xy[:, 1])
            return hm.sample(lon, lat)

        samples = road_samples(net)
        self.water = []
        if opt.water and (feats is not None and feats.water or not self.offline):
            natural = self._water(feats, natural, net, domain)
        model = G.TerrainModel(natural, samples)
        self.model = model

        # 03 Terrain ---------------------------------------------------------
        self.p("terrain", 0.05, "Placing terrain vertices")
        pts2d, sn, sf = G.terrain_points(domain, net, model)
        self.p("terrain", 0.3, f"Triangulating {len(pts2d):,} points")
        tpos, ttri = G.terrain_mesh(domain, pts2d, model)
        self.base = float(np.floor(min(tpos[:, 2].min(), samples[:, 2].min()) - 1.0))
        self.p("terrain", 0.5, "Texturing terrain")
        sat = None
        if opt.satellite and not self.offline:
            dom_ll = Polygon(self.proj.inv_pts(np.asarray(domain.buffer(30).convex_hull.exterior.coords)))

            def need(z, x, y):
                return dom_ll.intersects(box(*tile_bounds(z, x, y)))
            problem = None
            if not imagery_token():
                problem = "No MAPBOX_TOKEN set"
            else:
                try:
                    sat = load_satellite(bbox, progress=lambda f: self.p("terrain", 0.5 + 0.3 * f, "Downloading satellite imagery"),
                                         tile_filter=need)
                except BuildCancelled:
                    raise
                except Exception as ex:
                    problem = f"Mapbox imagery unavailable ({ex})"
            if sat is None:  # keyless fallback: 10 m Sentinel-2 imagery, worldwide
                try:
                    sat = load_sentinel(bbox, progress=lambda f: self.p(
                        "terrain", 0.5 + 0.3 * f, "Downloading Sentinel-2 imagery (10 m)"), tile_filter=need)
                    self.sat_coarse = True
                    self.stats["imagery"] = "Sentinel-2 cloudless 2017 (EOX, CC BY 4.0)"
                    self.warnings.append(f"{problem or 'Mapbox imagery unavailable'}: the ground uses 10 m "
                                         "Sentinel-2 imagery instead (add a Mapbox token for sharp imagery).")
                except BuildCancelled:
                    raise
                except Exception as ex:
                    sat = None
                    msg = f"{problem or 'Satellite imagery unavailable'}; Sentinel-2 failed too ({ex}): procedural grass"
                    self.progress("terrain", 0.8, msg)
                    self.warnings.append(msg)
            else:
                self.stats["imagery"] = "Mapbox satellite"
        self.terrain_materials = []
        self.sat_tiles = []
        tnrm = vertex_normals(tpos, ttri)
        if sat is not None:
            self._satellite_terrain(sat, tpos, ttri, tnrm)
        else:
            self.material("terrain_grass", "grass.dds", TX.grass(), ksAmbient=0.4, ksDiffuse=0.5)
            self.terrain_materials.append("terrain_grass")
            self.add_mesh("1GRASS_terrain", "terrain_grass", tpos, tpos[:, :2] / 16.0, ttri, tnrm, cast_shadows=False)
        self.sat = sat
        if self.water:
            from . import water as W
            wmb = MeshBuilder()
            W.water_mesh(self.water, wmb)
            if not wmb.empty():
                self.material("water", "water.dds", TX.water(), ksAmbient=0.35, ksDiffuse=0.3,
                              ksSpecular=0.9, ksSpecularEXP=80.0)
                pos, uv, nrm, idx = wmb.arrays()
                self.add_mesh("water_surface", "water", pos, uv, idx, nrm, cast_shadows=False)
        self.stats["terrain_vertices"] = int(len(tpos))
        self.stats["terrain_triangles"] = int(len(ttri))
        self.p("terrain", 1.0, f"{len(ttri):,} terrain triangles")

        # 04 Roads -------------------------------------------------------------
        self.p("roads", 0.1, "Sweeping road ribbons")
        self.material("road_asphalt_plain", "asphalt_plain.dds", TX.asphalt(center_line=False), ksAmbient=0.4, ksDiffuse=0.45)
        self.material("road_shoulder", "shoulder.dds", TX.shoulder(), ksAmbient=0.4, ksDiffuse=0.45)
        roads_mb, sh_mb, j_mb = G.build_road_surfaces(net)
        for key, mb in sorted(roads_mb.items()):  # one material per lane marking (lanes, one-way)
            if key == UNPAVED_KEY:  # dirt / gravel: its own look and grip (GRAVEL in surfaces.ini)
                self.material("road_gravel", "gravel_road.dds", TX.gravel_road(), ksAmbient=0.45, ksDiffuse=0.5)
                pos, uv, nrm, idx = mb.arrays()
                self.add_mesh("1GRAVEL_surface", "road_gravel", pos, uv, idx, nrm, cast_shadows=False)
                self.stats["unpaved_m"] = round(sum(
                    float(np.sum(np.diff(ln.s[:len(ln.xy)])[np.asarray(ln.unpaved, bool)[1:]]))
                    for ln in net.lines if ln.unpaved is not None), 0)
                continue
            lanes, oneway = key // 2, bool(key % 2)
            yc = not oneway and self.country.get("iso", "") in YELLOW_CENTRE
            tag = f"{lanes}{'o' if oneway else ''}{'y' if yc else ''}"
            mat = f"road_asphalt_{tag}"
            self.material(mat, f"asphalt_{tag}.dds", TX.asphalt(lanes=lanes, oneway=oneway, yellow_centre=yc),
                          ksAmbient=0.4, ksDiffuse=0.45)
            pos, uv, nrm, idx = mb.arrays()
            self.add_mesh(f"1ROAD_surface_{lanes}{'o' if oneway else ''}", mat, pos, uv, idx, nrm, cast_shadows=False)
        pos, uv, nrm, idx = sh_mb.arrays()
        self.add_mesh("1ROAD_shoulder", "road_shoulder", pos, uv, idx, nrm, cast_shadows=False)
        if not j_mb.empty():
            pos, uv, nrm, idx = j_mb.arrays()
            self.add_mesh("1ROAD_junction", "road_asphalt_plain", pos, uv, idx, nrm, cast_shadows=False)
        if opt.bridges and any(ln.struct is not None and ln.struct.any() for ln in net.lines):
            self.p("roads", 0.45, "Building bridges and tunnels")
            self.material("concrete", "concrete.dds", TX.concrete(), ksAmbient=0.45, ksDiffuse=0.5)
            c_mb, s_mb, r_mb = MeshBuilder(), MeshBuilder(), MeshBuilder()
            surf = road_surface(net)
            # no parapet where another road meets or runs alongside the deck at the same level
            n_struct = sum(G.build_structures(
                ln, model, c_mb, s_mb, r_mb,
                skip_fn=lambda pts, z, li=li: np.isfinite(surf.top(pts, z, exclude=li, tol=1.0)))
                for li, ln in enumerate(net.lines))
            for name, mb in (("bridge_deck", c_mb), ("1WALL_structure", s_mb), ("1WALL_parapet", r_mb)):
                pos, uv, nrm, idx = mb.arrays()
                self.add_mesh(name, "concrete", pos, uv, idx, nrm, cast_shadows=True)
            self.stats["bridges_tunnels"] = int(n_struct)
        if opt.walls or opt.auto_guardrails:
            # barriers where OpenStreetMap maps them (guard rails, jersey barriers, walls) ...
            barriers = [(self.proj.fwd_pts(np.asarray(ls.coords)), kind)
                        for ls, kind in (feats.barriers if feats and opt.walls else [])]
            if opt.auto_guardrails:  # ... and guardrails where the ground falls away beside the road
                auto = G.dropoff_guardrails(net, model.natural_fn, existing=barriers)
                self.stats["guardrails_dropoff_m"] = round(sum(float(cumlen(xy)[-1]) for xy, _ in auto), 0)
                barriers += auto
            self.p("roads", 0.6, f"Adding {len(barriers)} barriers")
            self.material("wall_guardrail", "guardrail.dds", TX.guardrail(), ksAmbient=0.4, ksDiffuse=0.5, ksSpecular=0.2, ksSpecularEXP=20)
            self.material("concrete", "concrete.dds", TX.concrete(), ksAmbient=0.45, ksDiffuse=0.5)
            rail_mb, conc_mb = MeshBuilder(), MeshBuilder()
            self.stats["barriers"] = G.build_barriers(barriers, net, model, rail_mb, conc_mb, domain=domain)
            for name, mat, mb in (("1WALL_rail", "wall_guardrail", rail_mb), ("1WALL_barrier", "concrete", conc_mb)):
                if not mb.empty():
                    pos, uv, nrm, idx = mb.arrays()
                    self.add_mesh(name, mat, pos, uv, idx, nrm, cast_shadows=True)
        self.stats["road_length_m"] = float(sum(ln.length for ln in net.lines))
        self.p("roads", 1.0, f"{self.stats['road_length_m'] / 1000:.2f} km of road")

        # 05 Objects -------------------------------------------------------------
        self._objects(feats, opt)

        # spawns / timing (needed by the preview too, for the start marker)
        self._dummies()
        glb_path = self.out / "preview.glb"
        self.out.mkdir(parents=True, exist_ok=True)
        self.p("objects", 0.95, "Writing 3D preview")
        write_glb(self.scene, glb_path)
        # where the driver sits, for the viewer's "driver view" (AC frame == glTF frame, metres)
        start = next((d for d in self.scene.dummies if d.name == "AC_START_0"), None)
        if start is not None:
            (self.out / "preview.json").write_text(json.dumps({
                "start": {"pos": start.matrix[3, :3].round(3).tolist(), "fwd": start.matrix[2, :3].round(4).tolist()},
                "units": "metres",
            }))
        self.stats.update(self.scene.stats())

        if preview_only:
            self.stats["seconds"] = round(time.time() - t0, 1)
            return {"stats": self.stats, "preview": glb_path.name, "warnings": self.warnings}

        # 06 KN5 ---------------------------------------------------------------
        track_dir = self.out / "track" / req.track_id
        if track_dir.exists():
            shutil.rmtree(track_dir)
        for sub in ("data", "ui", "ai", "extension"):
            (track_dir / sub).mkdir(parents=True, exist_ok=True)
        self.p("kn5", 0.1, f"Encoding {self.stats['vertices']:,} vertices")
        files = get_exporter("kn5").export(self.scene, track_dir, req.track_id)
        self.stats["kn5_files"] = [f.name for f in files]
        self.stats["kn5_bytes"] = int(sum(f.stat().st_size for f in files))
        self.p("kn5", 1.0, f"{self.stats['kn5_bytes'] / 1e6:.1f} MB")

        # 07 Package -----------------------------------------------------------
        self._package(track_dir, files)
        self.stats["seconds"] = round(time.time() - t0, 1)
        return {"stats": self.stats, "preview": glb_path.name, "track_dir": str(track_dir), "warnings": self.warnings}

    # ------------------------------------------------------------------ pieces
    def _satellite_terrain(self, sat, tpos, ttri, tnrm, max_tex=8192, margin=64):
        self.sat_tiles = []
        img = sat.image
        H, W = img.shape[:2]
        lon, lat = self.proj.inv(tpos[:, 0], tpos[:, 1])
        px, py = sat.pixel_of(lon, lat)
        nx = 1 if W <= max_tex else math.ceil(W / (max_tex - 2 * margin))
        ny = 1 if H <= max_tex else math.ceil(H / (max_tex - 2 * margin))
        cw, ch = math.ceil(W / nx), math.ceil(H / ny)
        cx = px[ttri].mean(1)
        cy = py[ttri].mean(1)
        ti = np.clip((cx // cw).astype(int), 0, nx - 1)
        tj = np.clip((cy // ch).astype(int), 0, ny - 1)
        k = 0
        for j in range(ny):
            for i in range(nx):
                tri_ids = np.nonzero((ti == i) & (tj == j))[0]
                if len(tri_ids) == 0:
                    continue
                x0, y0 = i * cw, j * ch
                x1, y1 = min(W, x0 + cw), min(H, y0 + ch)
                ex0, ey0 = (max(0, x0 - margin), max(0, y0 - margin)) if nx * ny > 1 else (0, 0)
                ex1, ey1 = (min(W, x1 + margin), min(H, y1 + margin)) if nx * ny > 1 else (W, H)
                crop = Image.fromarray(img[ey0:ey1, ex0:ex1])
                tw, th = _pow2(crop.width, max_tex), _pow2(crop.height, max_tex)
                crop = crop.resize((tw, th), Image.LANCZOS)
                name = f"terrain_sat_{k}"
                self.material(name, f"{name}.dds", crop, ksAmbient=0.55, ksDiffuse=0.3)
                self.sat_tiles.append((name, (x0, y0, x1, y1), (ex0, ey0, ex1, ey1)))
                self.terrain_materials.append(name)
                uv = np.column_stack([(px - ex0) / (ex1 - ex0), (py - ey0) / (ey1 - ey0)])
                p, n, u, t = submesh(tpos, tnrm, uv, ttri, tri_ids)
                self.add_mesh(f"1GRASS_terrain_t{k}", name, p, u, t, n, cast_shadows=False)
                k += 1

    def _water(self, feats, natural, net, domain):
        """Water bodies (self.water) and the ground function with their beds carved."""
        from . import water as W
        polys = []
        for g in (feats.water if feats is not None else []):
            if isinstance(g, tuple):  # river centre line + width
                line, width = g
                ln = LineString(self.proj.fwd_pts(np.asarray(line.coords)))
                polys.append(ln.buffer(width / 2, cap_style="flat"))
            else:
                p = Polygon(self.proj.fwd_pts(np.asarray(g.exterior.coords)),
                            [self.proj.fwd_pts(np.asarray(r.coords)) for r in g.interiors])
                polys.append(p if p.is_valid else p.buffer(0))
        keep_out = G_road_band(net, G.SHOULDER + 3.0)
        try:
            self.water = W.water_bodies(polys, natural, keep_out=keep_out, domain=domain) if polys else []
        except Exception as ex:
            self.warnings.append(f"Water skipped: {ex}")
            self.water = []
        # the sea: OSM only draws coastlines, so fill the sea side of them (only near sea level)
        if not self.offline and self._near_sea_level(natural, domain):
            try:
                coast_ll = fetch_coastlines(self._bbox, tile_filter=self._tile_filter)
                coast = [LineString(self.proj.fwd_pts(np.asarray(c.coords))) for c in coast_ll]
                sea = W.sea_bodies(coast, domain, keep_out=keep_out)
                if self.water:  # lakes / harbour basins already mapped stay as they are
                    lakes = unary_union([w.poly for w in self.water])
                    sea = [w for w in sea if w.poly.difference(lakes).area > W.MIN_AREA]
                self.water += sea
                self.stats["sea_areas"] = len(sea)
            except Exception as ex:
                self.warnings.append(f"Sea skipped: {ex}")
        self.stats["water_bodies"] = len(self.water)
        return W.carve(natural, self.water)

    def _near_sea_level(self, natural, domain, below=30.0):
        """Any ground within the selection below `below` m (else no sea can be in it)."""
        x0, y0, x1, y1 = domain.bounds
        step = max(50.0, np.sqrt((x1 - x0) * (y1 - y0) / 4000))
        gx, gy = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
        P = np.column_stack([gx.ravel(), gy.ravel()])
        P = P[shapely.contains_xy(domain, P[:, 0], P[:, 1])]
        return bool(len(P)) and float(np.min(natural(P))) < below

    def _grid_cache(self):
        """Per-build store of processed LiDAR tiles shared by the ground and objects passes."""
        if getattr(self, "_gc", None) is None:
            self._gc = R3.GridCache(self.out / "_lidar_tiles")
        return self._gc

    def _lidar_terrain(self, hm, domain):
        """The heightmap with laser-measured bare ground wherever a survey covers the selection."""
        area = domain.buffer(60)
        dom_ll = Polygon(self.proj.inv_pts(np.asarray(area.convex_hull.exterior.coords)))
        try:
            providers = lidar_providers_for(dom_ll)
        except Exception as ex:
            self.warnings.append(f"LiDAR coverage lookup failed: {ex}")
            return hm
        if not providers:
            return hm
        try:
            lhm = R3.lidar_ground(providers, area, self.proj, hm, progress=lambda f: self.p(
                "elevation", 0.7 + 0.1 * f, self.eta("Reading laser-measured ground (LiDAR)", f)),
                grid_cache=self._grid_cache())
        except BuildCancelled:
            raise
        except Exception as ex:
            self.warnings.append(f"LiDAR ground skipped: {ex}")
            return hm
        self._failed_providers = set(lhm.failed)  # don't wait on them again for buildings / trees
        for e in lhm.errors:  # a survey's server failed: say so (the build used coarse ground there)
            self.warnings.append(f"LiDAR ground partly unavailable, used the worldwide elevation there: {e}")
        if not lhm.tiles:
            return hm
        self.stats["terrain_source"] = ", ".join(sorted(lhm.used, key=lambda n: -lhm.used[n])) + " (1 m LiDAR ground)"
        return lhm

    def _real_3d(self, feats, opt):
        """Local LiDAR / national height grids wherever a country publishes them: give mapped
        buildings their measured height and roof, add the buildings no map has, and return
        (measured trees (P, H, W), the measured part of the domain). None when nothing covers
        the route (the canopy map then supplies all trees)."""
        domain = self.domain
        dom_ll = Polygon(self.proj.inv_pts(np.asarray(domain.convex_hull.exterior.coords)))
        try:
            providers = lidar_providers_for(dom_ll)
        except Exception as ex:
            self.warnings.append(f"LiDAR coverage lookup failed: {ex}")
            return None
        providers = [p for p in providers if p.name not in getattr(self, "_failed_providers", set())]
        if not providers:
            return None
        self.p("objects", 0.02, "Measuring buildings and trees from LiDAR")
        existing, measured = [], {}
        if feats is not None:
            w, s, e, n = dom_ll.bounds
            near = [b for b in feats.buildings if b.polygon.bounds[2] >= w and b.polygon.bounds[0] <= e
                    and b.polygon.bounds[3] >= s and b.polygon.bounds[1] <= n]
            existing = [(Polygon(self.proj.fwd_pts(np.asarray(b.polygon.exterior.coords))), b) for b in near]
            existing = [(p if p.is_valid else p.buffer(0), b) for p, b in existing]
            existing = [(p, b) for p, b in existing if p.geom_type == "Polygon" and not p.is_empty]
        try:
            lb, trees, covered, used = R3.lidar_buildings_and_trees(
                providers, domain, self.proj, progress=lambda f: self.p(
                    "objects", 0.02 + 0.08 * f, self.eta("Measuring buildings and trees from LiDAR", f)),
                footprints=[p for p, _ in existing], measured=measured, grid_cache=self._grid_cache())
        except BuildCancelled:
            raise
        except Exception as ex:
            self.warnings.append(f"LiDAR skipped: {ex}")
            return None
        if not used:
            return None
        names = ", ".join(sorted(used, key=lambda n: -used[n]))
        self.stats["lidar"] = names
        self.stats["lidar_buildings"] = len(lb)
        for i, (h, roof) in measured.items():  # every mapped building: its measured height
            b = existing[i][1]
            if not b.height or b.height < 3.0:  # a mapped height / levels count beats a guess
                b.height = h
            if roof and not b.roof_shape:
                b.roof_shape, b.roof_height = "gabled", roof
        self.stats["buildings_measured"] = len(measured)
        if opt.buildings and lb and feats is not None:
            added = R3.apply_lidar_buildings(existing, lb)
            for poly, h, roof in added:
                ll = Polygon(self.proj.inv_pts(np.asarray(poly.exterior.coords)))
                feats.buildings.append(Building(ll, h, None, kind="yes", roof_shape="gabled" if roof else "flat",
                                                roof_height=roof or None))
            self.stats["buildings_added_lidar"] = len(added)
        self.stats["trees_source"] = names
        return trees, covered

    def _objects(self, feats, opt):
        net, model, domain = self.net, self.model, self.domain
        if feats is None or not (opt.buildings or opt.trees or opt.street_furniture):
            self.p("objects", 1.0, "Skipped")
            return
        band = G_road_band(net, G.SHOULDER + 0.3)  # paved road + shoulder: no buildings on it
        real_trees = self._real_3d(feats, opt) if opt.real_3d and not self.offline else None
        n_b = 0
        b_polys_enu = []
        if opt.buildings and feats.buildings:
            self.p("objects", 0.1, f"Modelling {len(feats.buildings)} buildings")
            centre_line = LineString(net.main.xy)
            band_p, dom_p = prep(band), prep(domain)
            cand = []
            for b in feats.buildings:
                poly = Polygon(self.proj.fwd_pts(np.asarray(b.polygon.exterior.coords)),
                               [self.proj.fwd_pts(np.asarray(r.coords)) for r in b.polygon.interiors])
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if poly.is_empty or not isinstance(poly, Polygon):
                    continue
                if not dom_p.contains(poly.centroid):
                    continue
                if band_p.intersects(poly):
                    # trim the bit overlapping the road (footprints often touch the kerb line)
                    rest = poly.difference(band)
                    rest = max(getattr(rest, "geoms", [rest]), key=lambda g: g.area, default=None)
                    if rest is None or not isinstance(rest, Polygon) or rest.area < 0.6 * poly.area:
                        continue
                    poly = rest
                cand.append((centre_line.distance(poly.centroid), poly, b))
            # OSM rule: when a building has building:part pieces, draw the parts, not the outline
            # ... but parts are often mapped for only some of a building: keep the uncovered rest
            parts = [c for c in cand if c[2].is_part]
            if parts:
                from shapely import STRtree
                tree = STRtree([c[1].representative_point() for c in parts])
                kept = []
                for c in cand:
                    inside = [] if c[2].is_part else tree.query(c[1], predicate="contains")
                    if not len(inside):
                        kept.append(c)
                        continue
                    covered = unary_union([parts[j][1] for j in inside]).intersection(c[1]).area
                    if covered < 0.8 * c[1].area:
                        rest = c[1].difference(unary_union([parts[j][1] for j in inside]))
                        rest = max(getattr(rest, "geoms", [rest]), key=lambda g: g.area, default=None)
                        if isinstance(rest, Polygon) and rest.area > 6:
                            kept.append((c[0], rest, c[2]))
                cand = kept
            cand.sort(key=lambda c: c[0])
            cand = cand[:6000]
            b_polys_enu = [c[1] for c in cand]
            walls: dict = {}
            rflat, rpitch = MeshBuilder(), MeshBuilder()
            # how built-up it is around each building (detached houses vs town blocks)
            from shapely import STRtree as _STR
            cents = [c[1].centroid for c in cand]
            ctree = _STR(cents) if cents else None
            for i, (_, poly, b) in enumerate(cand):
                sparse = ctree is not None and len(ctree.query(cents[i].buffer(50.0))) - 1 <= 12
                spec = G.plan_building(poly, b.kind, b.height, b.levels, b.min_height, b.roof_shape,
                                       b.roof_height, b.roof_levels, sparse=sparse)
                if G.build_building(spec, model, walls, rflat, rpitch):
                    n_b += 1
            for style, mb in walls.items():
                mat = f"bldg_{style}"
                self.material(mat, f"facade_{style}.dds", TX.facade(style), ksAmbient=0.45, ksDiffuse=0.5)
                pos, uv, nrm, idx = mb.arrays()
                self.add_mesh(f"1WALL_bldg_{style}", mat, pos, uv, idx, nrm, group="objects", cast_shadows=True)
            self._roofs(rflat, rpitch)
        self.stats["buildings"] = n_b
        n_t = 0
        if opt.trees:
            self.p("objects", 0.6, "Scattering trees")
            areas = []
            for poly, dens in feats.tree_areas:
                pe = Polygon(self.proj.fwd_pts(np.asarray(poly.exterior.coords)),
                             [self.proj.fwd_pts(np.asarray(r.coords)) for r in poly.interiors])
                if not pe.is_valid:
                    pe = pe.buffer(0)
                areas.append((pe, dens))
            pts = self.proj.fwd_pts([(p.x, p.y) for p in feats.tree_points]) if feats.tree_points else None
            rows = [LineString(self.proj.fwd_pts(np.asarray(r.coords))) for r in feats.tree_rows]
            excl = G_road_band(net, G.SHOULDER + 4.0)
            if b_polys_enu:
                excl = unary_union([excl] + [p.buffer(1.5) for p in b_polys_enu])
            sat_p = sat_k = None
            extra = None
            covered = None
            if real_trees is not None:
                real_trees, covered = real_trees
            rest = domain if covered is None else domain.difference(covered.buffer(1.0))
            if opt.real_3d and not self.offline and rest.area > 0.02 * domain.area:
                # worldwide canopy height map wherever no local survey measured the trees
                self.p("objects", 0.61, "Reading the global tree canopy height map")
                try:
                    # the corridor itself (not its hull): long winding routes read far less
                    dom_ll = shapely.transform(rest.buffer(0), lambda c: self.proj.inv_pts(c))
                    cm = R3.canopy_map_trees(dom_ll, self.proj, exclude=excl)
                    if covered is not None and len(cm[0]):
                        out = shapely.contains_xy(covered, cm[0][:, 0], cm[0][:, 1])
                        cm = tuple(a[~out] for a in cm)
                    cm_src = "canopy height map (Meta & WRI, CC BY 4.0)"
                    if real_trees is None:
                        real_trees = cm
                        self.stats["trees_source"] = cm_src
                    elif len(cm[0]):
                        real_trees = tuple(np.concatenate([a, b]) for a, b in zip(real_trees, cm))
                        self.stats["trees_source"] += " + " + cm_src
                except BuildCancelled:
                    raise
                except Exception as ex:
                    self.warnings.append(f"Global canopy height map unavailable: {ex}")
            if real_trees is not None and len(real_trees[0]):
                rp, rh, rw = real_trees
                extra = (rp, np.where(rh >= 12, G.TREE_WOOD, G.TREE_PARK), rh, rw)
                self.stats["trees_measured"] = int(len(rp))
            src = imagery_tile_source() if (extra is None and opt.satellite and not self.offline) else None
            if src is not None:  # fallback: trees where the photo unmistakably shows canopy
                self.p("objects", 0.62, "Finding trees in the satellite photo")
                try:
                    url_for, cache, ext, tsize = src
                    sat_p, sk = satellite_trees(domain, self.proj, excl, url_for, cache, ext, tsize)
                    sat_k = np.where(sk == 0, G.TREE_WOOD, G.TREE_PARK)
                    self.stats["trees_from_satellite"] = int(len(sat_p))
                except BuildCancelled:
                    raise
                except Exception as ex:  # optional: OSM trees still come through
                    self.warnings.append(f"Trees from the satellite photo skipped: {ex}")
            if extra is None and sat_p is not None:
                extra = (sat_p, sat_k)
            cap = tree_cap(net.main.length)
            P, K, TH, TW = G.scatter_trees(areas, pts, rows, excl, domain, cap=cap, near=LineString(net.main.xy),
                                           extra=extra, return_sizes=True)
            self.stats["tree_cap"] = cap
            if len(P):
                self.material("tree", "tree_atlas.dds", TX.tree_atlas(), alpha=True, ksAmbient=0.5, ksDiffuse=0.4)
                conifer = self._conifers(P, K, TH, TW, areas, feats.tree_leaf, model)
                self.stats["conifers"] = int(conifer.sum())
                self.material("tree_bark", "bark.dds", TX.bark(), ksAmbient=0.45, ksDiffuse=0.5)
                # trunks you can reach are solid (WALL); further out they are scenery only, which
                # keeps the collision mesh small when there are tens of thousands of trees
                rs = road_samples(net)
                d_road = cKDTree(rs[:, :2]).query(P)[0] if len(rs) else np.full(len(P), np.inf)
                solid = d_road < SOLID_TREES_M
                tmb, trunk_mb, far_mb = MeshBuilder(), MeshBuilder(), MeshBuilder()
                for sel, tr in ((solid, trunk_mb), (~solid, far_mb)):
                    if sel.any():
                        G.build_trees(P[sel], model, tmb, kinds=K[sel], trunks=tr, heights=TH[sel], widths=TW[sel],
                                      conifer=conifer[sel])
                pos, uv, nrm, idx = tmb.arrays()
                self.add_mesh("trees", "tree", pos, uv, idx, nrm, group="objects", cast_shadows=True, chunk=300.0,
                              preview=False)
                if not trunk_mb.empty():
                    pos, uv, nrm, idx = trunk_mb.arrays()  # solid trunks: you hit a tree (WALL surface)
                    self.add_mesh("1WALL_tree_trunks", "tree_bark", pos, uv, idx, nrm, group="objects",
                                  cast_shadows=True, chunk=300.0)
                if not far_mb.empty():  # distant trunks: game only (too small to see in the preview)
                    pos, uv, nrm, idx = far_mb.arrays()
                    self.add_mesh("tree_trunks_far", "tree_bark", pos, uv, idx, nrm, group="objects",
                                  cast_shadows=True, chunk=300.0, preview=False)
                # the browser preview gets a lighter forest: every tree near the route, a third of
                # the rest (the full set is ~half of all vertices on wooded routes)
                d_main = cKDTree(np.asarray(net.main.xy)).query(P)[0]
                keep = (d_main < PREVIEW_TREES_M) | (np.arange(len(P)) % 3 == 0)
                pmb = MeshBuilder()
                G.build_trees(P[keep], model, pmb, kinds=K[keep], heights=TH[keep], widths=TW[keep],
                              conifer=conifer[keep])
                pos, uv, nrm, idx = pmb.arrays()
                self.add_mesh("trees_preview", "tree", pos, uv, idx, nrm, group="objects", chunk=None, game=False)
                self.stats["trees_solid"] = int(solid.sum())
                n_t = len(P)
        self.stats["trees"] = n_t
        if opt.street_furniture:
            self.p("objects", 0.8, "Placing traffic lights, signs and lamps")
            items = []
            for lon, lat, kind, tags in feats.furniture:
                x, y = self.proj.fwd(lon, lat)
                if domain.contains(Point(float(x), float(y))):
                    items.append((float(x), float(y), kind, tags))
            # US-style (rectangular) speed signs in the US and its territories; elsewhere round
            # ones. Without a known country: mph on the American side of the Atlantic.
            iso = self.country.get("iso", "")
            us = iso in US_STYLE or iso == "CA" if iso else (net.main.speed_unit == "mph"
                                                              and float(self.proj.inv_pts(net.main.xy[:1])[0][0]) < -30)
            header = ("MAXIMUM",) if iso == "CA" else ("SPEED", "LIMIT")  # Canada's signs read MAXIMUM
            lamps = []
            fm, counts, atlas = build_furniture(net, model, items, us_style=us, lamps_out=lamps, header=header,
                                                left_hand=bool(self.country.get("left_hand")))
            self.lamps = lamps
            mats = {"poles": ("street_metal", "metal.dds", F.tex_metal(), False),
                    "lamps": ("street_metal", "metal.dds", F.tex_metal(), False),
                    "heads": ("signal_head", "signal_head.dds", F.tex_signal_head(), False),
                    "signs": ("road_signs", "road_signs.dds", atlas, True),
                    "zebra": ("zebra_paint", "zebra.dds", F.tex_white(), False),
                    "lamp_glow": ("street_lamp_glow", "lamp_glow.dds", F.tex_lamp_glow(), False)}
            for key, mb in fm.items():
                if mb.empty():
                    continue
                mat, tex, img, alpha = mats[key]
                self.material(mat, tex, img, alpha=alpha, ksAmbient=0.45, ksDiffuse=0.5)
                pos, uv, nrm, idx = mb.arrays()
                name = "1WALL_poles" if key == "poles" else f"street_{key}"
                group = "main" if key == "zebra" else "objects"
                self.add_mesh(name, mat, pos, uv, idx, nrm, group=group, cast_shadows=key not in ("zebra", "lamp_glow"))
            self.stats.update(counts)
        self.p("objects", 0.9, f"{n_b} buildings, {n_t} trees")

    def _conifers(self, P, K, TH, TW, areas, leaf, model):
        """Which trees are conifers: the forest's OSM leaf_type where mapped, else the measured
        crown shape (narrow for its height = conifer), else the climate (altitude, latitude)."""
        lat = float(self.proj.inv(np.array([float(P[:, 0].mean())]), np.array([float(P[:, 1].mean())]))[1][0])
        z = model.natural_fn(P)
        p = conifer_prior(abs(lat), z)
        ratio = np.where(np.isfinite(TH) & np.isfinite(TW) & (TH > 3), TW / np.maximum(TH, 1e-6), np.nan)
        shape = np.clip((0.5 - ratio) / 0.25, 0.0, 1.0)
        has = np.isfinite(shape)
        p = np.where(has, 0.75 * np.nan_to_num(shape) + 0.25 * p, p)
        tag = {"needleleaved": 0.95, "broadleaved": 0.05, "mixed": 0.5, "leafless": 0.1}
        for (poly, _), lt in zip(areas, leaf or []):
            if lt in tag and not poly.is_empty:
                inside = shapely.contains_xy(poly, P[:, 0], P[:, 1])
                p[inside] = np.where(has[inside], 0.6 * tag[lt] + 0.4 * np.nan_to_num(shape[inside]), tag[lt])
        p = np.where((K == G.TREE_STREET) | (K == G.TREE_ROW), p * 0.4, p)  # street trees: mostly broadleaf
        # a stable per-position draw, so rebuilding gives the same forest
        u = (np.sin(P[:, 0] * 12.9898 + P[:, 1] * 78.233) * 43758.5453) % 1.0
        return u < p

    def _roofs(self, rflat: MeshBuilder, rpitch: MeshBuilder):
        """Roofs show the real roof from the satellite photo when imagery is available."""
        if self.sat is not None and self.sat_tiles and not getattr(self, "sat_coarse", False):
            parts = [mb.arrays() for mb in (rflat, rpitch) if not mb.empty()]
            if not parts:
                return
            pos = np.vstack([q[0] for q in parts])
            nrm = np.vstack([q[2] for q in parts])
            off, idx = 0, []
            for q in parts:
                idx.append(q[3] + off)
                off += len(q[0])
            idx = np.vstack(idx)
            lon, lat = self.proj.inv(pos[:, 0], pos[:, 1])
            px, py = self.sat.pixel_of(lon, lat)
            cx, cy = px[idx].mean(1), py[idx].mean(1)
            for name, (x0, y0, x1, y1), (ex0, ey0, ex1, ey1) in self.sat_tiles:
                tri_ids = np.nonzero((cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1))[0]
                if not len(tri_ids):
                    continue
                uv = np.column_stack([(px - ex0) / (ex1 - ex0), (py - ey0) / (ey1 - ey0)])
                p_, n_, u_, t_ = submesh(pos, nrm, uv, idx, tri_ids)
                rmat = f"roof_{name}"  # same texture as the terrain tile; lives in the main KN5
                if rmat not in self.scene.materials:
                    self.scene.add_material(Material(rmat, textures={"txDiffuse": f"{name}.dds"},
                                                     props={"ksAmbient": 0.55, "ksDiffuse": 0.35}))
                self.add_mesh(f"bldg_roof_{name}", rmat, p_, u_, t_, n_, cast_shadows=True)
            return
        if not rflat.empty():
            self.material("bldg_roof", "roof.dds", TX.roof(), ksAmbient=0.45, ksDiffuse=0.5)
            pos, uv, nrm, idx = rflat.arrays()
            self.add_mesh("bldg_roof_flat", "bldg_roof", pos, uv, idx, nrm, group="objects", cast_shadows=True)
        if not rpitch.empty():
            self.material("bldg_roof_tiles", "roof_tiles.dds", TX.roof_tiles(), ksAmbient=0.45, ksDiffuse=0.5)
            pos, uv, nrm, idx = rpitch.arrays()
            self.add_mesh("bldg_roof_pitched", "bldg_roof_tiles", pos, uv, idx, nrm, group="objects", cast_shadows=True)

    def _surface(self, xy):
        """Road surface height at points on/near the main line (absolute)."""
        d, hr, _ = self.model.road_info(np.atleast_2d(xy))
        return hr

    def _dummies(self):
        ln = self.net.main
        xy, h, hw, s = ln.xy, ln.h + ln.lift, ln.hw, ln.s
        L = ln.length
        closed = ln.closed
        T = G.tangents(xy, closed)

        def at(si):
            if closed:
                si = si % L
                xs = np.vstack([xy, xy[:1]])
                hs = np.concatenate([h, h[:1]])
                ws = np.concatenate([hw, hw[:1]])
                ts = np.vstack([T, T[:1]])
                ss = s
            else:
                si = float(np.clip(si, 0, L))
                xs, hs, ws, ts, ss = xy, h, hw, T, s
            p = np.array([np.interp(si, ss, xs[:, 0]), np.interp(si, ss, xs[:, 1])])
            t = np.array([np.interp(si, ss, ts[:, 0]), np.interp(si, ss, ts[:, 1])])
            t /= max(np.linalg.norm(t), 1e-9)
            return p, float(np.interp(si, ss, hs)), float(np.interp(si, ss, ws)), t

        def ac(p2, z):
            return enu_to_ac(np.array([[p2[0], p2[1], z]]))[0] - np.array([0, self.base, 0])

        def fwd_ac(t):
            return enu_to_ac(np.array([[t[0], t[1], 0.0]]))[0]

        D = self.scene.dummies
        gap = 8.0
        if closed:
            n_grid = int(np.clip(L // 40, 2, 12))
            s0 = min(80.0, L * 0.1)
        else:
            n_grid = int(np.clip((L - 250) // 30, 1, 8))
            s0 = 12.0 + n_grid * gap
        self.n_pits = n_grid
        for i in range(n_grid):
            si = s0 - 10.0 - i * gap
            p, z, w, t = at(si)
            lat = (w * 0.45) * (1 if i % 2 == 0 else -1) if w > 2.5 else 0.0
            Lv = np.array([-t[1], t[0]])
            pp = p + Lv * lat
            m = dummy_matrix(ac(pp, z + 1.0), fwd_ac(t))
            D.append(Dummy(f"AC_START_{i}", m))
            D.append(Dummy(f"AC_PIT_{i}", m.copy()))
        p, z, w, t = at(max(2.0, s0 - 10.0 - n_grid * gap - 60.0) if not closed else s0 - 150.0)
        D.append(Dummy("AC_HOTLAP_START_0", dummy_matrix(ac(p, z + 1.0), fwd_ac(t))))

        def gate(prefix, si):
            p, z, w, t = at(si)
            Lv = np.array([-t[1], t[0]])
            for side, sign in (("L", 1), ("R", -1)):
                D.append(Dummy(f"{prefix}_{side}", dummy_matrix(ac(p + Lv * sign * (w + G.SHOULDER), z + 1.0), fwd_ac(t))))

        if closed:
            gate("AC_TIME_0", s0)
            self.timing = {"type": "loop", "start_s": s0}
        else:
            finish = max(s0 + 50, L - 15.0)
            gate("AC_AB_START", s0)
            gate("AC_AB_FINISH", finish)
            self.timing = {"type": "p2p", "start_s": s0, "finish_s": finish}

    def _package(self, track_dir: Path, files: list[Path]):
        req, net = self.req, self.net
        ln = net.main
        self.p("package", 0.05, "AI line")
        # AI racing line on the main road (minimum curvature inside the road), every 2 m
        edge = ln.hw + G.SHOULDER * 0.5
        s_rl, off, rl = PK.racing_line(ln.xy, ln.hw, ln.closed)
        s_c = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ln.xy, axis=0).T))])
        h_rl = np.interp(s_rl, s_c, ln.h + ln.lift)  # the main road's own height (not an overpass)
        e_rl = np.interp(s_rl, s_c, edge)
        rl_pts = enu_to_ac(np.column_stack([rl, h_rl])) - np.array([0, self.base, 0])
        # AC: side_left / side_right = room from the line to each road edge (off > 0 = left)
        PK.write_fast_lane(track_dir / "ai" / "fast_lane.ai", rl_pts, e_rl - off, e_rl + off, ln.closed)
        self.stats["ai_line_max_offset_m"] = round(float(np.abs(off).max()), 1)
        xy, h = ln.xy, ln.h + ln.lift
        pts = enu_to_ac(np.column_stack([xy, h])) - np.array([0, self.base, 0])

        self.p("package", 0.25, "Data files")
        (track_dir / "data" / "surfaces.ini").write_text(PK.SURFACES_INI)
        cams = self._cameras(pts, ln.closed)
        (track_dir / "data" / "cameras.ini").write_text(PK.cameras_ini(cams))
        lines_ac = []
        for l2 in net.lines:
            q = np.column_stack([l2.xy, l2.h])
            if l2.closed:
                q = np.vstack([q, q[:1]])
            lines_ac.append(enu_to_ac(q))
        PK.write_map(track_dir, lines_ac)
        if len(files) > 1:
            (track_dir / "models.ini").write_text(PK.models_ini([f.name for f in files]))

        self.p("package", 0.5, "UI files")
        clon, clat = self.proj.lon0, self.proj.lat0
        place = {"country": "", "city": ""} if self.offline else geocode.reverse(clat, clon)
        run = ("clockwise" if _signed_area(ln.xy) < 0 else "counter-clockwise") if ln.closed else "A to B"
        length = ln.length
        desc = (f"Generated by TrackForge from OpenStreetMap and AWS Terrain Tiles. "
                f"{length / 1000:.2f} km {'loop' if ln.closed else 'point-to-point road'}"
                f"{', ' + place['city'] if place.get('city') else ''}.")
        tags = ["trackforge", "original", "real road", "circuit" if ln.closed else "point to point"]
        (track_dir / "ui" / "ui_track.json").write_text(
            PK.ui_track_json(req.name, desc, place.get("country"), place.get("city"), length,
                             float(np.median(ln.hw) * 2), self.n_pits, run, clat, clon, tags),
            encoding="utf-8")
        PK.outline_png(lines_ac).save(track_dir / "ui" / "outline.png")
        self._preview_png().save(track_dir / "ui" / "preview.png")

        self.p("package", 0.8, "CSP config")
        occl = [m for m in self.scene.materials
                if m.startswith(("road_", "wall_", "bldg_", "roof_"))]
        lamps = getattr(self, "lamps", [])
        lamps_ac = []
        if lamps:
            L = np.asarray(lamps, float)
            lamps_ac = (enu_to_ac(L) - np.array([0, self.base, 0])).tolist()
        self.stats["street_lights"] = len(lamps_ac)
        (track_dir / "extension" / "ext_config.ini").write_text(PK.ext_config_ini(
            self.terrain_materials, occl, lamps_ac, "street_lamp_glow" if lamps_ac else None))
        (track_dir / TRACKFORGE_MARKER).write_text(json.dumps({
            "generator": "TrackForge", "track_id": req.track_id, "name": req.name,
            "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2))
        self.p("package", 1.0, "Done")

    def _cameras(self, pts_ac: np.ndarray, closed: bool) -> list[dict]:
        L = float(np.linalg.norm(np.diff(pts_ac[:, [0, 2]], axis=0), axis=1).sum())
        n = int(np.clip(L // 300, 2, 24))
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts_ac[:, [0, 2]], axis=0), axis=1))])
        cams = []
        for i in range(n):
            si = (i + 0.5) * L / n
            k = int(np.searchsorted(s, si).clip(1, len(s) - 1))
            p = pts_ac[k]
            t = pts_ac[min(k + 1, len(pts_ac) - 1)] - pts_ac[k - 1]
            t[1] = 0
            t /= max(np.linalg.norm(t), 1e-9)
            side = np.array([t[2], 0, -t[0]]) * (1 if i % 2 else -1)
            cam = p + side * 14.0
            enu = np.array([[cam[0], -cam[2]]])
            cam[1] = float(self.model.height(enu)[0]) - self.base + 4.0
            f = p + np.array([0, 1.0, 0]) - cam
            f /= np.linalg.norm(f)
            cams.append({"pos": cam, "fwd": f, "in": i / n, "out": (i + 1) / n})
        return cams

    def _preview_png(self, size=(1280, 720)) -> Image.Image:
        """Top-down picture: satellite crop (or shaded relief) with the road on top."""
        dom = self.domain.buffer(20)
        x0, y0, x1, y1 = dom.bounds
        W, H = size
        sc = min(W / (x1 - x0), H / (y1 - y0))
        ox = (W - (x1 - x0) * sc) / 2
        oy = (H - (y1 - y0) * sc) / 2
        gx, gy = np.meshgrid(np.arange(W), np.arange(H))
        ex = (gx - ox) / sc + x0
        ny = y1 - (gy - oy) / sc
        if self.sat is not None:
            lon, lat = self.proj.inv(ex.ravel(), ny.ravel())
            px, py = self.sat.pixel_of(lon, lat)
            hh, ww = self.sat.image.shape[:2]
            xi = np.clip(px.astype(int), 0, ww - 1)
            yi = np.clip(py.astype(int), 0, hh - 1)
            rgb = self.sat.image[yi, xi].reshape(H, W, 3)
        else:
            z = self.model.natural_fn(np.column_stack([ex.ravel(), ny.ravel()])).reshape(H, W)
            gy_, gx_ = np.gradient(z)
            shade = np.clip(0.6 + (gx_ - gy_) * 0.08 * sc, 0.2, 1.0)
            rgb = np.stack([60 * shade + 20, 95 * shade + 20, 50 * shade + 15], -1).astype(np.uint8)
        img = Image.fromarray(rgb.astype(np.uint8), "RGB")
        d = ImageDraw.Draw(img)
        for ln in self.net.lines:
            q = np.vstack([ln.xy, ln.xy[:1]]) if ln.closed else ln.xy
            pts = list(zip(((q[:, 0] - x0) * sc + ox).tolist(), ((y1 - q[:, 1]) * sc + oy).tolist()))
            d.line(pts, fill=(20, 20, 20), width=7, joint="curve")
            d.line(pts, fill=(255, 122, 26), width=4, joint="curve")
        return img


class FlatHeightmap:
    class _M:
        zoom = 0

    mosaic = _M()

    def sample(self, lon, lat):
        return np.zeros(np.shape(lon))


# countries where the line between opposing traffic is yellow
YELLOW_CENTRE = {"US", "CA", "MX", "PR", "GU", "VI", "AS", "MP", "BR", "AR", "CL", "CO", "PE", "EC", "VE", "UY", "PY",
                 "BO", "CR", "PA", "GT", "HN", "SV", "NI", "DO", "KR", "NO", "FI", "IS"}
US_STYLE = {"US", "PR", "GU", "VI", "AS", "MP", "UM"}  # rectangular "SPEED LIMIT" signs
SOLID_TREES_M = 40.0
PREVIEW_TREES_M = 150.0  # the 3D preview shows every tree this close to the route, 1 in 3 beyond  # trunks this close to a road centreline have collision


def conifer_prior(abs_lat: float, z) -> np.ndarray:
    """Chance a tree is a conifer from climate alone: few in the tropics, many in the boreal
    north (and far south), more with altitude (mountain forests are mostly conifers)."""
    z = np.asarray(z, float)
    if abs_lat >= 58:
        base = 0.8
    elif abs_lat >= 50:
        base = 0.45
    elif abs_lat >= 23:
        base = 0.18
    else:
        base = 0.05
    return np.clip(base + np.clip((z - 900.0) / 1200.0, 0.0, 0.65), 0.0, 0.95)


def tree_cap(route_m: float) -> int:
    """How many trees a build may place: 1500 per km of route (the trees nearest the route
    are kept), at least 30 000 and at most 80 000 (~20 triangles each)."""
    return int(np.clip(1.5 * route_m, 30000, 80000))


def merge_missing_buildings(osm: list, extra: list) -> list:
    """Overture footprints that don't overlap an OSM building (OSM wins: it has richer tags)."""
    if not extra:
        return []
    if not osm:
        return list(extra)
    from shapely import STRtree
    tree = STRtree([b.polygon for b in osm])
    out = []
    for b in extra:
        p = b.polygon
        hits = tree.query(p, predicate="intersects")
        if any(p.intersection(osm[i].polygon).area > 0.3 * min(p.area, osm[i].polygon.area) for i in hits):
            continue
        out.append(b)
    return out


def _signed_area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def G_road_band(net: Network, extra: float):
    geoms = []
    for ln in net.lines:
        q = np.vstack([ln.xy, ln.xy[:1]]) if ln.closed else ln.xy
        geoms.append(LineString(q).buffer(float(ln.hw.max()) + extra))
    return unary_union(geoms)


def request_json(req: BuildRequest) -> dict:
    return asdict(req)
