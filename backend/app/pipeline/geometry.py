"""Mesh generation in ENU (x east, y north, z up)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import Delaunay, cKDTree
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from .meshutil import MeshBuilder, fix_folds, strip_indices, tangents
from .network import Network, RoadLine
from .textures import ROAD_TEX_LENGTH_M

SHOULDER = 1.5  # m each side, beyond the paved lanes
BLEND = 20.0  # m over which terrain eases back to natural ground
UNDER = 0.40  # terrain sits this far below the road surface


# ------------------------------------------------------------------ terrain height

class TerrainModel:
    """Natural DEM height, flattened under roads and blended out to the sides."""

    def __init__(self, natural_fn, samples: np.ndarray):
        self.natural_fn = natural_fn
        if samples.shape[1] > 5:
            kind = samples[:, 5]
            caps = samples[kind == 1]  # bridge decks: terrain only has to stay below them
            samples = samples[kind == 0]  # tunnels don't touch the terrain at all
        else:
            caps = np.zeros((0, samples.shape[1]))
        if len(samples) == 0:  # e.g. a road that is all bridge: keep a far-away dummy
            samples = np.array([[1e7, 1e7, 0.0, 1.0, -1.0] + [0.0] * (samples.shape[1] - 5)])
        self.samples = samples
        self.tree = cKDTree(samples[:, :2])
        self.caps = caps
        self.cap_tree = cKDTree(caps[:, :2]) if len(caps) else None
        self.max_reach = float(samples[:, 3].max() + SHOULDER + BLEND)

    def road_info(self, xy):
        d, i = self.tree.query(xy, k=1)
        s = self.samples[i]
        return d, s[:, 2], s[:, 3]

    def height(self, xy: np.ndarray, k: int = 64, chunk: int = 8000) -> np.ndarray:
        """Terrain height.

        * Under roads it is kept below EVERY road surface covering the point (not just the
          nearest one), so roads at different levels never get buried.
        * Beside roads, the slope blends from all nearby roads at once (inverse-distance
          weights per road), so on switchbacks the ground meets each road at its own height.
        """
        xy = np.asarray(xy, float)
        nat = self.natural_fn(xy)
        h = nat.copy()
        k = min(k, len(self.samples))
        for a in range(0, len(xy), chunk):
            sl = slice(a, a + chunk)
            d, i = self.tree.query(xy[sl], k=k, distance_upper_bound=self.max_reach)
            d, i = d.reshape(len(d), -1), i.reshape(len(i), -1)
            valid = np.isfinite(d)
            s = self.samples[np.where(valid, i, 0)]
            hr, hw = s[..., 2], s[..., 3]
            rid = s[..., 4] if s.shape[-1] > 4 else np.zeros_like(hr)
            edge = hw + SHOULDER
            t = np.clip((d - (hw - 0.5)) / (SHOULDER + 0.5), 0, 1)
            under = hr - UNDER + (UNDER - 0.06) * t
            covered = valid & (d <= edge + 0.3)  # tolerance: samples are 1 m apart
            any_cov = covered.any(1)
            h_under = np.where(covered, under, np.inf).min(1)
            # per road, keep only its nearest sample (rows are sorted by distance)
            same = rid[:, :, None] == rid[:, None, :]
            first = ~np.any(np.tril(same, -1), axis=2) & valid
            gap = np.maximum(d - edge, 0.0)
            near = first & (gap < BLEND)
            f = np.clip(gap / BLEND, 0, 1)
            f = f * f * (3 - 2 * f)
            cand = (hr - 0.06) * (1 - f) + nat[sl, None] * f
            w = np.where(near, 1.0 / (gap + 0.5) ** 2, 0.0)
            wsum = w.sum(1)
            blend = ~any_cov & (wsum > 0)
            hs = h[sl]
            hb = (w * cand).sum(1) / np.maximum(wsum, 1e-12)
            hs[blend] = hb[blend]
            hs[any_cov] = h_under[any_cov]
            if self.cap_tree is not None:  # never above a bridge deck's underside
                cd, ci = self.cap_tree.query(xy[sl], k=min(16, len(self.caps)), distance_upper_bound=40.0)
                cd, ci = cd.reshape(len(cd), -1), ci.reshape(len(ci), -1)
                cv = np.isfinite(cd)
                c = self.caps[np.where(cv, ci, 0)]
                inside = cv & (cd <= c[..., 3] + SHOULDER + 1.5)
                cap = np.where(inside, c[..., 2] - DECK_DEPTH - 0.4, np.inf).min(1)
                hs = np.minimum(hs, cap)
            h[sl] = hs
        return h


# ------------------------------------------------------------------ roads

def _closed_arrays(ln: RoadLine):
    xy, h, hw = ln.xy, ln.h + ln.lift, ln.hw
    s = ln.s[: len(xy)]
    T = tangents(xy, ln.closed)
    if ln.closed:  # duplicate the first section so UVs don't wrap backwards
        xy = np.vstack([xy, xy[:1]])
        h = np.concatenate([h, h[:1]])
        hw = np.concatenate([hw, hw[:1]])
        T = np.vstack([T, T[:1]])
        s = np.concatenate([s, [ln.length]])
    return xy, h, hw, T, s


def _offset(xy, T, dist):
    L = np.column_stack([-T[:, 1], T[:, 0]])
    return xy + L * np.asarray(dist).reshape(-1, 1)


def road_edges(ln: RoadLine):
    """Left/right lane edges and shoulder outer edges (fold-fixed), ENU 2D."""
    xy, h, hw, T, s = _closed_arrays(ln)
    le = fix_folds(_offset(xy, T, hw), T)
    re = fix_folds(_offset(xy, T, -hw), T)
    lo = fix_folds(_offset(xy, T, hw + SHOULDER), T)
    ro = fix_folds(_offset(xy, T, -(hw + SHOULDER)), T)
    return xy, h, hw, T, s, le, re, lo, ro


def build_road(ln: RoadLine, road: MeshBuilder, shoulder: MeshBuilder):
    xy, h, hw, T, s, le, re, lo, ro = road_edges(ln)
    n = len(xy)
    v = s / ROAD_TEX_LENGTH_M
    # lanes: columns [left, right]
    pos = np.empty((n, 2, 3))
    pos[:, 0, :2], pos[:, 1, :2] = le, re
    pos[:, :, 2] = h[:, None]
    uv = np.empty((n, 2, 2))
    uv[:, 0, 0], uv[:, 1, 0] = 0.0, 1.0
    uv[:, :, 1] = v[:, None]
    up = np.tile([0.0, 0.0, 1.0], (n * 2, 1))
    road.add(pos.reshape(-1, 3), uv.reshape(-1, 2), strip_indices(n, 2), up)
    # shoulders: [outer-left, left] and [right, outer-right]
    for cols in ((lo, le, -0.04, 0.0), (re, ro, 0.0, -0.04)):
        a, b, za, zb = cols
        p = np.empty((n, 2, 3))
        p[:, 0, :2], p[:, 1, :2] = a, b
        p[:, 0, 2], p[:, 1, 2] = h + za, h + zb
        q = np.empty((n, 2, 2))
        q[:, 0, 0], q[:, 1, 0] = 0.0, 1.0
        q[:, :, 1] = (s / 6.0)[:, None]
        shoulder.add(p.reshape(-1, 3), q.reshape(-1, 2), strip_indices(n, 2))


def build_walls(ln: RoadLine, walls: MeshBuilder, skip_fn=None, height=0.8, thick=0.18, only=None):
    """Low guardrail-style walls just beyond each shoulder.

    skip_fn(xy) -> bool mask of gaps; only: per-section bool mask restricting walls to it.
    """
    xy, h, hw, T, s = _closed_arrays(ln)
    n = len(xy)
    for side in (1, -1):
        base = fix_folds(_offset(xy, T, side * (hw + SHOULDER + 0.3)), T)
        outer = fix_folds(_offset(xy, T, side * (hw + SHOULDER + 0.3 + thick)), T)
        keep = np.ones(n, bool) if skip_fn is None else ~skip_fn(base)
        if only is not None:
            keep &= only
        z0 = h - 0.15
        z1 = h + height
        # cross-section columns: inner-bottom, inner-top, outer-top, outer-bottom
        ring = [(base, z0), (base, z1), (outer, z1), (outer, z0)]
        # desired normals per face: inner faces the road, top up, outer away
        L = np.column_stack([-T[:, 1], T[:, 0]]) * side
        runs = _runs(keep)
        for a, b in runs:
            if b - a < 2:
                continue
            m = b - a
            for f, (c0, c1) in enumerate(((0, 1), (1, 2), (2, 3))):
                (p0, z0_), (p1, z1_) = ring[c0], ring[c1]
                pos = np.empty((m, 2, 3))
                pos[:, 0, :2], pos[:, 1, :2] = p0[a:b], p1[a:b]
                pos[:, 0, 2], pos[:, 1, 2] = z0_[a:b], z1_[a:b]
                pos = pos.reshape(-1, 3)
                tris = strip_indices(m, 2)
                if f == 0:
                    want = np.column_stack([-L[a:b], np.zeros(m)])
                elif f == 1:
                    want = np.tile([0, 0, 1.0], (m, 1))
                else:
                    want = np.column_stack([L[a:b], np.zeros(m)])
                tris = orient_tris(pos, tris, np.repeat(want, 2, axis=0)[tris[:, 0]])
                nrm = np.repeat(want, 2, axis=0)
                uv = np.empty((m, 2, 2))
                uv[:, :, 0] = (s[a:b] / 4.0)[:, None]
                uv[:, 0, 1], uv[:, 1, 1] = (1.0, 0.0) if f == 0 else (0.85, 0.75) if f == 1 else (0.0, 1.0)
                walls.add(pos, uv.reshape(-1, 2), tris, nrm)


def _struct_closed(ln: RoadLine) -> np.ndarray:
    st = ln.st()
    return np.concatenate([st, st[:1]]) if ln.closed else st


def _quad(mb: MeshBuilder, a, b, c, d, want, u_len=4.0, v_len=4.0):
    """Planar quad a-b-c-d with planar-projected UVs (metres / texture tile)."""
    pts = np.array([a, b, c, d], float)
    e1 = pts[1] - pts[0]
    e1 /= max(np.linalg.norm(e1), 1e-9)
    nrm = np.cross(pts[1] - pts[0], pts[3] - pts[0])
    nrm /= max(np.linalg.norm(nrm), 1e-9)
    e2 = np.cross(nrm, e1)
    uv = np.column_stack([(pts - pts[0]) @ e1 / u_len, (pts - pts[0]) @ e2 / v_len])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    if np.dot(nrm, want) < 0:
        tris = tris[:, [0, 2, 1]]
        nrm = -nrm
    mb.add(pts, uv, tris, np.tile(nrm, (4, 1)))


DECK_DEPTH = 1.2
TUNNEL_HEIGHT = 5.6


def build_structures(ln: RoadLine, model: TerrainModel, concrete: MeshBuilder, solid: MeshBuilder,
                     rails: MeshBuilder):
    """Bridge decks (fascia + underside), parapets and pillars; tunnel walls and ceiling.

    concrete: visual-only concrete; solid: concrete with collision (pillars, tunnel walls);
    rails: parapet walls with collision.
    """
    st = _struct_closed(ln)
    if not st.any():
        return 0
    xy, h, hw, T, s, le, re, lo, ro = road_edges(ln)
    n = len(xy)
    up = np.array([0, 0, 1.0])
    count = 0
    for a, b in _runs(st > 0):
        if b - a < 2:
            continue
        code = int(np.bincount(st[a:b]).argmax())
        count += 1
        L = np.column_stack([-T[:, 1], T[:, 0]])
        if code == 1:  # ---- bridge
            for i in range(a, min(b, n - 1)):
                j = i + 1
                zt = [h[i] - 0.04, h[j] - 0.04]
                zb = [h[i] - DECK_DEPTH, h[j] - DECK_DEPTH]
                for edge, sign in ((lo, 1), (ro, -1)):
                    p0, p1 = edge[i], edge[j]
                    out = np.append(L[i] * sign, 0)
                    _quad(concrete, [*p0, zt[0]], [*p1, zt[1]], [*p1, zb[1]], [*p0, zb[0]], out)
                _quad(concrete, [*lo[i], zb[0]], [*lo[j], zb[1]], [*ro[j], zb[1]], [*ro[i], zb[0]], -up)
            build_walls(ln, rails, height=1.0, thick=0.3, only=(st > 0))
            # pillars every ~30 m where the deck is well above the ground
            be = min(b, n - 1)
            # taller bridges get fewer, thicker piers (30 m spans when low, up to 150 m when very high)
            ground = model.natural_fn(xy[a:be + 1])
            clear = float(np.max(h[a:be + 1] - DECK_DEPTH - ground))
            span = float(np.clip(clear * 1.2, 30.0, 150.0))
            last = -1e9
            for k in range(a, be + 1):
                if s[k] - s[a] < 10 or s[be] - s[k] < 10 or s[k] - last < span:
                    continue
                gz = float(ground[k - a])
                top = h[k] - DECK_DEPTH
                if top - gz < 2.0:
                    continue
                last = s[k]
                c, r = xy[k], float(np.clip(0.75 + 0.03 * (top - gz), 0.75, 4.0))
                tdir, ndir = T[k], L[k]
                corners = [c + tdir * r + ndir * r, c - tdir * r + ndir * r, c - tdir * r - ndir * r,
                           c + tdir * r - ndir * r]
                for q in range(4):
                    p0, p1 = corners[q], corners[(q + 1) % 4]
                    out = np.append((p0 + p1) / 2 - c, 0)
                    _quad(solid, [*p0, top], [*p1, top], [*p1, gz - 0.5], [*p0, gz - 0.5], out)
        else:  # ---- tunnel
            off = hw + SHOULDER + 0.3
            wl = fix_folds(_offset(xy, T, off), T)
            wr = fix_folds(_offset(xy, T, -off), T)
            for i in range(a, min(b, n - 1)):
                j = i + 1
                z0 = [h[i] - 0.2, h[j] - 0.2]
                z1 = [h[i] + TUNNEL_HEIGHT, h[j] + TUNNEL_HEIGHT]
                for wall, sign in ((wl, 1), (wr, -1)):
                    inward = np.append(-L[i] * sign, 0)
                    _quad(solid, [*wall[i], z0[0]], [*wall[j], z0[1]], [*wall[j], z1[1]], [*wall[i], z1[0]], inward)
                _quad(concrete, [*wl[i], z1[0]], [*wl[j], z1[1]], [*wr[j], z1[1]], [*wr[i], z1[0]], -up)
                # roof slab top (seen from outside where the hill is thin)
                _quad(concrete, [*wl[i], z1[0] + 0.6], [*wl[j], z1[1] + 0.6], [*wr[j], z1[1] + 0.6],
                      [*wr[i], z1[0] + 0.6], up)
    return count


def _runs(mask):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def orient_tris(pos, tris, want):
    """Flip triangles whose geometric normal opposes the wanted direction."""
    c = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    flip = (c * want).sum(1) < 0
    tris = tris.copy()
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris


def build_junctions(net: Network, mb: MeshBuilder):
    """Junction pads that tilt with the roads meeting there (see network.junction_pads)."""
    from .network import junction_pads

    for c, ch, rim, rh in junction_pads(net):
        segs = len(rim)
        pts = np.vstack([c[None, :], rim])
        pos = np.column_stack([pts, np.concatenate([[ch], rh])])
        i = np.arange(segs)
        tris = np.column_stack([np.zeros(segs, int), 1 + i, 1 + (i + 1) % segs])  # CCW from above
        rad = max(np.linalg.norm(rim[0] - c), 1.0)
        uv = np.column_stack([0.25 + 0.25 * (pts[:, 0] - c[0]) / rad,  # lane area of the texture, no lines
                              (pts[:, 1] - c[1]) / ROAD_TEX_LENGTH_M])
        from .scene import vertex_normals
        mb.add(pos, uv, tris, vertex_normals(pos, tris))


# ------------------------------------------------------------------ terrain mesh

def terrain_points(domain, net: Network, model: TerrainModel, max_points: int = 600_000):
    """Point cloud: dense near roads, coarse far away, plus edge lines and boundary."""
    area = domain.area
    reach = SHOULDER + BLEND
    band_area = sum(ln.length * 2 * (float(ln.hw.max()) + reach) for ln in net.lines)
    sn = max(2.5, math.sqrt(band_area / (max_points * 0.45)))
    sf = float(np.clip(math.sqrt(area / (max_points * 0.45)), 6.0, 20.0))

    # 1) edge lines (crisp transition from under-road to shoulder)
    edges = []
    for ln in net.lines:
        xy, h, hw, T, s, le, re, lo, ro = road_edges(ln)
        for off in (-0.5, SHOULDER + 0.05, SHOULDER + 1.2):
            for side in (1, -1):
                e = fix_folds(_offset(xy, T, side * (hw + off)), T)
                edges.append(e[::1])
    E = np.vstack(edges)

    # 2) dense curvilinear grid across each road band
    dense = []
    for ln in net.lines:
        xy, h, hw, T, s = _closed_arrays(ln)
        n_s = max(2, int(ln.length / sn) + 1)
        t = np.linspace(0, s[-1], n_s)
        cx, cy = np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])
        tx, ty = np.interp(t, s, T[:, 0]), np.interp(t, s, T[:, 1])
        tl = np.hypot(tx, ty)
        tl[tl == 0] = 1
        tx, ty = tx / tl, ty / tl
        hwi = np.interp(t, s, hw)
        offs = np.arange(-(hwi.max() + reach), hwi.max() + reach + 1e-6, sn)
        X = cx[:, None] - ty[:, None] * offs[None, :]
        Y = cy[:, None] + tx[:, None] * offs[None, :]
        dense.append(np.column_stack([X.ravel(), Y.ravel()]))
    D = np.vstack(dense)
    if len(E):
        dE, _ = cKDTree(E).query(D, k=1)
        D = D[dE > 0.8]
    D = _thin(D, 0.7 * sn)

    # 3) coarse grid elsewhere
    x0, y0, x1, y1 = domain.bounds
    gx = np.arange(x0 + sf / 2, x1, sf)
    gy = np.arange(y0 + sf / 2, y1, sf)
    F = np.column_stack([a.ravel() for a in np.meshgrid(gx, gy)])
    if len(F):
        d, _, hw = model.road_info(F)
        F = F[d > hw + reach]

    # 4) boundary
    B = []
    rings = [domain.exterior] + list(domain.interiors) if isinstance(domain, Polygon) else \
        [r for g in domain.geoms for r in [g.exterior, *g.interiors]]
    for r in rings:
        L = r.length
        k = max(8, int(L / sf))
        B.append(np.asarray([r.interpolate(t).coords[0] for t in np.linspace(0, L, k, endpoint=False)]))
    B = np.vstack(B)

    inside = shapely.contains_xy(domain, *np.vstack([E, D, F]).T)
    P = np.vstack([E, D, F])[inside]
    if len(B):
        dB, _ = cKDTree(B).query(P, k=1)
        P = P[dB > 0.35 * sf]
    pts = np.vstack([P, B])
    pts = _thin(pts, 0.25)  # remove exact/near duplicates
    return pts, sn, sf


def _thin(pts, cell):
    if len(pts) == 0:
        return pts
    key = np.floor(pts / cell).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    return pts[np.sort(first)]


def terrain_mesh(domain, pts2d: np.ndarray, model: TerrainModel):
    tri = Delaunay(pts2d)
    t = tri.simplices
    cen = pts2d[t].mean(axis=1)
    keep = shapely.contains_xy(domain, cen[:, 0], cen[:, 1])
    t = t[keep]
    # CCW from above
    p = pts2d
    cross = (p[t[:, 1], 0] - p[t[:, 0], 0]) * (p[t[:, 2], 1] - p[t[:, 0], 1]) - \
            (p[t[:, 1], 1] - p[t[:, 0], 1]) * (p[t[:, 2], 0] - p[t[:, 0], 0])
    t[cross < 0] = t[cross < 0][:, [0, 2, 1]]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    p2 = pts2d[used]
    z = model.height(p2)
    return np.column_stack([p2, z]), inv.reshape(-1, 3)


# ------------------------------------------------------------------ buildings

HOUSE_KINDS = {"house", "detached", "semidetached_house", "terrace", "bungalow", "farm", "cabin", "hut",
               "garage", "garages", "shed", "carport", "static_caravan", "villa", "allotment_house"}
APT_KINDS = {"apartments", "dormitory", "hotel", "residential", "flats"}
COMMERCIAL_KINDS = {"commercial", "retail", "office", "supermarket", "mall", "shop", "kiosk", "bank"}
INDUSTRIAL_KINDS = {"industrial", "warehouse", "factory", "manufacture", "hangar", "storage_tank", "service",
                    "barn", "farm_auxiliary", "greenhouse", "transformer_tower", "parking"}
CIVIC_KINDS = {"church", "cathedral", "chapel", "mosque", "temple", "synagogue", "civic", "public", "government",
               "school", "university", "college", "hospital", "townhall", "train_station", "museum", "kindergarten",
               "fire_station", "stadium", "sports_hall", "religious"}


@dataclass
class BuildingSpec:
    poly: Polygon  # ENU footprint
    style: str  # facade style (textures.FACADES key)
    wall_height: float  # ground -> eaves (m)
    roof_shape: str  # flat | gabled | hipped | pyramidal
    roof_height: float
    min_height: float = 0.0


def plan_building(poly: Polygon, kind: str, height, levels, min_height=0.0, roof_shape=None,
                  roof_height=None, roof_levels=None) -> BuildingSpec:
    """Turn OSM tags into dimensions, using realistic defaults where tags are missing."""
    kind = (kind or "yes").lower()
    area = poly.area
    if kind in HOUSE_KINDS:
        style = "house"
    elif kind in APT_KINDS:
        style = "apartments" if area > 150 or (levels or 0) > 2 else "house"
    elif kind in COMMERCIAL_KINDS:
        style = "commercial"
    elif kind in INDUSTRIAL_KINDS:
        style = "industrial"
    elif kind in CIVIC_KINDS:
        style = "civic"
    else:  # building=yes: guess from size / levels
        style = "house" if area < 160 and (levels or 0) <= 3 and (height or 0) < 12 else "apartments"
        if area > 2500 and (levels or 1) <= 2:
            style = "industrial"

    shape = (roof_shape or "").lower()
    if shape in ("hipped", "half-hipped", "side_hipped"):
        shape = "hipped"
    elif shape in ("pyramidal", "dome", "onion", "cone"):
        shape = "pyramidal"
    elif shape in ("gabled", "skillion", "gambrel", "mansard", "round", "saltbox", "crosspitched"):
        shape = "gabled"
    elif shape == "flat":
        shape = "flat"
    else:  # untagged: houses get pitched roofs, everything else flat
        shape = "gabled" if style == "house" and area < 400 else "flat"

    # roof height
    if roof_height:
        rh = float(roof_height)
    elif roof_levels:
        rh = float(roof_levels) * 2.5
    elif shape != "flat":
        try:
            rect = poly.minimum_rotated_rectangle
            c = np.asarray(rect.exterior.coords)[:4]
            short = min(np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1]))
        except Exception:
            short = 8.0
        rh = float(min(math.tan(math.radians(32)) * short / 2, 6.0))
    else:
        rh = 0.0

    # total height
    storey = 3.0 if style != "commercial" else 3.6
    if height:
        total = float(height)
    elif levels:
        total = float(levels) * storey + 0.6 + rh
    else:
        total = {"house": 6.0 + rh, "apartments": 13.0, "commercial": 8.0, "industrial": 8.0,
                 "civic": 12.0}[style]
        if kind in ("garage", "garages", "shed", "carport"):
            total = 2.8 + rh * 0.5
            rh *= 0.5
    total = float(np.clip(total, 2.5, 500))
    rh = min(rh, total * 0.6)
    wall = max(total - rh - (min_height or 0.0), 1.0)
    return BuildingSpec(poly, style, wall, shape if rh > 0.3 else "flat", rh, float(min_height or 0.0))


def _flat_normal(pts):
    n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    ln = np.linalg.norm(n)
    return n / ln if ln > 1e-9 else np.array([0.0, 0.0, 1.0])


def _add_face(mb: MeshBuilder, pts, uv, want=None):
    """Add a convex planar polygon (fan) with flat normal; flipped to face `want` if given."""
    pts = np.asarray(pts, float)
    k = len(pts)
    tris = np.column_stack([np.zeros(k - 2, int), np.arange(1, k - 1), np.arange(2, k)])
    n = _flat_normal(pts)
    if want is not None and np.dot(n, want) < 0:
        tris = tris[:, [0, 2, 1]]
        n = -n
    mb.add(pts, uv, tris, np.tile(n, (k, 1)))


def build_building(spec: BuildingSpec, model: TerrainModel, walls: dict, roofs_flat: MeshBuilder,
                   roofs_pitched: MeshBuilder):
    """Walls (per facade style) + roof for one building or building:part."""
    from .textures import facade_scale

    poly = orient(spec.poly.simplify(0.25), sign=1.0)
    if poly.is_empty or not isinstance(poly, Polygon) or poly.area < 6:
        return False
    ring = np.asarray(poly.exterior.coords)[:-1]
    if len(ring) < 3:
        return False
    g = model.height(ring)
    g_lo, g_hi = float(g.min()), float(g.max())
    base = g_lo - 0.6 if spec.min_height <= 0 else g_hi + spec.min_height
    eave = g_hi + spec.min_height + spec.wall_height
    top = eave + spec.roof_height
    tw, th = facade_scale(spec.style)
    wmb = walls.setdefault(spec.style, MeshBuilder())

    # walls (one quad per footprint edge, outward normals; UVs in window bays / storeys)
    a, b = ring, np.roll(ring, -1, axis=0)
    m = len(ring)
    el = np.linalg.norm(b - a, axis=1)
    u0 = np.concatenate([[0], np.cumsum(el)[:-1]]) / tw
    u1 = u0 + el / tw
    pos = np.empty((m, 4, 3))
    pos[:, 0, :2], pos[:, 1, :2], pos[:, 2, :2], pos[:, 3, :2] = a, b, b, a
    pos[:, 0, 2] = pos[:, 1, 2] = base
    pos[:, 2, 2] = pos[:, 3, 2] = eave
    vb = (eave - base) / th
    uv = np.stack([np.column_stack([u0, np.full(m, vb)]), np.column_stack([u1, np.full(m, vb)]),
                   np.column_stack([u1, np.zeros(m)]), np.column_stack([u0, np.zeros(m)])], 1)
    d = b - a
    nrm = np.column_stack([d[:, 1], -d[:, 0], np.zeros(m)])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    k = np.arange(m) * 4
    tris = np.vstack([np.column_stack([k, k + 1, k + 2]), np.column_stack([k, k + 2, k + 3])])
    wmb.add(pos.reshape(-1, 3), uv.reshape(-1, 2), tris, np.repeat(nrm, 4, axis=0))

    up = np.array([0.0, 0.0, 1.0])
    shape = spec.roof_shape
    rect = None
    if shape in ("gabled", "hipped"):
        r = poly.minimum_rotated_rectangle
        if isinstance(r, Polygon) and poly.area / max(r.area, 1e-6) >= 0.75:
            rect = np.asarray(r.exterior.coords)[:4]
        else:
            shape = "pyramidal" if poly.area / max(poly.convex_hull.area, 1e-6) > 0.9 else "flat"
    if shape == "pyramidal" and poly.area / max(poly.convex_hull.area, 1e-6) <= 0.9:
        shape = "flat"

    if shape == "flat":
        try:
            tl = [np.asarray(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(poly).geoms]
        except Exception:
            tl = []
        if tl:
            tp = np.vstack(tl)
            ti = np.arange(len(tp)).reshape(-1, 3)
            c = (tp[ti[:, 1], 0] - tp[ti[:, 0], 0]) * (tp[ti[:, 2], 1] - tp[ti[:, 0], 1]) - \
                (tp[ti[:, 1], 1] - tp[ti[:, 0], 1]) * (tp[ti[:, 2], 0] - tp[ti[:, 0], 0])
            ti[c < 0] = ti[c < 0][:, [0, 2, 1]]
            roofs_flat.add(np.column_stack([tp, np.full(len(tp), eave)]), tp / 6.0, ti, np.tile(up, (len(tp), 1)))
        return True

    if shape == "pyramidal":
        apex = np.array([*np.asarray(poly.centroid.coords)[0], top])
        for i in range(m):
            p0 = np.array([*a[i], eave])
            p1 = np.array([*b[i], eave])
            _add_face(roofs_pitched, [p0, p1, apex], np.array([p0[:2], p1[:2], apex[:2]]) / 4.0, up)
        return True

    # gabled / hipped on the minimum rotated rectangle
    r0, r1, r2, r3 = rect
    if np.linalg.norm(r1 - r0) < np.linalg.norm(r2 - r1):
        r0, r1, r2, r3 = r1, r2, r3, r0  # make r0->r1 a long side
    L = np.linalg.norm(r1 - r0)
    W = np.linalg.norm(r2 - r1)
    A = (r0 + r3) / 2
    B = (r1 + r2) / 2
    if shape == "hipped" and L > W * 1.05:
        dirv = (B - A) / max(np.linalg.norm(B - A), 1e-9)
        A, B = A + dirv * W / 2, B - dirv * W / 2
    elif shape == "hipped":
        A = B = (A + B) / 2
    E = lambda q: np.array([q[0], q[1], eave])  # noqa: E731
    T = lambda q: np.array([q[0], q[1], top])  # noqa: E731
    centre = np.array([*((r0 + r2) / 2), eave])
    faces = [[E(r0), E(r1), T(B), T(A)], [E(r2), E(r3), T(A), T(B)]]
    for f in faces:
        f = [q for i, q in enumerate(f) if i == 0 or np.linalg.norm(q - f[i - 1]) > 1e-6]
        if len(f) >= 3:
            want = np.mean(f, axis=0) - centre
            want[2] = abs(want[2]) + 0.5
            _add_face(roofs_pitched, f, np.array([q[:2] for q in f]) / 4.0, want)
    ends = [[E(r1), E(r2), T(B)], [E(r3), E(r0), T(A)]]
    for f in ends:
        out = np.mean(f, axis=0) - centre
        out[2] = 0
        if shape == "hipped":
            out[2] = 0.5
            _add_face(roofs_pitched, f, np.array([q[:2] for q in f]) / 4.0, out)
        else:  # gable wall, facade texture
            uvs = np.array([[0, (top - eave) / th], [W / tw, (top - eave) / th], [W / tw / 2, 0]])
            _add_face(wmb, f, uvs, out)
    return True


# ------------------------------------------------------------------ trees

def scatter_trees(areas_enu, points_enu, rows_enu, exclude, domain, cap: int, seed: int = 11):
    """Return (N, 2) tree positions."""
    rng = np.random.default_rng(seed)
    out = []
    for poly, dens in areas_enu:
        poly = poly.intersection(domain)
        if poly.is_empty:
            continue
        n = int(min(poly.area * dens, cap))
        if n <= 0:
            continue
        x0, y0, x1, y1 = poly.bounds
        cand = np.column_stack([rng.uniform(x0, x1, n * 2), rng.uniform(y0, y1, n * 2)])
        cand = cand[shapely.contains_xy(poly, cand[:, 0], cand[:, 1])][:n]
        out.append(cand)
    if points_enu is not None and len(points_enu):
        out.append(points_enu)
    for ln in rows_enu:
        L = ln.length
        if L > 0:
            out.append(np.asarray([ln.interpolate(t).coords[0] for t in np.arange(0, L, 7.0)]))
    if not out:
        return np.zeros((0, 2))
    P = np.vstack(out)
    P = P[shapely.contains_xy(domain, P[:, 0], P[:, 1])]
    if exclude is not None and not exclude.is_empty and len(P):
        P = P[~shapely.contains_xy(exclude, P[:, 0], P[:, 1])]
    P = _thin(P, 2.5)
    if len(P) > cap:
        P = P[rng.choice(len(P), cap, replace=False)]
    return P


def build_trees(P: np.ndarray, model: TerrainModel, mb: MeshBuilder, seed: int = 12):
    if len(P) == 0:
        return
    rng = np.random.default_rng(seed)
    z = model.height(P) - 0.2
    H = rng.uniform(7, 14, len(P))
    W = H * rng.uniform(0.45, 0.6, len(P))
    rot = rng.uniform(0, math.pi, len(P))
    quads_pos, quads_uv = [], []
    for k, ang in enumerate((0.0, math.pi / 2)):
        dx = np.cos(rot + ang) * W / 2
        dy = np.sin(rot + ang) * W / 2
        a = np.column_stack([P[:, 0] - dx, P[:, 1] - dy, z])
        b = np.column_stack([P[:, 0] + dx, P[:, 1] + dy, z])
        c = b + np.column_stack([np.zeros(len(P)), np.zeros(len(P)), H])
        d = a + np.column_stack([np.zeros(len(P)), np.zeros(len(P)), H])
        quads_pos.append(np.stack([a, b, c, d], 1))
        quads_pos.append(np.stack([b, a, d, c], 1))  # back side
    n_quads = len(quads_pos)
    pos = np.concatenate(quads_pos, axis=0).reshape(-1, 3)
    uvq = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    uv = np.tile(uvq, (n_quads * len(P), 1))
    base = np.arange(n_quads * len(P)) * 4
    tris = np.vstack([np.column_stack([base, base + 1, base + 2]), np.column_stack([base, base + 2, base + 3])])
    # winding: both sides exist; make each face point to its own side
    nrm = np.tile([0, 0, 1.0], (len(pos), 1))  # soft "up" normals light cards evenly
    mb.add(pos, uv, tris, nrm)

