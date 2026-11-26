"""Mesh generation in ENU (x east, y north, z up)."""
from __future__ import annotations

import math

import numpy as np
import shapely
from scipy.spatial import Delaunay, cKDTree
from shapely.geometry import Point, Polygon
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
        self.samples = samples
        self.tree = cKDTree(samples[:, :2])
        self.max_reach = float(samples[:, 3].max() + SHOULDER + BLEND)

    def road_info(self, xy):
        d, i = self.tree.query(xy, k=1)
        s = self.samples[i]
        return d, s[:, 2], s[:, 3]

    def height(self, xy: np.ndarray) -> np.ndarray:
        nat = self.natural_fn(xy)
        d, hr, hw = self.road_info(xy)
        edge = hw + SHOULDER
        h = nat.copy()
        t = np.clip((d - (hw - 0.5)) / (SHOULDER + 0.5), 0, 1)
        inner = d <= edge
        h[inner] = (hr - UNDER + (UNDER - 0.06) * t)[inner]
        blend = (d > edge) & (d < edge + BLEND)
        f = np.clip((d - edge) / BLEND, 0, 1)
        f = f * f * (3 - 2 * f)
        h[blend] = ((hr - 0.06) * (1 - f) + nat * f)[blend]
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


def build_walls(ln: RoadLine, walls: MeshBuilder, skip_fn=None, height=0.8, thick=0.18):
    """Low guardrail-style walls just beyond each shoulder. skip_fn(xy)->bool mask of gaps."""
    xy, h, hw, T, s = _closed_arrays(ln)
    n = len(xy)
    for side in (1, -1):
        base = fix_folds(_offset(xy, T, side * (hw + SHOULDER + 0.3)), T)
        outer = fix_folds(_offset(xy, T, side * (hw + SHOULDER + 0.3 + thick)), T)
        keep = np.ones(n, bool) if skip_fn is None else ~skip_fn(base)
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


def build_junctions(net: Network, mb: MeshBuilder, segs: int = 20):
    for xy, hgt, rad in net.junctions:
        ang = np.linspace(0, 2 * math.pi, segs, endpoint=False)
        ring = np.column_stack([xy[0] + rad * np.cos(ang), xy[1] + rad * np.sin(ang)])
        pts = np.vstack([xy[None, :], ring])
        pos = np.column_stack([pts, np.full(len(pts), hgt + 0.025)])
        i = np.arange(segs)
        tris = np.column_stack([np.zeros(segs, int), 1 + i, 1 + (i + 1) % segs])  # CCW
        uv = np.column_stack([0.5 + 0.0 * pts[:, 0], (pts[:, 1] - xy[1]) / ROAD_TEX_LENGTH_M])
        uv[:, 0] = 0.25 + 0.25 * (pts[:, 0] - xy[0]) / max(rad, 1)  # sample lane area, avoid lines
        mb.add(pos, uv, tris, np.tile([0, 0, 1.0], (len(pts), 1)))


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

def build_buildings(polys_enu, heights, model: TerrainModel, walls: MeshBuilder, roofs: MeshBuilder):
    count = 0
    for poly, H in zip(polys_enu, heights):
        poly = orient(poly.simplify(0.3), sign=1.0)
        if poly.is_empty or poly.area < 12 or not isinstance(poly, Polygon):
            continue
        ring = np.asarray(poly.exterior.coords)[:-1]
        if len(ring) < 3:
            continue
        g = model.height(ring)
        base = float(g.min()) - 0.5
        top = float(g.max()) + H
        a = ring
        b = np.roll(ring, -1, axis=0)
        m = len(ring)
        el = np.linalg.norm(b - a, axis=1)
        u0 = np.concatenate([[0], np.cumsum(el)[:-1]]) / 4.0
        u1 = u0 + el / 4.0
        pos = np.empty((m, 4, 3))
        pos[:, 0, :2], pos[:, 1, :2], pos[:, 2, :2], pos[:, 3, :2] = a, b, b, a
        pos[:, 0, 2] = pos[:, 1, 2] = base
        pos[:, 2, 2] = pos[:, 3, 2] = top
        vtop = (top - base) / 3.0
        uv = np.empty((m, 4, 2))
        uv[:, 0] = np.column_stack([u0, np.full(m, vtop)])
        uv[:, 1] = np.column_stack([u1, np.full(m, vtop)])
        uv[:, 2] = np.column_stack([u1, np.zeros(m)])
        uv[:, 3] = np.column_stack([u0, np.zeros(m)])
        d = b - a
        nrm = np.column_stack([d[:, 1], -d[:, 0], np.zeros(m)])  # outward for CCW ring
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        k = np.arange(m) * 4
        tris = np.vstack([np.column_stack([k, k + 1, k + 2]), np.column_stack([k, k + 2, k + 3])])
        walls.add(pos.reshape(-1, 3), uv.reshape(-1, 2), tris, np.repeat(nrm, 4, axis=0))
        # roof
        try:
            tri_geoms = shapely.constrained_delaunay_triangles(poly)
            tl = [np.asarray(g.exterior.coords)[:3] for g in tri_geoms.geoms]
        except Exception:
            tl = []
        if tl:
            tp = np.vstack(tl)
            tp3 = np.column_stack([tp, np.full(len(tp), top)])
            ti = np.arange(len(tp)).reshape(-1, 3)
            c = (tp[ti[:, 1], 0] - tp[ti[:, 0], 0]) * (tp[ti[:, 2], 1] - tp[ti[:, 0], 1]) - \
                (tp[ti[:, 1], 1] - tp[ti[:, 0], 1]) * (tp[ti[:, 2], 0] - tp[ti[:, 0], 0])
            ti[c < 0] = ti[c < 0][:, [0, 2, 1]]
            roofs.add(tp3, tp / 6.0, ti, np.tile([0, 0, 1.0], (len(tp), 1)))
        count += 1
    return count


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


def point_in_domain(domain, x, y) -> bool:
    return domain.contains(Point(x, y))
