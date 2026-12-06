"""Lakes, ponds, reservoirs and rivers from OpenStreetMap as water surfaces.

Each water body gets a level field (low ground nearby, smoothed, so a river can fall along
its length while a lake stays flat), the ground inside it is lowered below that level
(fading in over BANK metres from the shore, so banks stay where the map puts them), and a
water surface mesh is laid at the level. Roads are left alone: water is cut back from them.
"""
from __future__ import annotations

import numpy as np
import shapely
from scipy import ndimage as ndi
from scipy.spatial import Delaunay

CELL = 4.0  # m: level grid
BANK = 6.0  # m from the shore over which the bed drops below the water
BED = 0.5  # m: the bed this far under the surface
MIN_AREA = 150.0  # m2: smaller ponds are not worth a mesh


class WaterBody:
    def __init__(self, poly, x0, y0, level):
        self.poly, self.x0, self.y0, self.level = poly, x0, y0, level
        self.boundary = poly.boundary

    def level_at(self, xy):
        cols = (xy[:, 0] - self.x0) / CELL - 0.5
        rows = (xy[:, 1] - self.y0) / CELL - 0.5
        return ndi.map_coordinates(self.level, [rows, cols], order=1, mode="nearest")


def water_bodies(polys_enu, natural, keep_out=None, domain=None):
    """[WaterBody] from ENU water polygons. natural(xy) -> ground height; keep_out: area the
    water must not cover (roads); domain: clip to the build area."""
    shapes = []
    for p in polys_enu:
        if domain is not None:
            p = p.intersection(domain)
        if keep_out is not None:
            p = p.difference(keep_out)
        for g in getattr(p, "geoms", [p]):
            if g.geom_type == "Polygon" and g.area >= MIN_AREA:
                shapes.append(g)
    if not shapes:
        return []
    merged = shapely.unary_union(shapes)
    out = []
    for p in getattr(merged, "geoms", [merged]):
        if p.geom_type != "Polygon" or p.area < MIN_AREA:
            continue
        a, b, c, d = p.bounds
        x0, y0 = a - 40.0, b - 40.0
        nx, ny = int(np.ceil((c + 40.0 - x0) / CELL)), int(np.ceil((d + 40.0 - y0) / CELL))
        yy, xx = np.mgrid[0:ny, 0:nx]
        P = np.column_stack([(x0 + (xx + 0.5) * CELL).ravel(), (y0 + (yy + 0.5) * CELL).ravel()])
        T = np.asarray(natural(P), float).reshape(ny, nx)
        inside = shapely.contains_xy(p, P[:, 0], P[:, 1]).reshape(ny, nx)
        if not inside.any():
            continue
        # the water surface: the low ground within ~36 m, smoothed (a river falls, a lake is flat)
        low = ndi.minimum_filter(np.where(inside, T, np.inf), size=9)
        low = np.where(np.isfinite(low), low, np.nan)
        have = np.isfinite(low)
        if not have.any():
            continue
        idx = ndi.distance_transform_edt(~have, return_distances=False, return_indices=True)
        low = low[tuple(idx)]
        level = ndi.gaussian_filter(low, 3.0) + 0.05
        if not _river_like(p):  # ponds and lakes are flat; only long, narrow water falls
            level = np.full(level.shape, float(np.percentile(level[inside], 20)))
        out.append(WaterBody(p, x0, y0, level))
    return out


SEA_LEVEL = 0.0  # m: the elevation data (and the datum-matched LiDAR ground) is relative to it


def sea_polygons(coast_enu, domain):
    """Parts of domain that are sea, from coastline lines (land on the left, sea on the right).
    The domain is cut along the coastlines and each piece is classified by which side of the
    nearest coastline it lies on."""
    from shapely.ops import polygonize, unary_union

    lines = [c for c in coast_enu if c.length > 0 and c.intersects(domain)]
    if not lines:
        return []
    cut = unary_union([domain.boundary] + [c.intersection(domain.buffer(1.0)) for c in lines])
    faces = [f for f in polygonize(cut) if f.area > 1.0 and domain.contains(f.representative_point())]
    sea = []
    for f in faces:
        p = f.representative_point()
        # nearest coastline segment and its direction
        best = None
        for c in lines:
            d = c.distance(p)
            if best is None or d < best[0]:
                best = (d, c)
        c = best[1]
        t = c.project(p)
        a = np.asarray(c.interpolate(max(t - 1.0, 0.0)).coords[0])
        b = np.asarray(c.interpolate(min(t + 1.0, c.length)).coords[0])
        q = np.asarray(c.interpolate(t).coords[0])
        tan = b - a
        rel = np.asarray(p.coords[0]) - q
        if tan[0] * rel[1] - tan[1] * rel[0] < 0:  # right of the coastline: sea
            sea.append(f)
    return sea


def sea_bodies(coast_enu, domain, keep_out=None):
    """[WaterBody] for the sea within domain, flat at SEA_LEVEL."""
    out = []
    for p in sea_polygons(coast_enu, domain):
        if keep_out is not None:
            p = p.difference(keep_out)
        for g in getattr(p, "geoms", [p]):
            if g.geom_type == "Polygon" and g.area >= MIN_AREA:
                a, b, c, d = g.bounds
                x0, y0 = a - 40.0, b - 40.0
                nx = int(np.ceil((c + 40.0 - x0) / CELL))
                ny = int(np.ceil((d + 40.0 - y0) / CELL))
                out.append(WaterBody(g, x0, y0, np.full((ny, nx), SEA_LEVEL)))
    return out


def _river_like(p) -> bool:
    """Long and narrow (a river or canal), as opposed to a pond or lake."""
    r = p.minimum_rotated_rectangle
    if r.geom_type != "Polygon":
        return False
    xy = np.asarray(r.exterior.coords)[:4]
    a, b = np.linalg.norm(xy[1] - xy[0]), np.linalg.norm(xy[2] - xy[1])
    long_side, short_side = max(a, b), max(min(a, b), 1e-6)
    width = p.area / max(p.length / 2, 1e-6)  # mean width of a strip
    return long_side / short_side > 4 or (long_side > 300 and width < 0.15 * long_side)


def carve(natural, bodies):
    """natural(xy) with the ground inside water bodies lowered under the surface."""
    if not bodies:
        return natural
    tree = shapely.STRtree([w.poly for w in bodies])

    def fn(xy):
        xy = np.asarray(xy, float)
        z = np.array(natural(xy), float)
        if not len(xy):
            return z
        pts = shapely.points(xy[:, 0], xy[:, 1])
        hit_p, hit_w = tree.query(pts, predicate="within")
        for k in np.unique(hit_w):
            w = bodies[k]
            sel = hit_p[hit_w == k]
            d = shapely.distance(w.boundary, pts[sel])
            f = np.clip(d / BANK, 0.0, 1.0)
            bed = w.level_at(xy[sel]) - BED
            z[sel] = z[sel] - f * np.maximum(0.0, z[sel] - bed)
        return z

    return fn


def water_mesh(bodies, mb, spacing=6.0):
    """Water surfaces (triangulated polygons at the level) into MeshBuilder mb."""
    n = 0
    for w in bodies:
        p = w.poly
        ring_pts = []
        for ring in [p.exterior, *p.interiors]:
            L = ring.length
            k = max(4, int(L / spacing))
            ring_pts.append(np.array([ring.interpolate(t).coords[0] for t in np.linspace(0, L, k, endpoint=False)]))
        a, b, c, d = p.bounds
        gx, gy = np.meshgrid(np.arange(a + spacing / 2, c, spacing), np.arange(b + spacing / 2, d, spacing))
        G = np.column_stack([gx.ravel(), gy.ravel()])
        if len(G):
            inner = p.buffer(-spacing * 0.4)
            G = G[shapely.contains_xy(inner, G[:, 0], G[:, 1])] if not inner.is_empty else G[:0]
        V = np.vstack(ring_pts + [G])
        if len(V) < 3:
            continue
        tri = Delaunay(V).simplices
        cen = V[tri].mean(axis=1)
        keep = shapely.contains_xy(p, cen[:, 0], cen[:, 1])
        tri = tri[keep]
        if not len(tri):
            continue
        z = w.level_at(V)
        P3 = np.column_stack([V, z])
        e1, e2 = P3[tri[:, 1]] - P3[tri[:, 0]], P3[tri[:, 2]] - P3[tri[:, 0]]
        up = np.cross(e1, e2)[:, 2] >= 0
        tri[~up] = tri[~up][:, [0, 2, 1]]  # all faces up
        mb.add(P3, V / 8.0, tri, np.tile([0.0, 0.0, 1.0], (len(V), 1)))
        n += 1
    return n
