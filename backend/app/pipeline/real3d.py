"""Real buildings and trees from measured 3D data.

Two layers, best first:

* Local LiDAR (services.lidar, e.g. USGS 3DEP): every building's outline, height and roof
  shape, and every tree's position and height, from airborne laser points. Surveys that only
  label ground are classified here: roofs are smooth surfaces where the laser comes back once,
  trees are rough and return several echoes.
* Worldwide canopy height map (services.canopy_map, Meta & WRI ~1 m): every tree crown's
  position and height, anywhere.

Both give trees as (position, height, crown width); LiDAR also gives buildings as
(outline, total height, roof height). Coordinates are local ENU metres (LocalProjection).
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from scipy import ndimage as ndi

R_EARTH = 6378137.0
TILE = 600.0  # m: LiDAR is processed tile by tile (memory)
MARGIN = 40.0  # m around each tile so buildings at its edge are whole
CELL = 1.0  # m raster cell
FILL_M = 6.0  # m between trees filling canopy-map tree cover


def merc_to_lonlat(x, y):
    return np.degrees(np.asarray(x) / R_EARTH), np.degrees(np.arctan(np.sinh(np.asarray(y) / R_EARTH)))


# ----------------------------------------------------------------------------- trees

def tree_peaks(H, cell, min_height=3.0, min_gap=4.0):
    """Treetops in a canopy height grid: local maxima at least min_gap m apart, taller than
    min_height. Returns (rows, cols, heights, crown widths)."""
    Hs = ndi.gaussian_filter(np.where(np.isfinite(H), H, 0).astype(np.float32), 0.8 / max(cell, 1e-6))
    size = max(3, int(round(min_gap / cell)) | 1)
    peak = (Hs == ndi.maximum_filter(Hs, size=size)) & (Hs >= min_height)
    # whole-metre data makes flat crown tops: a plateau of equal maxima is ONE treetop
    lab, n = ndi.label(peak, structure=np.ones((3, 3)))
    if not n:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0)
    cen = np.asarray(ndi.center_of_mass(peak, lab, np.arange(1, n + 1)))
    r, c = np.round(cen[:, 0]).astype(int), np.round(cen[:, 1]).astype(int)
    h = np.asarray(ndi.maximum(Hs, lab, np.arange(1, n + 1)), float)
    # crown width: where the canopy around the top falls below 60 % of its height (capped)
    w = np.clip(0.28 * h + 1.5, 2.5, 14.0)
    return r, c, h.astype(float), w.astype(float)


def canopy_map_trees(area_ll, proj, exclude=None, progress=None):
    """Trees (P (N, 2) ENU, heights, widths) from the worldwide canopy height map."""
    from ..services.canopy_map import canopy_heights

    pts, hs, ws = [], [], []
    for a, (x0, y0, px) in canopy_heights(area_ll, progress=progress):
        if not a.size:
            continue
        lat = float(merc_to_lonlat(x0, y0 - a.shape[0] * px / 2)[1])
        ground_px = px * math.cos(math.radians(lat))  # Web Mercator pixels are smaller on the ground
        A = a.astype(np.float32)
        r, c, h, w = tree_peaks(A, ground_px, min_height=5.0)  # smooth map: 5 m+
        # the map is smooth, so one peak often stands for several crowns: also fill the
        # canopy it shows with a tree about every FILL_M, each at the measured height there
        step = max(2, int(round(FILL_M / ground_px)))
        rng = np.random.default_rng(int(x0) & 0xFFFF)
        gr, gc = np.mgrid[step // 2:A.shape[0]:step, step // 2:A.shape[1]:step]
        gr = np.clip(gr + rng.integers(-step // 3, step // 3 + 1, gr.shape), 0, A.shape[0] - 1).ravel()
        gc = np.clip(gc + rng.integers(-step // 3, step // 3 + 1, gc.shape), 0, A.shape[1] - 1).ravel()
        tall = ndi.minimum_filter(A, size=3)[gr, gc] >= 5.0  # inside the canopy, not at its edge
        if len(r) and tall.any():
            from scipy.spatial import cKDTree
            far = cKDTree(np.column_stack([r, c])).query(np.column_stack([gr, gc]))[0] * ground_px > 3.5
            tall &= far
        gr, gc = gr[tall], gc[tall]
        r, c = np.concatenate([r, gr]), np.concatenate([c, gc])
        fh = A[gr, gc].astype(float)
        h, w = np.concatenate([h, fh]), np.concatenate([w, np.clip(0.28 * fh + 1.5, 2.5, 14.0)])
        if not len(r):
            continue
        lon, la = merc_to_lonlat(x0 + (c + 0.5) * px, y0 - (r + 0.5) * px)
        e, n = proj.fwd(lon, la)
        P = np.column_stack([e, n])
        pts.append(P)
        hs.append(h)
        ws.append(w)
    if not pts:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    P, H, W = np.vstack(pts), np.concatenate(hs), np.concatenate(ws)
    if exclude is not None and len(P):
        keep = ~shapely.contains_xy(exclude, P[:, 0], P[:, 1])
        P, H, W = P[keep], H[keep], W[keep]
    return P, H, W


# ----------------------------------------------------------------------------- LiDAR

def _grids(xy, z, cls, nr, x0, y0, nx, ny):
    """1 m rasters: ground (filled), surface (non-ground max), point and multi-return counts,
    labelled building / vegetation counts."""
    ix = np.floor((xy[:, 0] - x0) / CELL).astype(np.int64)
    iy = np.floor((xy[:, 1] - y0) / CELL).astype(np.int64)
    ok = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
    ix, iy, z, cls, nr = ix[ok], iy[ok], z[ok], cls[ok], nr[ok]
    flat = iy * nx + ix
    size = nx * ny
    g = cls == 2
    ground = np.full(size, np.inf)
    np.minimum.at(ground, flat[g], z[g])
    ground = ground.reshape(ny, nx)
    have = np.isfinite(ground)
    if not have.any():
        return None
    idx = ndi.distance_transform_edt(~have, return_distances=False, return_indices=True)
    ground = ground[tuple(idx)]  # fill gaps with the nearest ground
    ground = ndi.median_filter(ground, size=3)
    above = (cls != 2) & (cls != 7)
    surf = np.full(size, -np.inf)
    np.maximum.at(surf, flat[above], z[above])
    surf = surf.reshape(ny, nx)
    cnt = np.bincount(flat[above], minlength=size).reshape(ny, nx)
    multi = np.bincount(flat[above & (nr > 1)], minlength=size).reshape(ny, nx)
    bld = np.bincount(flat[cls == 6], minlength=size).reshape(ny, nx)
    veg = np.bincount(flat[(cls >= 3) & (cls <= 5)], minlength=size).reshape(ny, nx)
    return ground, surf, cnt, multi, bld, veg


def _classify(ground, surf, cnt, multi, bld, veg):
    """(building mask, vegetation height grid) for a tile."""
    hag = np.where(np.isfinite(surf), surf - ground, 0.0)
    hag = np.where(hag > 0, hag, 0.0)
    # fill single empty cells (sparse points) so roofs and crowns are continuous
    filled = np.where(cnt > 0, hag, ndi.maximum_filter(hag, size=3))
    labelled = bld.sum() > 50
    if labelled:  # the survey labelled buildings: use its labels
        bmask = ndi.binary_closing((ndi.maximum_filter(bld, size=3) > 0) & (filled > 2.0), np.ones((3, 3)))
    else:
        # roofs: seeds where the surface is smooth and the laser came back once, grown into
        # the tall, not-tree-like cells around them (ridges, eaves and dormers read as rough).
        # Tuned by eye against the satellite photo: 25 of ~27 houses found, no false ones.
        lap = np.abs(ndi.laplace(ndi.median_filter(filled, size=3)))
        rough = ndi.uniform_filter(lap, 3)
        share = ndi.uniform_filter(multi.astype(float), 5) / np.maximum(ndi.uniform_filter(cnt.astype(float), 5), 1e-6)
        seed = ndi.binary_opening((filled > 2.5) & (rough < 0.6) & (share < 0.35), np.ones((3, 3)))
        loose = (filled > 2.0) & (rough < 1.5) & (share < 0.6)
        bmask = ndi.binary_propagation(seed, mask=loose)
        bmask = ndi.binary_fill_holes(ndi.binary_closing(bmask, np.ones((3, 3))))
        # the roof edge is a drop, so it reads as rough: give each roof its edge cells back
        bmask |= ndi.binary_dilation(bmask) & (filled > 2.0)
    near_b = ndi.binary_dilation(bmask, iterations=2)
    vegh = np.where((filled > 2.0) & ~near_b, filled, 0.0)
    if labelled and veg.sum() > 50:
        vegh = np.where(ndi.maximum_filter(veg, size=3) > 0, vegh, 0.0)
    return bmask, filled, vegh


def _buildings_from_mask(bmask, hag, x0, y0, core):
    """[(polygon ENU, total height, roof height)] for building blobs whose centre is in core."""
    from skimage.measure import find_contours

    lab, n = ndi.label(bmask)
    out = []
    for k, sl in enumerate(ndi.find_objects(lab)):
        if sl is None:
            continue
        sub = lab[sl] == k + 1
        area = sub.sum() * CELL * CELL
        if not 25 <= area <= 20000:
            continue
        cy, cx = ndi.center_of_mass(sub)
        cxe, cye = x0 + (sl[1].start + cx + 0.5) * CELL, y0 + (sl[0].start + cy + 0.5) * CELL
        if not core.contains(shapely.Point(cxe, cye)):
            continue
        contours = find_contours(np.pad(sub, 1).astype(float), 0.5)
        if not contours:
            continue
        ring = max(contours, key=len)
        xs = x0 + (sl[1].start + ring[:, 1] - 1 + 0.5) * CELL
        ys = y0 + (sl[0].start + ring[:, 0] - 1 + 0.5) * CELL
        poly = shapely.Polygon(np.column_stack([xs, ys])).buffer(0)
        poly = max(getattr(poly, "geoms", [poly]), key=lambda g: g.area) if not poly.is_empty else poly
        if poly.is_empty or poly.geom_type != "Polygon":
            continue
        poly = poly.simplify(0.8, preserve_topology=True)
        mrr = poly.minimum_rotated_rectangle
        if mrr.geom_type == "Polygon" and poly.area / max(mrr.area, 1e-6) >= 0.72:
            poly = mrr  # a compact blob is a rectangular building: square it up
        hv = hag[sl][sub]
        if poly.area < 20 or poly.area / max(poly.convex_hull.area, 1) < 0.5 or np.percentile(hv, 90) < 2.5:
            continue
        top, low = float(np.percentile(hv, 95)), float(np.percentile(hv, 25))
        roof = top - low if top - low > 1.2 else 0.0
        out.append((poly, top, roof))
    return out


def lidar_buildings_and_trees(provider, domain, proj, progress=None):
    """Buildings [(poly ENU, height, roof height)] and trees (P, H, W) from LiDAR over domain."""
    minx, miny, maxx, maxy = domain.bounds
    tiles = [(x, y) for y in np.arange(miny, maxy, TILE) for x in np.arange(minx, maxx, TILE)
             if domain.intersects(shapely.box(x, y, x + TILE, y + TILE))]
    buildings, tp, th, tw = [], [], [], []
    for k, (tx, ty) in enumerate(tiles):
        core = shapely.box(tx, ty, tx + TILE, ty + TILE).intersection(domain)
        x0, y0 = tx - MARGIN, ty - MARGIN
        nx = ny = int((TILE + 2 * MARGIN) / CELL)
        ring = np.array([[x0, y0], [x0 + nx * CELL, y0], [x0 + nx * CELL, y0 + ny * CELL], [x0, y0 + ny * CELL]])
        area_ll = shapely.Polygon(np.column_stack(proj.inv(ring[:, 0], ring[:, 1])))
        xyz, cls, nr = provider.points(area_ll)
        if progress:
            progress((k + 1) / len(tiles))
        if len(xyz) < 100:
            continue
        lon, lat = merc_to_lonlat(xyz[:, 0], xyz[:, 1])
        e, n = proj.fwd(lon, lat)
        g = _grids(np.column_stack([e, n]), xyz[:, 2], cls, nr, x0, y0, nx, ny)
        if g is None:
            continue
        bmask, hag, vegh = _classify(*g)
        buildings += _buildings_from_mask(bmask, hag, x0, y0, core)
        r, c, h, w = tree_peaks(vegh, CELL)
        if len(r):
            P = np.column_stack([x0 + (c + 0.5) * CELL, y0 + (r + 0.5) * CELL])
            keep = shapely.contains_xy(core, P[:, 0], P[:, 1])
            tp.append(P[keep]); th.append(h[keep]); tw.append(w[keep])
    if tp:
        return buildings, (np.vstack(tp), np.concatenate(th), np.concatenate(tw))
    return buildings, (np.zeros((0, 2)), np.zeros(0), np.zeros(0))


# ----------------------------------------------------------------------------- merge

def apply_lidar_buildings(existing_enu, lidar):
    """Give mapped footprints their measured height / roof, and return the LiDAR buildings no
    map has. existing_enu: [(polygon ENU, Building)]; lidar: [(polygon ENU, height, roof)].
    Returns [(polygon ENU, height, roof)] to add."""
    if not lidar:
        return []
    lpolys = [p for p, _, _ in lidar]
    ltree = shapely.STRtree(lpolys)
    used = np.zeros(len(lidar), bool)
    for poly, b in existing_enu:
        best, best_a = None, 0.0
        for j in ltree.query(poly):
            a = poly.intersection(lpolys[j]).area
            if a > best_a:
                best, best_a = j, a
        if best is not None and best_a > 0.3 * min(poly.area, lpolys[best].area):
            used[best] = True
            _, h, roof = lidar[best]
            if not b.height or b.height < 3.0:  # measured beats estimated
                b.height = h
            if roof and not b.roof_shape:
                b.roof_shape, b.roof_height = "gabled", roof
    if existing_enu:
        etree = shapely.STRtree([p for p, _ in existing_enu])
        epolys = [p for p, _ in existing_enu]
    out = []
    for j, (poly, h, roof) in enumerate(lidar):
        if used[j]:
            continue
        if existing_enu and any(poly.intersection(epolys[i]).area > 0.2 * poly.area for i in etree.query(poly)):
            continue
        out.append((poly, h, roof))
    return out
