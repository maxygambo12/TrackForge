"""Real buildings and trees from measured 3D data.

Two layers, best first:

* Local LiDAR: every building's outline, height and roof shape, and every tree's position
  and height. Either airborne laser points (services.lidar, USGS 3DEP) or a country's surface
  and terrain height grids (services.dsm: NL, England, France, Flanders, NRW, Poland,
  Switzerland, Canada, New Zealand). Each 600 m tile uses the first source with data there,
  so a route crossing a border uses each side's survey. Unlabelled data is classified here:
  roofs are smooth surfaces where the laser comes back once, trees are rough (and return
  several echoes, when the points say so). Mapped buildings get their measured height from
  either; only point clouds add buildings no map has.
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

def merc_to_enu(x, y, proj):
    """Web Mercator -> local ENU for many points. Over one LiDAR tile the projection is a
    smooth, nearly linear map, so a quadratic fitted to 64 exactly projected points matches
    it to well under a millimetre at a fraction of the cost of projecting every point."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 2000:
        lon, lat = merc_to_lonlat(x, y)
        return proj.fwd(lon, lat)
    gx, gy = np.meshgrid(np.linspace(x.min(), x.max(), 8), np.linspace(y.min(), y.max(), 8))
    gx, gy = gx.ravel(), gy.ravel()
    lon, lat = merc_to_lonlat(gx, gy)
    ge, gn = proj.fwd(lon, lat)
    cx, cy = gx.mean(), gy.mean()
    sx = max(np.ptp(gx), 1.0)
    sy = max(np.ptp(gy), 1.0)

    def basis(u, v):
        u = (u - cx) / sx
        v = (v - cy) / sy
        return np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])

    B = basis(gx, gy)
    ce = np.linalg.lstsq(B, ge, rcond=None)[0]
    cn = np.linalg.lstsq(B, gn, rcond=None)[0]
    A = basis(x, y)
    return A @ ce, A @ cn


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
    hs = np.asarray(ndi.maximum(Hs, lab, np.arange(1, n + 1)), float)
    # the height from the unsmoothed grid near the top: smoothing shaves a pine's sharp tip
    raw = np.where(np.isfinite(H), H, 0).astype(np.float32)
    near = max(3, int(round(2.0 / cell)) | 1)
    h = np.maximum(hs, ndi.maximum_filter(raw, size=near)[r, c].astype(float))
    w = np.clip(0.28 * h + 1.5, 2.5, 14.0)  # typical crown width for the height
    if cell <= 1.5:  # fine enough to measure: where the canopy falls below 60 % of the top
        meas = crown_widths(Hs, r, c, hs, cell)
        ok = np.isfinite(meas)
        w[ok] = np.clip(meas[ok], 1.5, 16.0)
    return r, c, h.astype(float), w.astype(float)


def crown_widths(Hs, r, c, h, cell, frac=0.6, max_r=9.0):
    """Measured crown widths (m): from each top, walk out in 8 directions until the canopy is
    below frac of the top's height (or rises again: the next crown) and average the radii.
    Conifers come out narrow for their height, broadleaf crowns wide. NaN where unmeasurable."""
    ny, nx = Hs.shape
    steps = int(max_r / cell)
    dirs = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
    radii = np.full((len(r), len(dirs)), np.nan)
    for j, (dy, dx) in enumerate(dirs):
        unit = np.hypot(dy, dx) * cell
        done = np.zeros(len(r), bool)
        prev = h.copy()
        for k in range(1, steps + 1):
            rr, cc = r + dy * k, c + dx * k
            inside = (rr >= 0) & (rr < ny) & (cc >= 0) & (cc < nx)
            v = np.where(inside, Hs[np.clip(rr, 0, ny - 1), np.clip(cc, 0, nx - 1)], 0.0)
            edge = ~done & ((v < frac * h) | (v > prev + 0.5) | ~inside)
            radii[edge, j] = (k - 0.5) * unit
            done |= edge
            prev = np.where(done, prev, v)
        radii[~done, j] = steps * unit
    return 2.0 * np.nanmedian(radii, axis=1)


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

def _smooth_fill(v, have, sigma=1.0):
    """Gaps in a sparse ground grid filled smoothly (normalised Gaussian convolution, widening
    until every cell is reached) rather than by copying the nearest cell, which leaves steps
    on slopes. The known cells are smoothed by sigma too (laser ground is noisy per cell)."""
    out = np.full(v.shape, np.nan)
    w = have.astype(float)
    vv = np.where(have, v, 0.0)
    for sg in (sigma, 2.5 * sigma, 6 * sigma, 15 * sigma):
        den = ndi.gaussian_filter(w, sg)
        fill = np.isnan(out) & (den > 0.02)
        out[fill] = (ndi.gaussian_filter(vv, sg)[fill] / den[fill])
        if not np.isnan(out).any():
            return out
    miss = np.isnan(out)
    idx = ndi.distance_transform_edt(miss, return_distances=False, return_indices=True)
    return out[tuple(idx)]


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
    gs = np.bincount(flat[g], weights=z[g], minlength=size).reshape(ny, nx)
    gn = np.bincount(flat[g], minlength=size).reshape(ny, nx).astype(float)
    if not (gn > 0).any():
        return None
    ground = _smooth_fill(np.where(gn > 0, gs / np.maximum(gn, 1), 0.0), gn > 0)
    above = (cls != 2) & (cls != 7)
    surf = np.full(size, -np.inf)
    np.maximum.at(surf, flat[above], z[above])
    surf = surf.reshape(ny, nx)
    cnt = np.bincount(flat[above], minlength=size).reshape(ny, nx)
    multi = np.bincount(flat[above & (nr > 1)], minlength=size).reshape(ny, nx)
    bld = np.bincount(flat[cls == 6], minlength=size).reshape(ny, nx)
    veg = np.bincount(flat[(cls >= 3) & (cls <= 5)], minlength=size).reshape(ny, nx)
    return ground, surf, cnt, multi, bld, veg


def planar_share(z, tol=0.15, win=7):
    """Share of each cell's win x win neighbourhood lying on a local plane (3 x 3 plane fit
    residual under tol metres). Roofs are made of planes; tree crowns are not."""
    def f(a):
        return ndi.uniform_filter(a, 3)
    x = np.broadcast_to(np.arange(z.shape[1], dtype=float)[None, :], z.shape)
    y = np.broadcast_to(np.arange(z.shape[0], dtype=float)[:, None], z.shape)
    mz, mx, my = f(z), f(x), f(y)
    vx, vy = f(x * x) - mx * mx, f(y * y) - my * my
    cxz, cyz = f(x * z) - mx * mz, f(y * z) - my * mz
    res = f(z * z) - mz * mz - cxz ** 2 / np.maximum(vx, 1e-9) - cyz ** 2 / np.maximum(vy, 1e-9)
    return ndi.uniform_filter((np.sqrt(np.maximum(res, 0.0)) < tol).astype(float), win)


def _classify(ground, surf, cnt, multi, bld, veg, raster=False, known=None):
    """(building mask, height above ground, vegetation height grid) for a tile. raster: a
    surface height grid with no echo information. known: mask of mapped building footprints
    (never trees)."""
    hag = np.where(np.isfinite(surf), surf - ground, 0.0)
    hag = np.where(hag > 0, hag, 0.0)
    # fill single empty cells (sparse points) so roofs and crowns are continuous
    filled = np.where(cnt > 0, hag, ndi.maximum_filter(hag, size=3))
    labelled = bld.sum() > 50
    planar = None
    if raster:
        # only the shape of the surface to go on: roofs are planes, crowns are not (checked
        # against mapped buildings in FR / NL / CH / England: per-cell AUC 0.87-0.95). Good
        # enough to keep trees off roofs, not to vouch for a new building (see below).
        planar = planar_share(filled)
        seed = ndi.binary_opening((filled > 2.5) & (planar > 0.6), np.ones((3, 3)))
        loose = (filled > 2.0) & (planar > 0.25)
        bmask = ndi.binary_propagation(seed, mask=loose)
        bmask = ndi.binary_fill_holes(ndi.binary_closing(bmask, np.ones((3, 3))))
        bmask |= ndi.binary_dilation(bmask) & (filled > 2.0)
    elif labelled:  # the survey labelled buildings: use its labels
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
    near_b = ndi.binary_dilation(bmask | known if known is not None else bmask, iterations=2)
    vegh = np.where((filled > 2.0) & ~near_b, filled, 0.0)
    if labelled and veg.sum() > 50:
        vegh = np.where(ndi.maximum_filter(veg, size=3) > 0, vegh, 0.0)
    if planar is not None:  # unmapped flat roofs are not trees either
        vegh = np.where(ndi.uniform_filter(planar, 5) < 0.45, vegh, 0.0)
    return bmask, filled, vegh, planar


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
        rect = poly.area / max(mrr.area, 1e-6) if mrr.geom_type == "Polygon" else 0.0
        if rect >= 0.72:
            poly = mrr  # a compact blob is a rectangular building: square it up
        hv = hag[sl][sub]
        if poly.area < 20 or poly.area / max(poly.convex_hull.area, 1) < 0.5 or np.percentile(hv, 90) < 2.5:
            continue
        top, low = float(np.percentile(hv, 95)), float(np.percentile(hv, 25))
        roof = top - low if top - low > 1.2 else 0.0
        out.append((poly, top, roof))
    return out


def _raster_grids(surf, ground):
    """_grids' outputs from a surface / terrain height grid pair (no echo information)."""
    have = np.isfinite(ground)
    if have.sum() < 0.02 * have.size:
        return None
    # terrain models leave holes under buildings and water: fill them smoothly
    ground = _smooth_fill(np.where(have, ground, 0.0).astype(float), have, sigma=0.7)
    ok = np.isfinite(surf)
    s = np.where(ok, surf, -np.inf)
    zeros = np.zeros(surf.shape, np.int64)
    return ground, s, ok.astype(np.int64), zeros, zeros, zeros


class GridCache:
    """Processed tile grids kept on disk for the length of one build, so the ground pass and
    the buildings / trees pass don't both read and grid the same laser data (the second pass
    took as long as the first). Absent tiles are remembered too."""

    def __init__(self, folder):
        from pathlib import Path
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, name, x0, y0):
        import hashlib
        return self.dir / (hashlib.sha1(f"{name}|{x0:.1f}|{y0:.1f}".encode()).hexdigest()[:20] + ".npz")

    def get(self, name, x0, y0):
        p = self._path(name, x0, y0)
        if not p.exists():
            return False, None
        z = np.load(p)
        if "none" in z.files:
            return True, None
        g = (z["ground"].astype(float), z["surf"].astype(float), z["cnt"].astype(np.int64), z["multi"].astype(np.int64),
             z["bld"].astype(np.int64), z["veg"].astype(np.int64))
        return True, (g, float(z["share"]), bool(z["raster"]), z["have"])

    def put(self, name, x0, y0, got):
        p = self._path(name, x0, y0)
        if got is None:
            np.savez(p, none=np.zeros(1))
            return
        g, share, raster, have = got
        u16 = lambda a: np.clip(a, 0, 65535).astype(np.uint16)  # noqa: E731
        np.savez(p, ground=g[0].astype(np.float32), surf=g[1].astype(np.float32), cnt=u16(g[2]), multi=u16(g[3]),
                 bld=u16(g[4]), veg=u16(g[5]), share=share, raster=raster, have=have)

    def clear(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)


def _cached_tile_grids(cache, provider, area_ll, proj, x0, y0, nx, ny):
    if cache is not None:
        hit, got = cache.get(provider.name, x0, y0)
        if hit:
            return got
    got = _tile_grids(provider, area_ll, proj, x0, y0, nx, ny)
    if cache is not None:
        cache.put(provider.name, x0, y0, got)
    return got


def _tile_grids(provider, area_ll, proj, x0, y0, nx, ny):
    """(grids for _classify, share of the tile with data, raster?, mask of cells with data)
    from one provider, or None."""
    if hasattr(provider, "grids"):  # surface / terrain rasters
        yy, xx = np.mgrid[0:ny, 0:nx]
        g = provider.grids(x0 + (xx + 0.5) * CELL, y0 + (yy + 0.5) * CELL, proj)
        if g is None:
            return None
        have = np.isfinite(g[0]) | np.isfinite(g[1])
        out = _raster_grids(*g)
        return (out, float(np.isfinite(g[0]).mean()), True, have) if out is not None else None
    xyz, cls, nr = provider.points(area_ll)
    if len(xyz) < 100:
        return None
    e, n = merc_to_enu(xyz[:, 0], xyz[:, 1], proj)
    g = _grids(np.column_stack([e, n]), xyz[:, 2], cls, nr, x0, y0, nx, ny)
    if g is None:
        return None
    ix = np.floor((e - x0) / CELL).astype(np.int64)
    iy = np.floor((n - y0) / CELL).astype(np.int64)
    ok = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
    cnt = np.bincount(iy[ok] * nx + ix[ok], minlength=nx * ny).reshape(ny, nx)
    hit = ndi.maximum_filter((cnt > 0).astype(np.uint8), size=7) > 0  # cells near any return
    return g, float(hit.mean()), False, hit


def _measure_footprints(footprints, idx, hag, x0, y0, out):
    """Measured (height, roof height) of mapped footprints idx from the height grid."""
    ny, nx = hag.shape
    for i in idx:
        poly = footprints[i]
        inner = poly.buffer(-0.6)  # off the walls: eaves overhang and resampling blur
        if inner.is_empty or inner.area < 4:
            inner = poly
        a, b, c, d = inner.bounds
        c0, c1 = max(int((a - x0) / CELL), 0), min(int(np.ceil((c - x0) / CELL)), nx)
        r0, r1 = max(int((b - y0) / CELL), 0), min(int(np.ceil((d - y0) / CELL)), ny)
        if c1 <= c0 or r1 <= r0:
            continue
        yy, xx = np.mgrid[r0:r1, c0:c1]
        inside = shapely.contains_xy(inner, x0 + (xx + 0.5) * CELL, y0 + (yy + 0.5) * CELL)
        hv = hag[r0:r1, c0:c1][inside]
        if len(hv) < 4 or np.percentile(hv, 90) < 2.0:
            continue  # demolished, or a carport / shelter the survey sees through
        # inside a known footprint the low cells are the eaves (not ground, as in a blob)
        top, low = float(np.percentile(hv, 95)), float(np.percentile(hv, 10))
        roof = min(top - low, 0.5 * top) if top - low > 1.0 else 0.0
        out[i] = (top, roof)


def tiles_over(domain):
    """Tile origins (x, y) covering domain, snapped to multiples of TILE so every pass (ground,
    buildings and trees) asks the providers for the same windows and shares their caches."""
    minx, miny, maxx, maxy = domain.bounds
    xs = np.arange(np.floor(minx / TILE) * TILE, maxx, TILE)
    ys = np.arange(np.floor(miny / TILE) * TILE, maxy, TILE)
    return [(float(x), float(y)) for y in ys for x in xs if domain.intersects(shapely.box(x, y, x + TILE, y + TILE))]


GROUND_CELL = 2.0  # m: stored laser ground (the terrain mesh is >= 2.5 m apart)
FEATHER = 30.0  # m over which laser ground fades into the coarse elevation at coverage edges


class LidarHeightmap:
    """A heightmap that answers with laser-measured bare ground wherever a survey covers the
    point and with the coarse worldwide elevation elsewhere, faded over FEATHER metres where
    coverage ends. Each survey's vertical datum is matched to the coarse data by its median
    difference, so heights stay continuous across coverage edges and between countries."""

    def __init__(self, base, proj, tiles, used=None, errors=None):
        self.base, self.proj, self.tiles = base, proj, tiles  # {(tx, ty): (ground, weight)}
        self.mosaic = getattr(base, "mosaic", None)
        self.used = used or {}
        self.errors = errors or []  # providers that failed (reported as build warnings)
        self.failed = [e.split(": ", 1)[0] for e in self.errors]  # their names

    def lidar_fraction(self, lon, lat):
        e, n = self.proj.fwd(np.asarray(lon, float), np.asarray(lat, float))
        return self._sample(np.atleast_1d(e), np.atleast_1d(n))[1]

    def _sample(self, e, n):
        g = np.zeros(len(e))
        w = np.zeros(len(e))
        if not len(e):
            return g, w
        tx = np.floor(e / TILE) * TILE
        ty = np.floor(n / TILE) * TILE
        # group the points by tile once (not one full pass per tile)
        keys, inv = np.unique(np.column_stack([tx, ty]), axis=0, return_inverse=True)
        inv = inv.ravel()
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(len(keys) + 1))
        for j, (kx, ky) in enumerate(keys):
            t = self.tiles.get((float(kx), float(ky)))
            if t is None:
                continue
            ground, weight = t
            m = order[bounds[j]:bounds[j + 1]]
            x0, y0 = kx - MARGIN, ky - MARGIN
            cols = (e[m] - x0) / GROUND_CELL - 0.5
            rows = (n[m] - y0) / GROUND_CELL - 0.5
            g[m] = ndi.map_coordinates(ground, [rows, cols], order=1, mode="nearest")
            w[m] = ndi.map_coordinates(weight, [rows, cols], order=1, mode="nearest")
        return g, np.clip(w, 0.0, 1.0)

    def sample(self, lon, lat):
        lon = np.asarray(lon, float)
        lat = np.asarray(lat, float)
        h = np.asarray(self.base.sample(lon, lat), float)
        if not self.tiles:
            return h
        e, n = self.proj.fwd(lon.ravel(), lat.ravel())
        g, w = self._sample(np.asarray(e), np.asarray(n))
        return (h.ravel() * (1 - w) + g * w).reshape(h.shape)


def lidar_ground(providers, domain, proj, base, progress=None, min_share=0.5, grid_cache=None):
    """LidarHeightmap over domain: laser bare ground from the first provider with data in each
    tile, datum-matched to `base` (the coarse heightmap) and feathered at coverage edges."""
    if not isinstance(providers, (list, tuple)):
        providers = [providers]
    tiles = tiles_over(domain)
    got, fails, diffs, errs = {}, {}, {}, {}
    nx = ny = int((TILE + 2 * MARGIN) / CELL)
    for k, (tx, ty) in enumerate(tiles):
        x0, y0 = tx - MARGIN, ty - MARGIN
        ring = np.array([[x0, y0], [x0 + nx * CELL, y0], [x0 + nx * CELL, y0 + ny * CELL], [x0, y0 + ny * CELL]])
        area_ll = shapely.Polygon(np.column_stack(proj.inv(ring[:, 0], ring[:, 1])))
        for prov in providers:
            if fails.get(prov.name, 0) >= 2:
                continue
            try:
                if not prov.covers(area_ll):
                    continue
                r = _cached_tile_grids(grid_cache, prov, area_ll, proj, x0, y0, nx, ny)
            except (IOError, OSError) as ex:
                fails[prov.name] = fails.get(prov.name, 0) + 1
                errs.setdefault(prov.name, str(ex))
                continue
            if r is not None and r[1] >= min_share:
                valid = ndi.maximum_filter(r[3].astype(np.uint8), size=7) > 0
                got[(tx, ty)] = (prov.name, r[0][0].astype(np.float32), valid)
                break
        if progress:
            progress((k + 1) / len(tiles))
    errors = [f"{n}: {e}" for n, e in errs.items()]
    if not got:
        return LidarHeightmap(base, proj, {}, errors=errors)
    # datum: median of (coarse - laser) per provider over a sample of valid cells
    rng = np.random.default_rng(0)
    for (tx, ty), (name, ground, valid) in got.items():
        rr, cc = np.nonzero(valid[::8, ::8])
        if not len(rr):
            continue
        pick = rng.choice(len(rr), min(400, len(rr)), replace=False)
        rr, cc = rr[pick] * 8, cc[pick] * 8
        lon, lat = proj.inv(tx - MARGIN + (cc + 0.5) * CELL, ty - MARGIN + (rr + 0.5) * CELL)
        diffs.setdefault(name, []).append(np.asarray(base.sample(lon, lat)) - ground[rr, cc])
    offset = {n: float(np.median(np.concatenate(d))) for n, d in diffs.items()}
    out, used = {}, {}
    step = int(round(GROUND_CELL / CELL))
    for (tx, ty), (name, ground, valid) in got.items():
        # cells in margins over tiles without laser data don't count: fade inside this tile
        x0, y0 = tx - MARGIN, ty - MARGIN
        ok = valid.copy()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (dx or dy) and (tx + dx * TILE, ty + dy * TILE) not in got:
                    c0 = int(max(0, (tx + dx * TILE - x0) / CELL)); c1 = int(min(nx, (tx + (dx + 1) * TILE - x0) / CELL))
                    r0 = int(max(0, (ty + dy * TILE - y0) / CELL)); r1 = int(min(ny, (ty + (dy + 1) * TILE - y0) / CELL))
                    if c1 > c0 and r1 > r0:
                        ok[r0:r1, c0:c1] = False
        dist = ndi.distance_transform_edt(ok) * CELL
        weight = np.clip((dist - 2.0) / FEATHER, 0.0, 1.0)
        g = ground + offset.get(name, 0.0)
        # block mean to GROUND_CELL (cell centres line up with GROUND_CELL / 2 offsets)
        g2 = g[: ny - ny % step, : nx - nx % step].reshape(ny // step, step, nx // step, step).mean((1, 3))
        w2 = weight[: ny - ny % step, : nx - nx % step].reshape(ny // step, step, nx // step, step).mean((1, 3))
        out[(tx, ty)] = (g2.astype(np.float32), w2.astype(np.float32))
        used[name] = used.get(name, 0) + 1
    return LidarHeightmap(base, proj, out, used, errors=errors)


def lidar_buildings_and_trees(providers, domain, proj, progress=None, min_share=0.5, footprints=None,
                              measured=None, grid_cache=None):
    """Buildings [(poly ENU, height, roof height)], trees (P, H, W), the part of domain that was
    measured (ENU polygon) and {provider name: tiles} from LiDAR / height grids over domain.
    Each tile uses the first provider whose data covers at least min_share of it.
    footprints: mapped building polygons (ENU); their cells are never trees, and when
    `measured` (a dict) is given it receives {index: (height, roof height)} for each one."""
    if not isinstance(providers, (list, tuple)):
        providers = [providers]
    footprints = footprints or []
    ftree = shapely.STRtree(footprints) if footprints else None
    tiles = tiles_over(domain)
    buildings, tp, th, tw, cores, used = [], [], [], [], [], {}
    errors, fails = [], {}
    for k, (tx, ty) in enumerate(tiles):
        core = shapely.box(tx, ty, tx + TILE, ty + TILE).intersection(domain)
        x0, y0 = tx - MARGIN, ty - MARGIN
        nx = ny = int((TILE + 2 * MARGIN) / CELL)
        ring = np.array([[x0, y0], [x0 + nx * CELL, y0], [x0 + nx * CELL, y0 + ny * CELL], [x0, y0 + ny * CELL]])
        area_ll = shapely.Polygon(np.column_stack(proj.inv(ring[:, 0], ring[:, 1])))
        g = None
        for prov in providers:
            if fails.get(prov.name, 0) >= 2:
                continue  # down: stop asking it for the rest of this build
            try:
                if not prov.covers(area_ll):
                    continue
                got = _cached_tile_grids(grid_cache, prov, area_ll, proj, x0, y0, nx, ny)
            except (IOError, OSError) as ex:  # one service down: try the next, keep going
                errors.append(str(ex))
                fails[prov.name] = fails.get(prov.name, 0) + 1
                continue
            if got is not None and got[1] >= min_share:
                g, raster = got[0], got[2]
                used[prov.name] = used.get(prov.name, 0) + 1
                break
        if progress:
            progress((k + 1) / len(tiles))
        if g is None:
            continue
        cores.append(core)
        known, mine = None, []
        if ftree is not None:
            win = shapely.box(x0, y0, x0 + nx * CELL, y0 + ny * CELL)
            near = [int(i) for i in ftree.query(win)]
            if near:
                from rasterio.features import rasterize
                from affine import Affine
                known = rasterize([(footprints[i], 1) for i in near], out_shape=(ny, nx),
                                  transform=Affine(CELL, 0, x0, 0, CELL, y0)).astype(bool)
                mine = [i for i in near if core.contains(footprints[i].representative_point())]
        bmask, hag, vegh, planar = _classify(*g, raster=raster, known=known)
        if measured is not None and mine:
            _measure_footprints(footprints, mine, hag, x0, y0, measured)
        if not raster:
            # height grids alone can't tell a dense crown from a small roof reliably (tested
            # in FR / CA / England), so there they only measure mapped buildings; Overture's
            # ML footprints fill map gaps. Point clouds (echo counts) add unmapped buildings.
            buildings += _buildings_from_mask(bmask, hag, x0, y0, core)
        r, c, h, w = tree_peaks(vegh, CELL)
        if len(r):
            P = np.column_stack([x0 + (c + 0.5) * CELL, y0 + (r + 0.5) * CELL])
            keep = shapely.contains_xy(core, P[:, 0], P[:, 1])
            tp.append(P[keep]); th.append(h[keep]); tw.append(w[keep])
    if not cores and errors:
        raise IOError(errors[0])
    covered = shapely.unary_union(cores) if cores else shapely.Polygon()
    if tp:
        return buildings, (np.vstack(tp), np.concatenate(th), np.concatenate(tw)), covered, used
    return buildings, (np.zeros((0, 2)), np.zeros(0), np.zeros(0)), covered, used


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
