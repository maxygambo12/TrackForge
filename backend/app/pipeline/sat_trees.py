"""Trees where the satellite photo clearly shows tree canopy (high precision, not recall).

OpenStreetMap maps few individual trees and often no woods at all in residential areas, so
the photo is the best evidence there is. A pixel only counts as canopy when it is unmistakable:

* summer foliage: clearly green, darker than lawn, and rough (leaves; mown grass is smooth)
* autumn foliage: a strong, saturated warm colour (orange / yellow / red) and very rough

Leaf-off (winter) imagery shows bare woods as brown texture that can't be told from fields or
marsh with confidence, so it is left alone. Small specks are dropped and trees are only
placed in the interior of canopy patches (2 m in from the edge), about one per crown.

Thresholds were calibrated on Mapbox imagery at ~0.9 m/pixel: lawns measured roughness 2-4,
canopy 7-15 (see tests/test_sat_trees.py for the synthetic cases).
"""
from __future__ import annotations

import numpy as np
import shapely
from scipy import ndimage as ndi

ZOOM = 16  # 512 px tiles: ~0.7-1.2 m per pixel at mid latitudes
CHUNK = 6  # tiles per mosaic side (3072 px)
SPACING = 6.0  # m between trees in a canopy (about one crown)


def canopy_mask(rgb: np.ndarray, min_px: int = 40, edge_px: int = 2):
    """(canopy, core) boolean masks for an (H, W, 3) uint8/float image. core = canopy at least
    edge_px pixels in from its edge: where a tree certainly stands."""
    img = np.asarray(rgb, float)[..., :3]
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    br = img.mean(-1)
    m1 = ndi.uniform_filter(br, 5)
    std = np.sqrt(np.maximum(ndi.uniform_filter(br * br, 5) - m1 * m1, 0))
    f = lambda a: ndi.uniform_filter(a, 5)  # noqa: E731
    mx = img.max(-1)
    sat = (mx - img.min(-1)) / np.maximum(mx, 1)
    green = (f(2 * G - R - B) > 25) & (f(br) < 70) & (std > 7)
    autumn = (f(R - B) > 55) & (f(sat) > 0.4) & (f(br) > 45) & (f(br) < 190) & (std > 10) & (f(R) >= 0.8 * f(G))
    can = green | autumn
    can = ndi.binary_closing(ndi.binary_opening(can, np.ones((3, 3))), np.ones((3, 3)))
    lab, n = ndi.label(can)
    if n:
        sizes = ndi.sum(can, lab, range(1, n + 1))
        can = np.isin(lab, np.nonzero(sizes >= min_px)[0] + 1)
    core = ndi.binary_erosion(can, np.ones((2 * edge_px + 1, 2 * edge_px + 1)))
    return can, core


def satellite_trees(domain, proj, exclude, url_for, cache_dir, ext="jpg", tile_size=512, zoom=ZOOM,
                    spacing=SPACING, seed=21, progress=None):
    """Tree positions (N, 2) ENU and kinds (0 = in a big canopy, 1 = garden-size patch) where
    the photo shows canopy inside `domain` (ENU polygon), outside `exclude` (ENU geometry)."""
    from ..services.tiles import build_mosaic, tile_bounds, tile_range

    rng = np.random.default_rng(seed)
    dom_ll = shapely.Polygon(proj.inv_pts(np.asarray(domain.buffer(10).convex_hull.exterior.coords)))
    w, s, e, n = dom_ll.bounds
    tx0, ty0, tx1, ty1 = tile_range((w, s, e, n), zoom, tile_size)
    chunks = [(cx, cy) for cy in range(ty0, ty1 + 1, CHUNK) for cx in range(tx0, tx1 + 1, CHUNK)]
    pts_out, kind_out = [], []
    for k, (cx, cy) in enumerate(chunks):
        tiles = [(x, y) for y in range(cy, min(cy + CHUNK, ty1 + 1)) for x in range(cx, min(cx + CHUNK, tx1 + 1))
                 if dom_ll.intersects(shapely.box(*tile_bounds(zoom, x, y)))]
        if not tiles:
            continue
        need = set(tiles)
        ws, ss, es, ns = zip(*(tile_bounds(zoom, x, y) for x, y in tiles))
        bb = (min(ws) + 1e-9, min(ss) + 1e-9, max(es) - 1e-9, max(ns) - 1e-9)
        mos = build_mosaic(bb, zoom, url_for, cache_dir, ext, tile_size=tile_size, fill=(0, 0, 0), workers=4,
                           tile_filter=lambda z, x, y: (x, y) in need)
        can, core = canopy_mask(mos.image)
        if not core.any():
            continue
        lab, nlab = ndi.label(can)
        big = np.zeros(nlab + 1, bool)
        if nlab:
            # a patch over ~600 m2 (at ~0.9 m/px) is woodland, smaller ones are garden trees
            big[1:] = ndi.sum(can, lab, range(1, nlab + 1)) > 750
        # candidate grid (jittered) over this chunk, in ENU
        cw = shapely.Polygon(proj.fwd_pts(np.array([[bb[0], bb[1]], [bb[2], bb[1]], [bb[2], bb[3]], [bb[0], bb[3]]])))
        x0, y0, x1, y1 = cw.bounds
        gx, gy = np.meshgrid(np.arange(x0, x1, spacing), np.arange(y0, y1, spacing))
        P = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(-0.3, 0.3, (gx.size, 2)) * spacing
        P = P[shapely.contains_xy(domain, P[:, 0], P[:, 1])] if len(P) else P
        if not len(P):
            continue
        lon, lat = proj.inv(P[:, 0], P[:, 1])
        px, py = mos.pixel_of(lon, lat)
        xi, yi = np.floor(px).astype(int), np.floor(py).astype(int)
        H, W = core.shape
        inside = (xi >= 0) & (yi >= 0) & (xi < W) & (yi < H)
        hit = np.zeros(len(P), bool)
        hit[inside] = core[yi[inside], xi[inside]]
        P = P[hit]
        if exclude is not None and len(P):
            P = P[~shapely.contains_xy(exclude, P[:, 0], P[:, 1])]
        if len(P):
            lon, lat = proj.inv(P[:, 0], P[:, 1])
            px, py = mos.pixel_of(lon, lat)
            lb = lab[np.clip(np.floor(py).astype(int), 0, H - 1), np.clip(np.floor(px).astype(int), 0, W - 1)]
            pts_out.append(P)
            kind_out.append(np.where(big[lb], 0, 1))
        if progress:
            progress((k + 1) / len(chunks))
    if not pts_out:
        return np.zeros((0, 2)), np.zeros(0, int)
    return np.vstack(pts_out), np.concatenate(kind_out)
