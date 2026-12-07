"""Mesh generation in ENU (x east, y north, z up)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import Delaunay, cKDTree
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from .meshutil import MeshBuilder, cumlen, fix_folds, resample, strip_indices, tangents
from .network import SHOULDER, SHOULDER_DROP, Network, RoadLine  # noqa: F401
from .textures import ROAD_TEX_LENGTH_M

BLEND = 20.0  # m over which terrain eases back to natural ground
UNDER = 0.40  # terrain sits this far below the road surface
PAD_CELL = 0.75  # junction pad points cover their 1 m grid cell
PAD_UNDER = 0.08  # terrain sits this far under a junction pad


# ------------------------------------------------------------------ terrain height

class TerrainModel:
    """Natural DEM height, flattened under roads and blended out to the sides."""

    def __init__(self, natural_fn, samples: np.ndarray):
        self.natural_fn = natural_fn
        if samples.shape[1] > 5:
            kind = samples[:, 5]
            caps = samples[kind == 1]  # bridge decks: terrain only has to stay below them
            samples = samples[(kind == 0) | (kind == 3)]  # tunnels don't touch the terrain at all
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
            pad = (s[..., 5] == 3) if s.shape[-1] > 5 else np.zeros(hr.shape, bool)
            # junction pad points (1 m grid): no shoulders; terrain just under the pad, blending
            # out from its edge (a trough round the pad would leave its edge standing proud)
            edge = np.where(pad, PAD_CELL, hw + SHOULDER)
            t = np.clip((d - (hw - 0.5)) / (SHOULDER + 0.5), 0, 1)
            under = np.where(pad, hr - PAD_UNDER, hr - UNDER + (UNDER - 0.06) * t)
            covered = valid & (d <= np.where(pad, PAD_CELL, edge + 0.3))  # samples are 1 m apart
            gap = np.maximum(d - edge, 0.0)
            if s.shape[-1] > 7:  # past a road's square end: not under it; blend out from the end
                beyond = ((xy[sl, None, :] - s[..., :2]) * s[..., 6:8]).sum(-1)
                past = valid & (beyond > 0.05)
                covered &= ~past
                gap = np.where(past, beyond, gap)
            any_cov = covered.any(1)
            h_under = np.where(covered, under, np.inf).min(1)
            # per road, keep only its nearest sample (rows are sorted by distance)
            same = rid[:, :, None] == rid[:, None, :]
            first = ~np.any(np.tril(same, -1), axis=2) & valid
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


def build_road_surfaces(net: Network):
    """Road, shoulder and junction-pad meshes that join without lips or steps.

    1. ribbons, with shoulder outer edges tucked under other roads they overlap;
    2. junction pads fitted just under those finished meshes;
    3. ribbons again, with the ends that meet a junction or the main road tucked under the
       pad / road there (ends lie inside pads, not on their rims, so step 2 stays valid).
    Returns (roads, shoulder, junction): roads is a dict lane key -> MeshBuilder (one per
    marking style, see RoadLine.lane_keys); the others are MeshBuilders.
    """
    from .network import junction_pads

    road, sh, jn = {}, MeshBuilder(), MeshBuilder()
    cache: dict = {}  # shoulder tucks from pass 1, reused in pass 3
    build_roads(net, road, sh, cache=cache)
    if not net.junctions:
        return road, sh, jn
    pads = junction_pads(net, top_fn=MeshTop(*road.values(), sh))
    C = np.array([p[0] for p in pads])
    CH = np.array([p[1] for p in pads])
    RIM = np.array([p[3] for p in pads])  # (P, segs) rim heights
    RAD = np.array([np.linalg.norm(p[2][0] - p[0]) for p in pads])
    segs = RIM.shape[1]
    ptree = cKDTree(C)

    def pads_top(pts, ref_h, frac=1.0, k=6, tol=1.5):
        """Highest pad surface at points within frac x radius of a pad centre and within tol m
        of ref_h (not a pad on another level); -inf elsewhere."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        ref_h = np.broadcast_to(np.asarray(ref_h, float), (len(pts),))
        out = np.full(len(pts), -np.inf)
        if not len(pts):
            return out
        k = min(k, len(C))
        dist, idx = ptree.query(pts, k=k, distance_upper_bound=float(RAD.max()))
        dist, idx = dist.reshape(len(pts), k), idx.reshape(len(pts), k)
        for col in range(k):
            ok = np.isfinite(dist[:, col])
            if not ok.any():
                continue
            j = idx[ok, col]
            d = pts[ok] - C[j]
            r = np.linalg.norm(d, axis=1)
            inside = r < frac * RAD[j]
            a = (np.arctan2(d[:, 1], d[:, 0]) % (2 * math.pi)) / (2 * math.pi) * segs
            i0 = np.floor(a).astype(int) % segs
            f = a - np.floor(a)
            edge = RIM[j, i0] * (1 - f) + RIM[j, (i0 + 1) % segs] * f
            t = np.clip(r / RAD[j], 0, 1)
            z = CH[j] * (1 - t) + edge * t
            z = np.where(inside & (np.abs(z - ref_h[ok]) < tol), z, -np.inf)
            sub = out[ok]
            out[ok] = np.maximum(sub, z)
        return out

    road, sh = {}, MeshBuilder()
    build_roads(net, road, sh, pads_top=pads_top, cache=cache)
    build_junctions(net, jn)
    return road, sh, jn


def build_roads(net: Network, road: MeshBuilder, shoulder: MeshBuilder, pads_top=None, gap: float = 0.005,
                cache: dict | None = None):
    """Every road ribbon, with shoulder outer edges tucked under other roads they overlap.

    pads_top(pts) -> pad surface height (-inf off pads): when given, ribbon ends that meet a
    junction or the main road are also tucked under the pad / other road there.
    """
    from .network import road_ranks, road_surface

    surf = road_surface(net) if len(net.lines) > 1 else None
    ranks = road_ranks(net)
    if surf is not None:  # finer sections where roads meet, so tucked edges follow closely
        ends = np.array([p for ln in net.lines if not ln.closed for p in (ln.xy[0], ln.xy[-1])])
        etree = cKDTree(ends) if len(ends) else None
    for li, ln in enumerate(net.lines):
        if surf is not None and etree is not None:
            ln = densify_near(ln, etree)
        tuck = None
        if surf is not None:
            def tuck(pts, z, li=li):  # under other roads (cached per edge), and the pads' inner part
                key = (li, round(float(pts[0, 0]), 3), round(float(pts[0, 1]), 3), len(pts))
                if cache is not None and key in cache:
                    z = cache[key]
                else:
                    z = surf.tuck_edge(pts, z, li)
                    if cache is not None:
                        cache[key] = z
                if pads_top is not None:
                    p = pads_top(pts, z, frac=0.8)
                    z = np.where(np.isfinite(p) & (z > p - gap), p - gap, z)
                return z
        end_tuck = None
        if surf is not None and pads_top is not None and not ln.closed:
            def end_tuck(pts, z, li=li):
                other = np.fmax(surf.top(pts, z, exclude=li), pads_top(pts, z))
                return np.where(np.isfinite(other) & (z > other - gap), other - gap, z)
        merge = None
        if surf is not None:
            def merge(xy, T, le, re, h, li=li):
                return _merge_trim(surf, ranks, li, xy, T, le, re, h)
        joined = tuple(k is not None and not str(k).startswith("free") for k in ln.ends)
        build_road(ln, road, shoulder, tuck=tuck, end_tuck=end_tuck, joined=joined, merge=merge)


def _merge_trim(surf, ranks, li, xy, T, le, re, h, n_probe: int = 11):
    """Where this road runs alongside a more important one (slip road merging into a
    motorway), how far each side of the ribbon may reach before it would lie on the other
    road's lanes: (t_left, t_right) as fractions of the half width, and the other road's
    surface height where it is trimmed (NaN elsewhere) so the two meet without a step."""
    n = len(xy)
    t_side, z_side = [np.ones(n), np.ones(n)], [np.full(n, np.nan), np.full(n, np.nan)]
    fr = np.linspace(0.0, 1.0, n_probe)
    for side, edge in enumerate((le, re)):
        cand = np.nonzero(surf.near_others(li, edge, extra=0.5))[0]
        if not len(cand):
            continue
        P = xy[cand, None, :] + (edge[cand] - xy[cand])[:, None, :] * fr[None, :, None]
        tang = np.repeat(T[cand], n_probe, axis=0)
        zc = surf.merge_cover(P.reshape(-1, 2), np.repeat(h[cand], n_probe), tang, li, ranks).reshape(len(cand), n_probe)
        cov = np.isfinite(zc)
        hit = cov.any(1)
        if not hit.any():
            continue
        first = np.argmax(cov, axis=1)
        rows = cand[hit]
        t_side[side][rows] = fr[first[hit]]
        z_side[side][rows] = zc[np.nonzero(hit)[0], first[hit]]
    return t_side[0], t_side[1], z_side[0], z_side[1]


JOIN_ZONE = 20.0  # m around road ends (junctions, joins) built with finer sections
JOIN_STEP = 1.0  # m section length there


def densify_near(ln: RoadLine, etree, zone: float = JOIN_ZONE, step: float = JOIN_STEP) -> RoadLine:
    """Copy of ln with sections every `step` m wherever it is within `zone` m of a road end."""
    import dataclasses

    xy = np.vstack([ln.xy, ln.xy[:1]]) if ln.closed else ln.xy
    s = ln.s[: len(xy)]
    near = etree.query(xy)[0] < zone
    if not near.any():
        return ln
    fine = [s]
    for a, b in _runs(near):
        lo, hi = s[max(a - 1, 0)], s[min(b, len(s) - 1)]
        fine.append(np.arange(lo, hi, step))
    t = np.unique(np.concatenate(fine))
    if ln.closed:
        t = t[t < ln.length - 1e-6]
    else:
        t = t[t <= ln.length + 1e-9]
    h = np.concatenate([ln.h, ln.h[:1]]) if ln.closed else ln.h
    hw = np.concatenate([ln.hw, ln.hw[:1]]) if ln.closed else ln.hw
    new_xy = np.column_stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])])
    seg = np.searchsorted(s, t, side="right") - 1  # per new point: the original section it is in

    def carry(a, dtype):  # per-point labels: take the section's value
        if a is None:
            return None
        ac = np.concatenate([a, a[:1]]) if ln.closed else a
        return ac[np.clip(seg, 0, len(ac) - 1)].astype(dtype)

    return dataclasses.replace(ln, xy=new_xy, h=np.interp(t, s, h), hw=np.interp(t, s, hw),
                               struct=carry(ln.struct, np.int8), lanes=carry(ln.lanes, int),
                               oneway=carry(ln.oneway, bool), speed=carry(ln.speed, float),
                               unpaved=carry(ln.unpaved, bool), h_dem=None)


def build_road(ln: RoadLine, road, shoulder: MeshBuilder, tuck=None, end_tuck=None,
               joined=(False, False), merge=None):
    """road: one MeshBuilder, or a dict lane key -> MeshBuilder (see RoadLine.lane_keys) to
    split the surface where the number of lanes changes (each key has its own markings).
    tuck(pts, z) -> z: optional lowering of the shoulders' free outer edges.
    end_tuck(pts, z) -> z: optional lowering of the end cross-sections flagged in `joined`.
    merge(xy, T, le, re, h) -> (t_left, t_right, z_left, z_right): trims a side of the ribbon
    where it runs onto a more important road's lanes (see _merge_trim)."""
    xy, h, hw, T, s, le, re, lo, ro = road_edges(ln)
    n = len(xy)
    tl = tr = np.ones(n)
    zl = zr = np.full(n, np.nan)
    if merge is not None:
        tl, tr, zl, zr = merge(xy, T, le, re, h)
        le = xy + (le - xy) * tl[:, None]
        re = xy + (re - xy) * tr[:, None]
        lo = np.where((tl < 1)[:, None], le, lo)  # no shoulder on a trimmed side
        ro = np.where((tr < 1)[:, None], re, ro)
    ends = [r for r, j in ((0, joined[0]), (n - 1, joined[1])) if j] if end_tuck is not None else []
    v = s / ROAD_TEX_LENGTH_M
    # lanes: columns [left, right]
    pos = np.empty((n, 2, 3))
    pos[:, 0, :2], pos[:, 1, :2] = le, re
    pos[:, :, 2] = h[:, None]
    pos[:, 0, 2] = np.where(np.isfinite(zl), zl, pos[:, 0, 2])  # trimmed edge: on the other road
    pos[:, 1, 2] = np.where(np.isfinite(zr), zr, pos[:, 1, 2])
    for r in ends:
        pos[r, :, 2] = end_tuck(pos[r, :, :2], pos[r, :, 2])
    uv = np.empty((n, 2, 2))
    uv[:, 0, 0], uv[:, 1, 0] = 0.5 - 0.5 * tl, 0.5 + 0.5 * tr  # trimmed: its edge line is cut off
    uv[:, :, 1] = v[:, None]
    up = np.tile([0.0, 0.0, 1.0], (n * 2, 1))
    if isinstance(road, MeshBuilder):
        road.add(pos.reshape(-1, 3), uv.reshape(-1, 2), strip_indices(n, 2), up)
    else:
        keys = ln.lane_keys()
        if ln.closed:
            keys = np.concatenate([keys, keys[:1]])
        seg_key = keys[:-1]  # section i -> i+1 takes the key of its start
        for a, b in _key_runs(seg_key):
            sl = slice(a, b + 1)  # sections a..b-1 use vertices a..b (shared at run joins)
            m = b + 1 - a
            road.setdefault(int(seg_key[a]), MeshBuilder()).add(
                pos[sl].reshape(-1, 3), uv[sl].reshape(-1, 2), strip_indices(m, 2), up[: m * 2])
    # shoulders: [outer-left, left] and [right, outer-right]
    for cols in ((lo, le, -SHOULDER_DROP, 0.0), (re, ro, 0.0, -SHOULDER_DROP)):
        a, b, za, zb = cols
        p = np.empty((n, 2, 3))
        p[:, 0, :2], p[:, 1, :2] = a, b
        p[:, 0, 2], p[:, 1, 2] = h + za, h + zb
        if tuck is not None:
            outer = 0 if za < 0 else 1
            p[:, outer, 2] = tuck(p[:, outer, :2], p[:, outer, 2])
        for r in ends:  # inner edge = lane edge: keep it matching the (tucked) lane vertex
            inner = 1 if za < 0 else 0
            p[r, inner, 2] = pos[r, 0 if za < 0 else 1, 2]
            p[r, 1 - inner, 2] = min(p[r, 1 - inner, 2], end_tuck(p[r, 1 - inner, :2][None], p[r, 1 - inner, 2:3])[0])
        trimmed = (tl < 1) if za < 0 else (tr < 1)  # collapsed shoulder: flat on the lane edge
        p[trimmed, :, 2] = pos[trimmed, 0 if za < 0 else 1, 2][:, None]
        q = np.empty((n, 2, 2))
        q[:, 0, 0], q[:, 1, 0] = 0.0, 1.0
        q[:, :, 1] = (s / 6.0)[:, None]
        shoulder.add(p.reshape(-1, 3), q.reshape(-1, 2), strip_indices(n, 2))


def build_walls(ln: RoadLine, walls: MeshBuilder, skip_fn=None, height=0.8, thick=0.18, only=None):
    """Low guardrail-style walls just beyond each shoulder.

    skip_fn(xy, z) -> bool mask of gaps; only: per-section bool mask restricting walls to it.
    """
    xy, h, hw, T, s = _closed_arrays(ln)
    n = len(xy)
    for side in (1, -1):
        base = fix_folds(_offset(xy, T, side * (hw + SHOULDER + 0.3)), T)
        outer = fix_folds(_offset(xy, T, side * (hw + SHOULDER + 0.3 + thick)), T)
        keep = np.ones(n, bool) if skip_fn is None else ~skip_fn(base, h)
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


# OSM barrier=* -> (height, thickness, which mesh): rails get the guardrail texture
BARRIER_DIMS = {
    "guard_rail": (0.75, 0.12, "rail"),
    "jersey_barrier": (0.85, 0.5, "concrete"),
    "concrete_block": (0.8, 0.6, "concrete"),
    "wall": (1.2, 0.3, "concrete"),
    "retaining_wall": (1.0, 0.4, "concrete"),
}


def build_barriers(barriers, net: Network, model: "TerrainModel", rail: MeshBuilder, concrete: MeshBuilder,
                   domain=None, step: float = 1.0) -> int:
    """Walls where OpenStreetMap maps road barriers (guard rails, jersey barriers, walls).

    barriers: [(xy (N,2) ENU, kind)]. Each stands on the road surface where it runs along a
    road (shoulder / median), else on the terrain; any part that would stand on a road's
    lanes is left out, so a barrier never blocks or hides a road.
    """
    from .network import road_surface

    surf = road_surface(net) if net.lines else None
    count = 0
    for xy, kind in barriers:
        height, thick, which = BARRIER_DIMS.get(kind, BARRIER_DIMS["wall"])
        xy = np.asarray(xy, float)
        if len(xy) < 2 or cumlen(xy)[-1] < 2.0:
            continue
        xy = resample(xy, step)
        ground = model.height(xy)
        z = ground.copy()
        keep = np.ones(len(xy), bool)
        if domain is not None:
            keep &= shapely.contains_xy(domain, xy[:, 0], xy[:, 1])
        if surf is not None:
            road = surf.top(xy, ground, tol=3.0)  # on a road's shoulder: stand on it
            on = np.isfinite(road)
            z[on] = road[on] - 0.05
            keep &= ~np.isfinite(surf.top(xy, z, tol=1.0, shoulders=False))  # never on the lanes
        if keep.sum() < 2:
            continue
        T = tangents(xy, False)
        L = np.column_stack([-T[:, 1], T[:, 0]])
        mb = rail if which == "rail" else concrete
        for a, b in _runs(keep):
            if b - a < 2:
                continue
            count += 1
            p, zz, l, m = xy[a:b], z[a:b], L[a:b], b - a
            left, right = p + l * thick / 2, p - l * thick / 2
            s = cumlen(p)
            faces = (  # (bottom/top edge points, wanted normal)
                ((left, zz - 0.15), (left, zz + height), np.column_stack([l, np.zeros(m)])),
                ((right, zz + height), (right, zz - 0.15), np.column_stack([-l, np.zeros(m)])),
                ((left, zz + height), (right, zz + height), np.tile([0, 0, 1.0], (m, 1))),
            )
            for (p0, z0), (p1, z1), want in faces:
                pos = np.empty((m, 2, 3))
                pos[:, 0, :2], pos[:, 1, :2] = p0, p1
                pos[:, 0, 2], pos[:, 1, 2] = z0, z1
                pos = pos.reshape(-1, 3)
                tris = orient_tris(pos, strip_indices(m, 2), np.repeat(want, 2, axis=0)[strip_indices(m, 2)[:, 0]])
                uv = np.empty((m, 2, 2))
                uv[:, :, 0] = (s / 4.0)[:, None]
                uv[:, 0, 1], uv[:, 1, 1] = (0.0, 1.0)
                mb.add(pos, uv.reshape(-1, 2), tris, np.repeat(want, 2, axis=0))
    return count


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
                     rails: MeshBuilder, skip_fn=None):
    """Bridge decks (fascia + underside), parapets and pillars; tunnel walls and ceiling.

    concrete: visual-only concrete; solid: concrete with collision (pillars, tunnel walls);
    rails: parapet walls with collision. skip_fn(xy, z): where not to put a parapet (e.g. on
    another road that meets or runs alongside the deck).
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
            build_walls(ln, rails, height=1.0, thick=0.3, only=(st > 0), skip_fn=skip_fn)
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


def _key_runs(keys):
    """(start, end) of runs of equal values."""
    cuts = np.nonzero(np.diff(keys))[0] + 1
    b = np.concatenate([[0], cuts, [len(keys)]])
    return list(zip(b[:-1], b[1:]))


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


def merged(*mbs: MeshBuilder) -> MeshBuilder:
    """One MeshBuilder holding the triangles of several."""
    out = MeshBuilder()
    for mb in mbs:
        if not mb.empty():
            pos, uv, nrm, idx = mb.arrays()
            out.add(pos, uv, idx, nrm)
    return out


class MeshTop:
    """Highest point of a set of triangle meshes at query points (NaN where none covers)."""

    def __init__(self, *meshes: MeshBuilder):
        tris = []
        for mb in meshes:
            pos, _, _, idx = mb.arrays()
            if len(idx):
                tris.append(pos[idx])
        self.T = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        cen = self.T[:, :, :2].mean(1)
        self.ext = float(np.linalg.norm(self.T[:, :, :2] - cen[:, None], axis=2).max()) if len(self.T) else 0.0
        self.tree = cKDTree(cen) if len(self.T) else None

    def __call__(self, pts, ref_h, tol: float = 1.5, k: int = 128, chunk: int = 2048):
        pts = np.asarray(pts, float).reshape(-1, 2)
        ref_h = np.broadcast_to(np.asarray(ref_h, float), (len(pts),))
        out = np.full(len(pts), np.nan)
        if self.tree is None:
            return out
        k = min(k, len(self.T))
        for a in range(0, len(pts), chunk):
            p, rh = pts[a:a + chunk], ref_h[a:a + chunk]
            dist, idx = self.tree.query(p, k=k, distance_upper_bound=self.ext + 1e-6)
            dist, idx = dist.reshape(len(p), k), idx.reshape(len(p), k)
            valid = np.isfinite(dist)
            tri = self.T[np.where(valid, idx, 0)]  # (m, k, 3, 3)
            a0, v0, v1 = tri[..., 0, :2], tri[..., 1, :2] - tri[..., 0, :2], tri[..., 2, :2] - tri[..., 0, :2]
            den = v0[..., 0] * v1[..., 1] - v1[..., 0] * v0[..., 1]
            d = p[:, None, :] - a0
            with np.errstate(divide="ignore", invalid="ignore"):
                u = (d[..., 0] * v1[..., 1] - v1[..., 0] * d[..., 1]) / den
                v = (v0[..., 0] * d[..., 1] - d[..., 0] * v0[..., 1]) / den
                z = tri[..., 0, 2] + u * (tri[..., 1, 2] - tri[..., 0, 2]) + v * (tri[..., 2, 2] - tri[..., 0, 2])
                ok = valid & (np.abs(den) > 1e-12) & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) \
                    & (np.abs(z - rh[:, None]) < tol)  # degenerate triangles give NaN: excluded
            zz = np.where(ok, z, -np.inf).max(axis=1)
            fin = np.isfinite(zz)
            out[a:a + chunk][fin] = zz[fin]
        return out


def build_junctions(net: Network, mb: MeshBuilder, ribbons: tuple = ()):
    """Junction pads that tilt with the roads meeting there (see network.junction_pads).

    ribbons: the finished road / shoulder MeshBuilders. With them the pad rims are fitted
    just under the actual meshes, so the drivable surface has no lip at the pad edge.
    """
    from .network import junction_pads

    top_fn = MeshTop(*ribbons) if ribbons else None
    for c, ch, rim, rh in junction_pads(net, top_fn=top_fn):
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
        # the grid spans the bounding box: a long diagonal route's box is mostly outside the
        # corridor, so drop those points before looking for roads (and only look within reach)
        F = F[shapely.contains_xy(domain, F[:, 0], F[:, 1])]
    if len(F):
        d, i = model.tree.query(F, k=1, distance_upper_bound=model.max_reach)
        far = ~np.isfinite(d)
        hw = model.samples[np.where(far, 0, i), 3]
        F = F[far | (d > hw + reach)]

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
                  roof_height=None, roof_levels=None, sparse: bool = False) -> BuildingSpec:
    """Turn OSM tags into dimensions, using realistic defaults where tags are missing.

    sparse: few buildings around (suburbs, countryside): an untagged footprint up to ~450 m2
    is a house there, not an apartment block."""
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
    else:  # building=yes: guess from size / levels / surroundings
        small = area < 160 and (levels or 0) <= 3 and (height or 0) < 12
        detached = sparse and area < 450 and (levels or 0) <= 2 and (height or 0) < 10
        style = "house" if small or detached else "apartments"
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
    if rh > 0 and wall < 2.6 and not (min_height or 0.0):
        # a height (e.g. an ML estimate) is to the ridge: keep it, but walls are at least a
        # storey tall under a flatter roof (1.7 m walls under a steep roof looked like sheds)
        if kind not in ("garage", "garages", "shed", "carport"):
            wall = 2.6
            rh = max(total - wall, 0.0)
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

# tree settings: (height range m, crown width / height)
TREE_WOOD, TREE_PARK, TREE_STREET, TREE_ROW = 0, 1, 2, 3
TREE_SIZE = {TREE_WOOD: ((10.0, 20.0), (0.35, 0.5)), TREE_PARK: ((6.0, 12.0), (0.5, 0.65)),
             TREE_STREET: ((6.0, 12.0), (0.45, 0.6)), TREE_ROW: ((8.0, 14.0), (0.4, 0.55))}


def scatter_trees(areas_enu, points_enu, rows_enu, exclude, domain, cap: int, seed: int = 11, near=None, extra=None,
                  return_sizes: bool = False):
    """Tree positions (N, 2) and their setting (N,): TREE_WOOD / PARK / STREET / ROW.

    areas_enu: [(polygon, trees per m2)] (dense = woods); points: individually mapped trees;
    rows: tree rows (a tree every 7 m); extra: (points, kinds[, heights, widths]) from
    elsewhere (LiDAR, the canopy height map, the satellite photo). Over the cap, the trees
    nearest `near` (the route, a shapely geometry) are kept, so the scenery you drive past
    stays dense. return_sizes: also return measured heights / widths (NaN where unknown).
    """
    rng = np.random.default_rng(seed)
    out, kinds, hs, ws = [], [], [], []
    for poly, dens in areas_enu:
        poly = poly.intersection(domain)
        if poly.is_empty:
            continue
        n = int(min(poly.area * dens, 4 * cap))
        if n <= 0:
            continue
        x0, y0, x1, y1 = poly.bounds
        cand = np.column_stack([rng.uniform(x0, x1, n * 2), rng.uniform(y0, y1, n * 2)])
        cand = cand[shapely.contains_xy(poly, cand[:, 0], cand[:, 1])][:n]
        out.append(cand)
        kinds.append(np.full(len(cand), TREE_WOOD if dens >= 1 / 100 else TREE_PARK))
    if points_enu is not None and len(points_enu):
        out.append(np.asarray(points_enu, float))
        kinds.append(np.full(len(points_enu), TREE_STREET))
    for ln in rows_enu:
        L = ln.length
        if L > 0:
            r = np.asarray([ln.interpolate(t).coords[0] for t in np.arange(0, L, 7.0)])
            out.append(r)
            kinds.append(np.full(len(r), TREE_ROW))
    for o in out:
        hs.append(np.full(len(o), np.nan))
        ws.append(np.full(len(o), np.nan))
    if extra is not None and extra[0] is not None and len(extra[0]):
        out.append(np.asarray(extra[0], float))
        kinds.append(np.asarray(extra[1], int))
        n = len(extra[0])
        hs.append(np.asarray(extra[2], float) if len(extra) > 2 else np.full(n, np.nan))
        ws.append(np.asarray(extra[3], float) if len(extra) > 3 else np.full(n, np.nan))
    if not out:
        empty = (np.zeros((0, 2)), np.zeros(0, int))
        return empty + (np.zeros(0), np.zeros(0)) if return_sizes else empty
    P, K, H, W = np.vstack(out), np.concatenate(kinds), np.concatenate(hs), np.concatenate(ws)
    keep = shapely.contains_xy(domain, P[:, 0], P[:, 1])
    if exclude is not None and not exclude.is_empty and len(P):
        keep &= ~shapely.contains_xy(exclude, P[:, 0], P[:, 1])
    sel = np.nonzero(keep)[0]
    sel = sel[np.argsort(-K[sel], kind="stable")]  # mapped trees / rows survive thinning first
    sel = sel[_thin_idx(P[sel], 2.5)]
    if len(sel) > cap:
        if near is not None:
            d = shapely.distance(near, shapely.points(P[sel]))
            sel = sel[np.argsort(d)[:cap]]
        else:
            sel = sel[rng.choice(len(sel), cap, replace=False)]
    if return_sizes:
        return P[sel], K[sel], H[sel], W[sel]
    return P[sel], K[sel]


def _thin_idx(P, cell):
    """Indices keeping at most one point per cell x cell square (first one wins)."""
    if not len(P):
        return np.zeros(0, int)
    key = np.floor(P / cell).astype(np.int64)
    _, first = np.unique(key[:, 0] * 10_000_019 + key[:, 1], return_index=True)
    return np.sort(first)


def build_trees(P: np.ndarray, model: TerrainModel, mb: MeshBuilder, kinds=None, trunks: MeshBuilder | None = None,
                seed: int = 12, heights=None, widths=None, conifer=None):
    """Crossed alpha cards for the crowns (mb) and solid trunks (trunks: 6-sided, with
    collision: you hit a tree, you don't drive through it). Size follows the setting, or the
    measured heights / crown widths (LiDAR, canopy map) where given (NaN = use the setting).
    conifer: per tree, True = the conifer half of the tree atlas (textures.tree_atlas), with a
    narrow crown; False / None = broadleaf."""
    if len(P) == 0:
        return
    rng = np.random.default_rng(seed)
    kinds = np.full(len(P), TREE_PARK) if kinds is None else np.asarray(kinds)
    z = model.height(P) - 0.2
    H, W = np.zeros(len(P)), np.zeros(len(P))
    for k, ((h0, h1), (w0, w1)) in TREE_SIZE.items():
        m = kinds == k
        H[m] = rng.uniform(h0, h1, m.sum())
        W[m] = H[m] * rng.uniform(w0, w1, m.sum())
    if heights is not None:
        mh = np.isfinite(heights)
        H[mh] = np.clip(np.asarray(heights)[mh], 3.0, 45.0)
        if widths is not None:
            mw = mh & np.isfinite(widths)
            W[mw] = np.asarray(widths)[mw]
        W[mh] = np.clip(np.where(np.isfinite(W[mh]) & (W[mh] > 0), W[mh], 0.45 * H[mh]), 2.0, 16.0)
    con = np.zeros(len(P), bool) if conifer is None else np.asarray(conifer, bool)
    W[con] = np.minimum(W[con], 0.42 * H[con])  # a conifer's card is narrow for its height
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
    uvq = np.array([[0, 1], [0.5, 1], [0.5, 0], [0, 0]], float)  # the broadleaf half of the atlas
    uv = np.tile(uvq, (n_quads * len(P), 1)).reshape(n_quads, len(P), 4, 2)
    uv[:, con, :, 0] += 0.5  # conifers: the right half
    uv = uv.reshape(-1, 2)
    base = np.arange(n_quads * len(P)) * 4
    tris = np.vstack([np.column_stack([base, base + 1, base + 2]), np.column_stack([base, base + 2, base + 3])])
    # winding: both sides exist; make each face point to its own side
    nrm = np.tile([0, 0, 1.0], (len(pos), 1))  # soft "up" normals light cards evenly
    mb.add(pos, uv, tris, nrm)
    if trunks is not None:
        _tree_trunks(P, z, H, W, trunks)


def _tree_trunks(P, z, H, W, mb: MeshBuilder, sides: int = 6):
    """A solid trunk per tree, matching the sprite's (radius ~3.5 % of the crown width x 2,
    up to where the crown starts at 55 % of the height)."""
    n = len(P)
    r = np.clip(0.07 * W, 0.12, 0.5)
    top = z + 0.2 + 0.55 * H
    ang = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    ring = np.stack([np.cos(ang), np.sin(ang)], 1)  # (sides, 2)
    bottom_v = P[:, None, :] + r[:, None, None] * ring[None]  # (n, sides, 2)
    pos = np.concatenate([np.concatenate([bottom_v, (z - 0.3)[:, None, None].repeat(sides, 1)], 2),
                          np.concatenate([bottom_v * 0 + P[:, None, :] + 0.75 * r[:, None, None] * ring[None],
                                          top[:, None, None].repeat(sides, 1)], 2)], 1)  # (n, 2*sides, 3)
    i = np.arange(sides)
    j = (i + 1) % sides
    quad = np.stack([np.stack([i, j, j + sides], 1), np.stack([i, j + sides, i + sides], 1)], 1).reshape(-1, 3)
    tris = (quad[None] + (np.arange(n) * 2 * sides)[:, None, None]).reshape(-1, 3)
    pos = pos.reshape(-1, 3)
    out = np.repeat(np.concatenate([ring, ring], 0)[None], n, 0).reshape(-1, 2)
    nrm = np.column_stack([out, np.zeros(len(out))])
    tris = orient_tris(pos, tris, nrm[tris[:, 0]])
    uv = np.column_stack([np.tile(np.concatenate([i / sides, i / sides]), n),
                          np.tile(np.concatenate([np.zeros(sides), np.ones(sides) * 3.0]), n)])
    mb.add(pos, uv, tris, nrm)



# ------------------------------------------------------------------ guardrails at drop-offs

DROPOFF_KINDS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "road", "main",
                 "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
# A 3 m fall within 6.5 m of the shoulder is a slope of about 1:2; road design guidance asks
# for a barrier on embankments steeper than ~1:3 and higher than ~3 m, so this errs cautious.
DROP_M = 3.0  # the ground this far below the road ...
DROP_OUT = 6.5  # ... this far beyond the shoulder: a guardrail
RAIL_OUT = 0.5  # rail this far beyond the shoulder edge


def dropoff_guardrails(net: Network, natural_fn, existing=(), step: float = 2.0, min_len: float = 30.0,
                       gap: float = 16.0) -> list:
    """Guardrail lines [(xy, "guard_rail")] where the ground falls away steeply beside a
    through road (mountain roads, embankments) and OpenStreetMap maps none. Never on bridges
    or in tunnels (parapets / walls there), never across junctions or side roads, and never
    within 4 m of an existing barrier (existing: [(xy, kind)])."""
    out = []
    lines = [ln for ln in net.lines if len(ln.xy) >= 2]
    if not lines:
        return out
    others_pts = [resample(np.asarray(ln.xy, float), 2.0) for ln in lines]
    owner = np.concatenate([np.full(len(p), i) for i, p in enumerate(others_pts)])
    hw_of = np.array([float(np.max(ln.hw)) for ln in lines])
    all_pts = np.vstack(others_pts)
    tree = cKDTree(all_pts)
    ex = [resample(np.asarray(xy, float), 1.0) for xy, _ in existing if len(xy) >= 2]
    ex_tree = cKDTree(np.vstack(ex)) if ex else None
    for li, ln in enumerate(lines):
        if ln.kind not in DROPOFF_KINDS or ln.length < min_len:
            continue
        xy0 = np.asarray(ln.xy, float)
        s0 = cumlen(xy0)
        n = max(2, int(s0[-1] / step) + 1)
        s = np.linspace(0, s0[-1], n)
        xy = np.column_stack([np.interp(s, s0, xy0[:, 0]), np.interp(s, s0, xy0[:, 1])])
        h = np.interp(s, s0, ln.h + ln.lift)
        hw = np.interp(s, s0, ln.hw)
        st = np.interp(s, s0, ln.st().astype(float)) > 0.01  # bridges / tunnels
        T = tangents(xy, False)
        N = np.column_stack([-T[:, 1], T[:, 0]])
        for side in (1.0, -1.0):
            rail = xy + side * N * (hw + SHOULDER + RAIL_OUT)[:, None]
            far = xy + side * N * (hw + SHOULDER + DROP_OUT)[:, None]
            drop = h - natural_fn(far)
            want = (drop >= DROP_M) & ~st
            # not across junctions / side roads: another road near the rail or the drop zone
            for pts in (rail, far):
                d, i = tree.query(pts, k=4, distance_upper_bound=40.0)
                ok = np.isfinite(d)
                oi = owner[np.where(ok, i, 0)]
                clash = ok & (oi != li) & (d < hw_of[oi] + 8.0)
                want &= ~clash.any(axis=1)
            if ex_tree is not None:
                want &= ex_tree.query(rail)[0] > 4.0
            # tidy: bridge short gaps, drop short runs, extend a little at the ends
            g = int(gap / step)
            idx = np.nonzero(want)[0]
            for a, b in zip(idx[:-1], idx[1:]):
                if 1 < b - a <= g and not st[a:b].any():
                    want[a:b] = True
            for a, b in _runs(want):
                if (b - a) * step < min_len:
                    continue
                a2, b2 = max(0, a - 2), min(len(want), b + 2)
                while a2 < a and st[a2]:
                    a2 += 1
                while b2 > b and st[b2 - 1]:
                    b2 -= 1
                out.append((rail[a2:b2], "guard_rail"))
    return out
