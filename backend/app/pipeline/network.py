"""Turn OSM ways (+ a drawn path or area) into smoothed 3D road centerlines."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

from ..geo.projection import LocalProjection
from ..services.elevation import Heightmap
from ..services.overpass import Way
from .meshutil import cumlen, grade_limit, moving_average, resample, smooth_xy, tangents

STEP = 2.0  # centerline sample spacing (m)
LANE_W = 3.5
MIN_WIDTH, MAX_WIDTH = 5.0, 24.0
MAX_GRADE = 0.16

DEFAULT_LANES = {
    "motorway": 4, "trunk": 4, "primary": 2, "secondary": 2, "tertiary": 2,
    "unclassified": 2, "residential": 2, "road": 2, "living_street": 1, "service": 1,
}
PRIORITY = {"motorway": 6, "trunk": 5, "primary": 4, "secondary": 3, "tertiary": 2}


@dataclass
class RoadLine:
    xy: np.ndarray  # (N, 2) ENU
    h: np.ndarray  # (N,) road surface height (absolute metres)
    hw: np.ndarray  # (N,) half width of the paved surface
    closed: bool = False
    kind: str = "road"
    name: str = ""
    lift: float = 0.0
    ends: tuple = (None, None)  # junction keys at start/end (None = free end)
    s: np.ndarray = field(init=False)

    def __post_init__(self):
        self.s = cumlen(np.vstack([self.xy, self.xy[:1]]) if self.closed else self.xy)

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def p3(self) -> np.ndarray:
        return np.column_stack([self.xy, self.h + self.lift])


@dataclass
class Network:
    lines: list[RoadLine]
    main: RoadLine  # the line used for spawns, timing, AI and cameras
    junctions: list[tuple[np.ndarray, float, float]]  # (xy, height, radius)


def half_width_from_tags(tags: dict) -> float:
    w = None
    if "width" in tags:
        try:
            w = float(str(tags["width"]).split(";")[0].replace("m", "").strip())
        except ValueError:
            w = None
    if w is None:
        hw_type = tags.get("highway", "road").replace("_link", "")
        lanes = None
        try:
            lanes = int(str(tags.get("lanes", "")).split(";")[0])
        except ValueError:
            pass
        if lanes is None:
            lanes = DEFAULT_LANES.get(hw_type, 2)
            if tags.get("oneway") in ("yes", "1", "true") and hw_type not in ("motorway", "trunk"):
                lanes = 1
            if tags.get("highway", "").endswith("_link"):
                lanes = 1
            if tags.get("oneway") in ("yes", "1", "true") and hw_type in ("motorway", "trunk"):
                lanes = 2
        w = lanes * LANE_W
    return float(np.clip(w, MIN_WIDTH, MAX_WIDTH)) / 2


def smooth_heights(h_raw: np.ndarray, s: np.ndarray, closed: bool) -> np.ndarray:
    h = moving_average(h_raw, int(40 / STEP), closed)
    h = grade_limit(h, s[: len(h)], MAX_GRADE, closed)
    return moving_average(h, int(14 / STEP), closed)


def _sample_h(hm: Heightmap, proj: LocalProjection, xy: np.ndarray) -> np.ndarray:
    lon, lat = proj.inv(xy[:, 0], xy[:, 1])
    return hm.sample(lon, lat)


def _nearest_way_hw(ways_xy: list[tuple[np.ndarray, float]], pts: np.ndarray, max_d: float = 20.0) -> np.ndarray:
    """Half width of the nearest OSM way for each point (NaN if none within max_d)."""
    out = np.full(len(pts), np.nan)
    best = np.full(len(pts), np.inf)
    for xy, hw in ways_xy:
        a, b = xy[:-1], xy[1:]
        ab = b - a
        den = np.maximum((ab**2).sum(1), 1e-9)
        # chunk over points to bound memory
        for i0 in range(0, len(pts), 2048):
            p = pts[i0:i0 + 2048, None, :]
            t = np.clip(((p - a) * ab).sum(-1) / den, 0, 1)
            d = np.linalg.norm(p - (a + ab * t[..., None]), axis=-1).min(1)
            sel = (d < best[i0:i0 + 2048]) & (d < max_d)
            best[i0:i0 + 2048][sel] = d[sel]
            out[i0:i0 + 2048][sel] = hw
    return out


# --------------------------------------------------------------------- road mode

def road_mode(path_lonlat, ways: list[Way], proj: LocalProjection, hm: Heightmap) -> Network:
    xy = proj.fwd_pts(path_lonlat)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(xy, axis=0), axis=1) > 0.05])
    xy = xy[keep]
    if len(xy) < 2:
        raise ValueError("The road needs at least two distinct points.")
    total = float(cumlen(xy)[-1])
    closed = total > 300 and np.linalg.norm(xy[0] - xy[-1]) < 25
    if closed:
        xy = xy[:-1] if np.linalg.norm(xy[0] - xy[-1]) < 1 else xy
    xy = resample(xy, STEP, closed)
    xy = smooth_xy(xy, STEP, 6.0, closed)

    ways_xy = [(proj.fwd_pts(w.coords), half_width_from_tags(w.tags)) for w in ways if len(w.coords) >= 2]
    hw = _nearest_way_hw(ways_xy, xy)
    if np.all(np.isnan(hw)):
        hw[:] = 3.5
    else:
        idx = np.arange(len(hw))
        good = ~np.isnan(hw)
        hw = np.interp(idx, idx[good], hw[good])
    # widths change gently (no steps in the ribbon)
    hw = moving_average(_median(hw, 25), 31, closed)

    line = RoadLine(xy, np.zeros(len(xy)), hw, closed=closed, kind="main")
    h_raw = _sample_h(hm, proj, xy)
    line.h = smooth_heights(h_raw, line.s, closed)
    return Network([line], line, [])


def _median(v, w):
    r = w // 2
    pad = np.pad(v, r, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, w)
    return np.median(win, axis=1)


# --------------------------------------------------------------------- area mode

def area_mode(polygon_lonlat, ways: list[Way], proj: LocalProjection, hm: Heightmap) -> Network:
    poly = Polygon(proj.fwd_pts(polygon_lonlat))
    if not poly.is_valid:
        poly = poly.buffer(0)
    lines, junctions = _network_lines(poly, ways, proj, hm)
    if not lines:
        raise ValueError("No drivable roads inside the area.")
    main = _longest_chain(lines)
    return Network(lines, main, junctions)


def road_mode_with_side_roads(path_lonlat, ways: list[Way], proj: LocalProjection, hm: Heightmap,
                              corridor) -> Network:
    """The routed road plus every other drivable road inside the corridor.

    Side roads are clipped where they meet the main road's surface, and their ends there
    are pinned to the main road's height so the junction is seamless.
    """
    net = road_mode(path_lonlat, ways, proj, hm)
    main = net.main
    band = main_band(main, extra=0.8)
    side, junctions = _network_lines(corridor, ways, proj, hm, cut_out=band, main=main)
    return Network([main] + side, main, junctions)


def main_band(ln: RoadLine, extra: float = 0.8):
    """Polygon covering the paved road (+extra m each side), following its varying width."""
    xy = np.vstack([ln.xy, ln.xy[:1]]) if ln.closed else ln.xy
    hw = np.concatenate([ln.hw, ln.hw[:1]]) if ln.closed else ln.hw
    t = tangents(xy, False)
    nrm = np.column_stack([-t[:, 1], t[:, 0]]) * (hw + extra)[:, None]
    left, right = xy + nrm, xy - nrm
    quads = [Polygon([left[i], left[i + 1], right[i + 1], right[i]]) for i in range(len(xy) - 1)]
    quads = [q if q.is_valid else q.buffer(0) for q in quads]
    disc_ends = [] if ln.closed else [Point(xy[0]).buffer(hw[0] + extra), Point(xy[-1]).buffer(hw[-1] + extra)]
    return unary_union(quads + disc_ends).buffer(0.05)


def _network_lines(poly, ways: list[Way], proj: LocalProjection, hm: Heightmap, cut_out=None,
                   main: RoadLine | None = None):
    """OSM ways inside `poly` -> smoothed RoadLines split at junctions, heights pinned.

    cut_out: area removed from every road (the main road's surface in road mode); road ends
    on its border are pinned to `main`'s height.
    """
    region = poly.difference(cut_out) if cut_out is not None else poly
    pregion = prep(region)
    ways = [w for w in ways if w.tags.get("tunnel") not in ("yes", "building_passage") and len(w.coords) >= 2]
    ways_xy = {w.id: proj.fwd_pts(w.coords) for w in ways}
    ways = [w for w in ways if pregion.intersects(LineString(ways_xy[w.id]))]
    if not ways:
        return [], []

    # Split ways at junction nodes (degree != 2) so junction heights can be pinned.
    deg: dict[int, int] = {}
    for w in ways:
        for i, nid in enumerate(w.nodes):
            inc = 1 if i in (0, len(w.nodes) - 1) else 2
            deg[nid] = deg.get(nid, 0) + inc
    pieces = []  # (xy, tags, start_key, end_key)
    for w in ways:
        xy = ways_xy[w.id]
        cut = [0] + [i for i in range(1, len(w.nodes) - 1) if deg.get(w.nodes[i], 0) > 2] + [len(w.nodes) - 1]
        for a, b in zip(cut[:-1], cut[1:]):
            if b > a:
                pieces.append((xy[a:b + 1], w.tags, w.nodes[a], w.nodes[b]))

    on_main = (lambda pt: cut_out.distance(Point(pt)) < 0.5) if cut_out is not None else (lambda pt: False)
    lines: list[RoadLine] = []
    free = 0
    for xy, tags, ka, kb in pieces:
        ls = LineString(xy)
        if region.contains(ls):
            parts = [(xy, ka, kb)]
        else:
            g = ls.intersection(region)
            geoms = [g] if isinstance(g, LineString) else list(getattr(g, "geoms", []))
            parts = []
            for gg in geoms:
                if not isinstance(gg, LineString) or gg.length < 1:
                    continue
                c = np.asarray(gg.coords)
                sa = ka if np.linalg.norm(c[0] - xy[0]) < 0.01 else None
                sb = kb if np.linalg.norm(c[-1] - xy[-1]) < 0.01 else None
                parts.append((c, sa, sb))
        for c, sa, sb in parts:
            if cumlen(c)[-1] < 6:
                continue
            keys = []
            for k, pt in ((sa, c[0]), (sb, c[-1])):
                free += 1
                if k is None or on_main(pt):
                    k = f"main{free}" if on_main(pt) else f"free{free}"
                keys.append(k)
            rs = resample(c, STEP)
            rs = smooth_xy(rs, STEP, 5.0, False) if len(rs) > 4 else rs
            hw = np.full(len(rs), half_width_from_tags(tags))
            kind = tags.get("highway", "road")
            ln = RoadLine(rs, np.zeros(len(rs)), hw, kind=kind, name=tags.get("name", ""), ends=tuple(keys))
            ln.h = smooth_heights(_sample_h(hm, proj, rs), ln.s, False)
            lines.append(ln)
    if not lines:
        return [], []

    # Tiny per-class lifts so overlapping ribbons at junctions don't z-fight.
    order = sorted(range(len(lines)), key=lambda i: (PRIORITY.get(lines[i].kind.replace("_link", ""), 0), i))
    for rank, i in enumerate(order):
        lines[i].lift = 0.004 * (rank % 5)

    def ramp(ln: RoadLine, side: int, target: float):
        delta = target - ln.h[0 if side == 0 else -1]
        r = max(min(40.0, ln.length * 0.5), 1e-3)
        d = ln.s[: len(ln.h)] if side == 0 else (ln.s[len(ln.h) - 1] - ln.s[: len(ln.h)])
        ln.h = ln.h + delta * np.clip(1 - d / r, 0, 1)

    # Ends that touch the main road take its surface height there (seamless junction).
    if main is not None:
        mtree = cKDTree(main.xy)
        for ln in lines:
            for side, key in ((0, ln.ends[0]), (1, ln.ends[1])):
                if str(key).startswith("main"):
                    _, j = mtree.query(ln.xy[0 if side == 0 else -1])
                    ramp(ln, side, float(main.h[j] + main.lift) - ln.lift)

    # Pin heights at shared junction nodes and blend each line into the shared value.
    ends: dict = {}
    for li, ln in enumerate(lines):
        for side, key in ((0, ln.ends[0]), (1, ln.ends[1])):
            if not str(key).startswith(("free", "main")):
                ends.setdefault(key, []).append((li, side))
    junctions = []
    for key, members in ends.items():
        if len(members) < 2:
            continue
        target = float(np.mean([lines[li].h[0 if side == 0 else -1] for li, side in members]))
        for li, side in members:
            ramp(lines[li], side, target)
        li, side = members[0]
        pt = lines[li].xy[0 if side == 0 else -1]
        rad = max(lines[l].hw[0 if s == 0 else -1] for l, s in members) + 1.0
        junctions.append((pt.copy(), target, rad))
    return lines, junctions


def _longest_chain(lines: list[RoadLine]) -> RoadLine:
    """Approximate the longest drivable route (graph diameter by double sweep)."""
    adj: dict = {}
    for i, ln in enumerate(lines):
        a, b = ln.ends
        adj.setdefault(a, []).append((b, i, ln.length))
        adj.setdefault(b, []).append((a, i, ln.length))

    def dijkstra(src):
        dist, prev = {src: 0.0}, {}
        pq = [(0.0, 0, src)]
        tie = 0
        while pq:
            d, _, u = heapq.heappop(pq)
            if d > dist.get(u, math.inf):
                continue
            for v, li, w in adj.get(u, []):
                if d + w < dist.get(v, math.inf):
                    dist[v] = d + w
                    prev[v] = (u, li)
                    tie += 1
                    heapq.heappush(pq, (d + w, tie, v))
        return dist, prev

    best_line = max(lines, key=lambda l: l.length)
    best = None
    # run from the endpoints of the longest piece (covers the main component)
    for start in best_line.ends:
        d1, _ = dijkstra(start)
        a = max(d1, key=d1.get)
        d2, prev = dijkstra(a)
        b = max(d2, key=d2.get)
        if best is None or d2[b] > best[0]:
            best = (d2[b], a, b, prev)
    _, a, b, prev = best
    chain = []
    u = b
    while u != a:
        pu, li = prev[u]
        chain.append((li, u))
        u = pu
    chain.reverse()
    xy, h, hw = [], [], []
    for li, to_key in chain:
        ln = lines[li]
        fwd = ln.ends[1] == to_key
        sl = slice(None) if fwd else slice(None, None, -1)
        pxy, ph, phw = ln.xy[sl], ln.h[sl] + ln.lift, ln.hw[sl]
        if xy:
            pxy, ph, phw = pxy[1:], ph[1:], phw[1:]
        xy.append(pxy)
        h.append(ph)
        hw.append(phw)
    if not xy:
        return best_line
    m = RoadLine(np.vstack(xy), np.concatenate(h), np.concatenate(hw), kind="main")
    return m if m.length >= best_line.length else best_line


def road_samples(net: Network, step: float = 1.0):
    """Dense samples (x, y, h, hw) along every line, for terrain blending."""
    out = []
    for ln in net.lines:
        n = max(2, int(ln.length / step) + 1)
        t = np.linspace(0, ln.length, n, endpoint=not ln.closed)
        if ln.closed:
            xy = np.vstack([ln.xy, ln.xy[:1]])
            h = np.concatenate([ln.h, ln.h[:1]])
            hw = np.concatenate([ln.hw, ln.hw[:1]])
        else:
            xy, h, hw = ln.xy, ln.h, ln.hw
        out.append(np.column_stack([
            np.interp(t, ln.s, xy[:, 0]), np.interp(t, ln.s, xy[:, 1]),
            np.interp(t, ln.s, h) + ln.lift, np.interp(t, ln.s, hw),
        ]))
    for xy, hgt, rad in net.junctions:
        out.append(np.array([[xy[0], xy[1], hgt + 0.02, rad - 1.0]]))
    return np.vstack(out)


def as_shapely(net: Network, extra: float = 0.0):
    """Union of all road surfaces (+extra metres) as a shapely geometry."""
    from shapely.ops import unary_union

    geoms = []
    for ln in net.lines:
        coords = np.vstack([ln.xy, ln.xy[:1]]) if ln.closed else ln.xy
        geoms.append(LineString(coords).buffer(float(np.max(ln.hw)) + extra, cap_style="flat" if not ln.closed else "round"))
    return unary_union(geoms)

