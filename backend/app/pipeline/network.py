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
from .heights import solve_heights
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
    struct: np.ndarray | None = None  # per point: 0 road, 1 bridge, 2 tunnel
    h_dem: np.ndarray | None = None  # raw elevation per point (input to the height solver)
    lit: bool = False  # OSM lit=yes (street lamps along it)
    s: np.ndarray = field(init=False)

    def __post_init__(self):
        self.s = cumlen(np.vstack([self.xy, self.xy[:1]]) if self.closed else self.xy)

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def st(self) -> np.ndarray:
        return self.struct if self.struct is not None else np.zeros(len(self.xy), np.int8)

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


def _nearest_way_struct(ways_xy: list[tuple[np.ndarray, int]], pts: np.ndarray, tang: np.ndarray,
                        max_d: float = 8.0) -> np.ndarray:
    """Bridge/tunnel code of the nearest OSM way running in the SAME direction as the path.

    The direction test stops a road that passes under a bridge from inheriting "bridge".
    """
    out = np.zeros(len(pts), np.int8)
    best = np.full(len(pts), np.inf)
    for xy, code in ways_xy:
        a, b = xy[:-1], xy[1:]
        ab = b - a
        seg_len = np.maximum(np.linalg.norm(ab, axis=1), 1e-9)
        den = seg_len ** 2
        u = ab / seg_len[:, None]
        for i0 in range(0, len(pts), 2048):
            p = pts[i0:i0 + 2048, None, :]
            t = np.clip(((p - a) * ab).sum(-1) / den, 0, 1)
            d = np.linalg.norm(p - (a + ab * t[..., None]), axis=-1)
            align = np.abs((tang[i0:i0 + 2048, None, :] * u[None]).sum(-1))
            d = np.where(align > 0.8, d, np.inf)
            j = d.argmin(1)
            dm = d[np.arange(len(j)), j]
            sel = (dm < best[i0:i0 + 2048]) & (dm < max_d)
            best[i0:i0 + 2048][sel] = dm[sel]
            out[i0:i0 + 2048][sel] = code
    return out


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


# --------------------------------------------------------------------- bridges & tunnels

BRIDGE_CLEARANCE = 5.5  # m above a road passing underneath
RAMP_GRADE = 0.07


def struct_code(tags: dict) -> int:
    if tags.get("bridge") not in (None, "no"):
        return 1
    if tags.get("tunnel") not in (None, "no", "building_passage", "culvert"):
        return 2
    return 0


def _runs(mask: np.ndarray):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def clean_struct(st: np.ndarray, min_run: int = 4) -> np.ndarray:
    """Drop structure runs shorter than min_run samples and fill equally short gaps."""
    st = st.copy()
    for code in (1, 2):
        for a, b in _runs(st != code):  # gaps between runs of the same code
            if 0 < a and b < len(st) - 1 and b - a + 1 < min_run and st[a - 1] == code and st[b + 1] == code:
                st[a:b + 1] = code
        for a, b in _runs(st == code):
            if b - a + 1 < min_run:
                st[a:b + 1] = 0
    return st


def apply_structures(ln: RoadLine, ground_fn, crossings: list, ramp_approaches: bool):
    """Bridges/tunnels: straight decks between their ends instead of following the ground.

    Bridges that cross another road rise to BRIDGE_CLEARANCE above it (smooth hump); for a
    single long line the approaches get grade-limited ramps (embankments) on either side.
    """
    st = ln.st()
    if not st.any():
        return
    n = len(ln.h)
    s = ln.s[:n]
    h0 = ln.h.copy()
    h = ln.h.copy()
    for a, b in _runs(st > 0):
        code = int(np.bincount(st[a:b + 1]).argmax())
        ia, ib = max(a - 1, 0), min(b + 1, n - 1)
        lin = np.interp(s[a:b + 1], [s[ia], s[ib]], [h[ia], h[ib]]) if ib > ia else h[a:b + 1]
        if code == 1 and crossings and b > a:
            run = LineString(ln.xy[a:b + 1])
            L = max(s[b] - s[a], 1.0)
            w = np.sin(np.pi * np.clip((s[a:b + 1] - s[a]) / L, 0, 1))
            bump = np.zeros(b - a + 1)
            for c in crossings:
                if not run.intersects(c):
                    continue
                g = run.intersection(c)
                pts = [g] if g.geom_type == "Point" else [q for q in getattr(g, "geoms", []) if q.geom_type == "Point"]
                for q in pts:
                    k = int(np.argmin(np.linalg.norm(ln.xy[a:b + 1] - np.array(q.coords[0]), axis=1)))
                    if s[a + k] - s[a] < 8 or s[b] - s[a + k] < 8:
                        continue  # touching at the abutments: that's our own approach road
                    pc = c.project(q)
                    cd = np.subtract(c.interpolate(pc + 1.0).coords[0], c.interpolate(max(pc - 1.0, 0)).coords[0])
                    rd = ln.xy[min(a + k + 1, b)] - ln.xy[max(a + k - 1, a)]
                    cosang = abs(np.dot(cd, rd)) / max(np.linalg.norm(cd) * np.linalg.norm(rd), 1e-9)
                    if cosang > 0.87:
                        continue  # running alongside, not underneath
                    need = float(ground_fn(np.array([q.coords[0]]))[0]) + BRIDGE_CLEARANCE - lin[k]
                    if need > 0:
                        amp = min(need / max(w[k], 0.35), 0.12 * L)
                        bump = np.maximum(bump, amp * w)
            lin = lin + bump
        h[a:b + 1] = lin
    if ramp_approaches:
        # spread any raise outward as ramps (raise-only, so natural descents are untouched)
        delta = np.maximum(h - h0, 0)
        ds = np.diff(s)
        for i in range(1, n):
            delta[i] = max(delta[i], delta[i - 1] - RAMP_GRADE * ds[i - 1])
        for i in range(n - 2, -1, -1):
            delta[i] = max(delta[i], delta[i + 1] - RAMP_GRADE * ds[i])
        inside = st > 0
        h = np.where(inside, h, h0 + delta)
    ln.h = h


def _crossing_lines(ways: list[Way], proj: LocalProjection) -> list:
    """Ground-level roads (not bridges/tunnels) a bridge might pass over."""
    out = []
    for w in ways:
        if len(w.coords) >= 2 and struct_code(w.tags) == 0:
            out.append(LineString(proj.fwd_pts(w.coords)))
    return out


# --------------------------------------------------------------------- road mode

def road_mode(path_lonlat, ways: list[Way], proj: LocalProjection, hm: Heightmap,
              structures: bool = True, solve: bool = True) -> Network:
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

    lit_ways = [(proj.fwd_pts(w.coords), 1.0 if w.tags.get("lit") in ("yes", "24/7", "automatic") else 0.0)
                for w in ways if len(w.coords) >= 2]
    lit_frac = np.nanmean(_nearest_way_hw(lit_ways, xy[::10], max_d=15.0)) if lit_ways else 0.0
    line = RoadLine(xy, np.zeros(len(xy)), hw, closed=closed, kind="main", lit=bool(lit_frac > 0.5))
    line.h_dem = _sample_h(hm, proj, xy)
    line.h = smooth_heights(line.h_dem, line.s, closed)  # provisional; the solver refines it
    if structures:
        sw = [(proj.fwd_pts(w.coords), struct_code(w.tags)) for w in ways
              if len(w.coords) >= 2 and struct_code(w.tags)]
        if sw:
            line.struct = clean_struct(_nearest_way_struct(sw, xy, tangents(xy, closed)))
    if solve:
        solve_heights([line], line, ground_fn=lambda q: _sample_h(hm, proj, q),
                      osm_crossings=_crossing_lines(ways, proj) if structures else None)
    return Network([line], line, [])


def _median(v, w):
    r = w // 2
    pad = np.pad(v, r, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, w)
    return np.median(win, axis=1)


# --------------------------------------------------------------------- area mode

def area_mode(polygon_lonlat, ways: list[Way], proj: LocalProjection, hm: Heightmap,
              structures: bool = True) -> Network:
    poly = Polygon(proj.fwd_pts(polygon_lonlat))
    if not poly.is_valid:
        poly = poly.buffer(0)
    lines, jspecs = _network_lines(poly, ways, proj, hm, structures=structures)
    if not lines:
        raise ValueError("No drivable roads inside the area.")
    solve_heights(lines, None, ground_fn=lambda q: _sample_h(hm, proj, q))
    main = _longest_chain(lines)
    return Network(lines, main, _junctions(lines, jspecs))


def road_mode_with_side_roads(path_lonlat, ways: list[Way], proj: LocalProjection, hm: Heightmap,
                              corridor, structures: bool = True) -> Network:
    """The routed road plus every other drivable road inside the corridor.

    Side roads are clipped where they meet the main road's surface, and their ends there
    are pinned to the main road's height so the junction is seamless.
    """
    net = road_mode(path_lonlat, ways, proj, hm, structures=structures, solve=False)
    main = net.main
    band = main_band(main, extra=0.8, skip_structures=True)
    side, jspecs = _network_lines(corridor, ways, proj, hm, cut_out=band, main=main, structures=structures)
    lines = [main] + side
    solve_heights(lines, main, ground_fn=lambda q: _sample_h(hm, proj, q),
                  osm_crossings=_crossing_lines(ways, proj) if structures and not side else None)
    jspecs = [(pt, rad, [(li + 1, sd) for li, sd in mem]) for pt, rad, mem in jspecs]
    return Network(lines, main, _junctions(lines, jspecs))


def _junctions(lines, jspecs):
    """(point, height, radius) per junction, height taken from the solved (shared) end."""
    out = []
    for pt, rad, mem in jspecs:
        li, side = mem[0]
        out.append((pt, float(lines[li].h[0 if side == 0 else -1]), rad))
    return out


def main_band(ln: RoadLine, extra: float = 0.8, skip_structures: bool = False):
    """Polygon covering the paved road (+extra m each side), following its varying width.

    skip_structures: leave out bridge decks and tunnels (nothing can join the road there;
    roads passing under a bridge or over a tunnel must not be cut and pinned to it).
    """
    xy = np.vstack([ln.xy, ln.xy[:1]]) if ln.closed else ln.xy
    hw = np.concatenate([ln.hw, ln.hw[:1]]) if ln.closed else ln.hw
    st = np.concatenate([ln.st(), ln.st()[:1]]) if ln.closed else ln.st()
    t = tangents(xy, False)
    nrm = np.column_stack([-t[:, 1], t[:, 0]]) * (hw + extra)[:, None]
    left, right = xy + nrm, xy - nrm
    quads = [Polygon([left[i], left[i + 1], right[i + 1], right[i]]) for i in range(len(xy) - 1)
             if not (skip_structures and st[i] > 0 and st[i + 1] > 0)]
    quads = [q if q.is_valid else q.buffer(0) for q in quads]
    disc_ends = [] if ln.closed else [Point(xy[0]).buffer(hw[0] + extra), Point(xy[-1]).buffer(hw[-1] + extra)]
    return unary_union(quads + disc_ends).buffer(0.05)


def _network_lines(poly, ways: list[Way], proj: LocalProjection, hm: Heightmap, cut_out=None,
                   main: RoadLine | None = None, structures: bool = True):
    """OSM ways inside `poly` -> smoothed RoadLines split at junctions, heights pinned.

    cut_out: area removed from every road (the main road's surface in road mode); road ends
    on its border are pinned to `main`'s height.
    """
    region = poly.difference(cut_out) if cut_out is not None else poly
    pregion = prep(region)
    crossings = _crossing_lines(ways, proj) if structures else []
    skip_tunnel = ("building_passage",) if structures else ("yes", "building_passage")
    ways = [w for w in ways if w.tags.get("tunnel") not in skip_tunnel and len(w.coords) >= 2]
    ways_xy = {w.id: proj.fwd_pts(w.coords) for w in ways}
    ppoly = prep(poly)
    ways = [w for w in ways if (ppoly if structures and struct_code(w.tags) else pregion)
            .intersects(LineString(ways_xy[w.id]))]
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
        # A bridge/tunnel crosses the main road at another level, it never joins it: clip it
        # to the corridor only, not to the main road's surface.
        reg = poly if structures and struct_code(tags) else region
        if reg.contains(ls):
            parts = [(xy, ka, kb)]
        else:
            g = ls.intersection(reg)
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
                if k is None or (on_main(pt) and reg is region):
                    k = f"main{free}" if on_main(pt) and reg is region else f"free{free}"
                keys.append(k)
            rs = resample(c, STEP)
            rs = smooth_xy(rs, STEP, 5.0, False) if len(rs) > 4 else rs
            hw = np.full(len(rs), half_width_from_tags(tags))
            kind = tags.get("highway", "road")
            ln = RoadLine(rs, np.zeros(len(rs)), hw, kind=kind, name=tags.get("name", ""), ends=tuple(keys),
                          lit=tags.get("lit") in ("yes", "24/7", "automatic", "sunset-sunrise"))
            ln.h_dem = _sample_h(hm, proj, rs)
            ln.h = smooth_heights(ln.h_dem, ln.s, False)  # provisional; the solver refines it
            code = struct_code(tags) if structures else 0
            if code:
                st = np.full(len(rs), code, np.int8)
                st[0] = st[-1] = 0  # piece ends are the abutments / portals
                ln.struct = st
            lines.append(ln)
    if not lines:
        return [], []

    # Tiny per-class lifts so overlapping ribbons at junctions don't z-fight.
    order = sorted(range(len(lines)), key=lambda i: (PRIORITY.get(lines[i].kind.replace("_link", ""), 0), i))
    for rank, i in enumerate(order):
        lines[i].lift = 0.004 * (rank % 5)

    # Junctions (shared OSM nodes): the solver makes their ends one variable.
    ends: dict = {}
    for li, ln in enumerate(lines):
        for side, key in ((0, ln.ends[0]), (1, ln.ends[1])):
            if not str(key).startswith(("free", "main")):
                ends.setdefault(key, []).append((li, side))
    jspecs = []
    for key, members in ends.items():
        if len(members) < 2:
            continue
        li, side = members[0]
        pt = lines[li].xy[0 if side == 0 else -1]
        rad = max(lines[l].hw[0 if s == 0 else -1] for l, s in members) + 1.0
        jspecs.append((pt.copy(), rad, members))
    return lines, jspecs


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


PAD_LIFT = 0.02  # junction pads sit just above the ribbons they cover


def _line_samples(net: Network, step: float = 1.0, skip_structures: bool = False) -> np.ndarray:
    out = []
    for li, ln in enumerate(net.lines):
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
            np.interp(t, ln.s, h) + ln.lift, np.interp(t, ln.s, hw), np.full(n, float(li)),
        ]))
        st = np.concatenate([ln.st(), ln.st()[:1]]) if ln.closed else ln.st()
        code = np.rint(np.interp(t, ln.s, st.astype(float))) if ln.struct is not None else np.zeros(n)
        out[-1] = np.column_stack([out[-1], code])
    return np.vstack(out) if out else np.zeros((0, 6))


def junction_pads(net: Network, segs: int = 24):
    """Junction pads that follow the roads meeting there (not flat discs).

    Returns a list of (centre_xy, centre_h, rim_xy (segs,2), rim_h (segs,)). Each rim point
    takes the surface height of the road ribbon nearest to it, so on a slope the pad tilts
    with the roads instead of digging into them or floating above them.
    """
    if getattr(net, "_pads", None) is not None:
        return net._pads
    pads = []
    samples = _line_samples(net, 0.5)
    tree = cKDTree(samples[:, :2]) if len(samples) else None
    for xy, hgt, rad in net.junctions:
        ang = np.linspace(0, 2 * math.pi, segs, endpoint=False)
        rim = np.column_stack([xy[0] + rad * np.cos(ang), xy[1] + rad * np.sin(ang)])
        if tree is not None:
            _, idx = tree.query(rim)
            rim_h = samples[idx, 2]
            # never let the rim drift far from the junction height (corners between roads)
            rim_h = np.clip(rim_h, hgt - 0.12 * rad, hgt + 0.12 * rad)
        else:
            rim_h = np.full(segs, hgt)
        centre_h = float(np.mean(rim_h) * 0.5 + hgt * 0.5)
        pads.append((np.asarray(xy, float), centre_h + PAD_LIFT, rim, rim_h + PAD_LIFT))
    net._pads = pads
    return pads


def pad_height(pad, pts: np.ndarray) -> np.ndarray:
    """Pad surface height at points (fan interpolation: angle sector x radius)."""
    c, ch, rim, rh = pad
    d = pts - c
    rad = np.linalg.norm(rim[0] - c)
    segs = len(rim)
    a = (np.arctan2(d[:, 1], d[:, 0]) % (2 * math.pi)) / (2 * math.pi) * segs
    i0 = np.floor(a).astype(int) % segs
    f = a - np.floor(a)
    edge = rh[i0] * (1 - f) + rh[(i0 + 1) % segs] * f
    t = np.clip(np.linalg.norm(d, axis=1) / max(rad, 1e-6), 0, 1)
    return ch * (1 - t) + edge * t


def road_samples(net: Network, step: float = 1.0):
    """Dense samples (x, y, h, hw, road_id, struct) along every line and over every junction pad.

    struct: 0 = road (terrain is flattened under it), 1 = bridge deck (terrain is only capped
    below the deck), 2 = tunnel (terrain ignores it).
    """
    out = [_line_samples(net, step)]
    for pi, pad in enumerate(junction_pads(net)):
        c, _, rim, _ = pad
        rad = np.linalg.norm(rim[0] - c)
        g = np.arange(-rad, rad + 1e-6, 1.0)
        gx, gy = np.meshgrid(g, g)
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        pts = pts[np.linalg.norm(pts, axis=1) <= rad] + c
        if len(pts):
            out.append(np.column_stack([pts, pad_height(pad, pts) - PAD_LIFT, np.full(len(pts), 0.6),
                                        np.full(len(pts), 1e6 + pi), np.zeros(len(pts))]))
    return np.vstack(out)


def as_shapely(net: Network, extra: float = 0.0):
    """Union of all road surfaces (+extra metres) as a shapely geometry."""
    from shapely.ops import unary_union

    geoms = []
    for ln in net.lines:
        coords = np.vstack([ln.xy, ln.xy[:1]]) if ln.closed else ln.xy
        geoms.append(LineString(coords).buffer(float(np.max(ln.hw)) + extra, cap_style="flat" if not ln.closed else "round"))
    return unary_union(geoms)

