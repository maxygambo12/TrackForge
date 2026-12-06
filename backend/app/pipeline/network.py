"""Turn OSM ways (+ a drawn path or area) into smoothed 3D road centerlines."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
import shapely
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


def road_ranks(net) -> np.ndarray:
    """Importance of each line (the main road first, then by class; a _link below its road,
    ties broken by index): where two roads merge, the less important one gives way."""
    r = []
    for li, ln in enumerate(net.lines):
        if ln is net.main:
            r.append(1e9)
            continue
        kind = ln.kind
        r.append(PRIORITY.get(kind.replace("_link", ""), 0) * 100 - (50 if kind.endswith("_link") else 0) - li * 1e-6)
    return np.array(r)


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
    lanes: np.ndarray | None = None  # per point: number of lanes (markings), default 2
    oneway: np.ndarray | None = None  # per point: one-way carriageway (no centre line)
    speed: np.ndarray | None = None  # per point: posted speed limit (NaN unknown), in speed_unit
    speed_unit: str = "km/h"
    unpaved: np.ndarray | None = None  # per point: dirt / gravel surface (OSM surface=*)
    s: np.ndarray = field(init=False)

    def __post_init__(self):
        self.s = cumlen(np.vstack([self.xy, self.xy[:1]]) if self.closed else self.xy)

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def st(self) -> np.ndarray:
        return self.struct if self.struct is not None else np.zeros(len(self.xy), np.int8)

    def lane_keys(self) -> np.ndarray:
        """Per point (lanes, oneway) packed as lanes * 2 + oneway: selects the road marking."""
        n = np.full(len(self.xy), 2) if self.lanes is None else np.asarray(self.lanes, int)
        o = np.zeros(len(self.xy), int) if self.oneway is None else np.asarray(self.oneway, int)
        k = np.clip(n, 1, MAX_LANES) * 2 + o
        if self.unpaved is not None:
            k = np.where(np.asarray(self.unpaved, bool), UNPAVED_KEY, k)  # dirt: no markings
        return k

    def p3(self) -> np.ndarray:
        return np.column_stack([self.xy, self.h + self.lift])


@dataclass
class Network:
    lines: list[RoadLine]
    main: RoadLine  # the line used for spawns, timing, AI and cameras
    junctions: list[tuple[np.ndarray, float, float]]  # (xy, height, radius)


MAX_LANES = 6


def parse_maxspeed(v) -> tuple[float, str] | None:
    """OSM maxspeed -> (number, "km/h" | "mph"); None for "none", "signals", zones like
    "FR:urban" and anything else without a number."""
    if v is None:
        return None
    t = str(v).split(";")[0].strip().lower()
    unit = "mph" if "mph" in t else "km/h"
    num = "".join(ch for ch in t.replace("mph", "").replace("km/h", "") if ch.isdigit() or ch == ".")
    try:
        x = float(num)
    except ValueError:
        return None
    return (x, unit) if 3 <= x <= 160 else None


# implicit limits: OSM codes like "FR:rural" (in maxspeed, maxspeed:type, source:maxspeed or
# zone:maxspeed) -> the country's statutory default
_K, _M = "km/h", "mph"
IMPLICIT_SPEEDS = {
    "AT": {"urban": (50, _K), "rural": (100, _K), "trunk": (100, _K), "motorway": (130, _K)},
    "BE": {"urban": (50, _K), "motorway": (120, _K)}, "BE-VLG": {"rural": (70, _K)}, "BE-WAL": {"rural": (90, _K)},
    "BE-BRU": {"urban": (30, _K), "rural": (70, _K)},
    "CH": {"urban": (50, _K), "rural": (80, _K), "trunk": (100, _K), "motorway": (120, _K)},
    "CZ": {"urban": (50, _K), "rural": (90, _K), "trunk": (110, _K), "motorway": (130, _K)},
    "DE": {"urban": (50, _K), "rural": (100, _K)},
    "DK": {"urban": (50, _K), "rural": (80, _K), "motorway": (130, _K)},
    "ES": {"urban": (50, _K), "rural": (90, _K), "trunk": (100, _K), "motorway": (120, _K)},
    "FI": {"urban": (50, _K), "rural": (80, _K), "motorway": (120, _K)},
    "FR": {"urban": (50, _K), "rural": (80, _K), "trunk": (110, _K), "motorway": (130, _K)},
    "GB": {"nsl_single": (60, _M), "nsl_dual": (70, _M), "motorway": (70, _M), "nsl_restricted": (30, _M)},
    "GR": {"urban": (50, _K), "rural": (90, _K), "motorway": (130, _K)},
    "HR": {"urban": (50, _K), "rural": (90, _K), "motorway": (130, _K)},
    "HU": {"urban": (50, _K), "rural": (90, _K), "trunk": (110, _K), "motorway": (130, _K)},
    "IE": {"urban": (50, _K), "rural": (80, _K), "national": (100, _K), "motorway": (120, _K)},
    "IT": {"urban": (50, _K), "rural": (90, _K), "trunk": (110, _K), "motorway": (130, _K)},
    "LU": {"urban": (50, _K), "rural": (90, _K), "motorway": (130, _K)},
    "NL": {"urban": (50, _K), "rural": (80, _K), "motorway": (100, _K)},
    "NO": {"urban": (50, _K), "rural": (80, _K)},
    "PL": {"urban": (50, _K), "rural": (90, _K), "expressway": (120, _K), "motorway": (140, _K)},
    "PT": {"urban": (50, _K), "rural": (90, _K), "trunk": (100, _K), "motorway": (120, _K)},
    "RO": {"urban": (50, _K), "rural": (90, _K), "trunk": (100, _K), "motorway": (130, _K)},
    "RU": {"urban": (60, _K), "rural": (90, _K), "motorway": (110, _K)},
    "SE": {"urban": (50, _K), "rural": (70, _K), "motorway": (110, _K)},
    "SI": {"urban": (50, _K), "rural": (90, _K), "trunk": (110, _K), "motorway": (130, _K)},
    "SK": {"urban": (50, _K), "rural": (90, _K), "motorway": (130, _K)},
    "UA": {"urban": (50, _K), "rural": (90, _K), "motorway": (130, _K)},
}


def _implicit_speed(code) -> tuple[float, str] | None:
    """"FR:rural" / "BE-VLG:rural" / "GB:nsl_single" -> (number, unit), or None."""
    if not code or ":" not in str(code):
        return None
    region, kind = str(code).split(";")[0].strip().split(":", 1)
    kind = kind.strip().lower()
    for key in (region.upper(), region.upper().split("-")[0]):
        hit = IMPLICIT_SPEEDS.get(key, {}).get(kind)
        if hit:
            return float(hit[0]), hit[1]
    return None


def speed_from_tags(tags: dict) -> tuple[float, str] | None:
    """A way's speed limit: maxspeed as a number, else the statutory default its codes imply
    (maxspeed=FR:rural, maxspeed:type / source:maxspeed / zone:maxspeed=DE:urban, ...)."""
    v = tags.get("maxspeed")
    got = parse_maxspeed(v) or _implicit_speed(v)
    if got:
        return got
    for k in ("maxspeed:type", "source:maxspeed", "zone:maxspeed"):
        got = _implicit_speed(tags.get(k))
        if got:
            return got
        if tags.get(k) and ":zone" in str(tags[k]).lower():  # e.g. DE:zone30
            got = parse_maxspeed(tags[k])
            if got:
                return got
    return None


def is_oneway(tags: dict) -> bool:
    """OSM one-way (motorways and roundabouts are one-way unless tagged otherwise)."""
    ow = tags.get("oneway")
    if ow in ("yes", "1", "true", "-1"):
        return True
    if ow in ("no", "0", "false"):
        return False
    return tags.get("highway") in ("motorway", "motorway_link") or tags.get("junction") in ("roundabout", "circular")


def _tag_width(tags: dict) -> float | None:
    if "width" not in tags:
        return None
    try:
        return float(str(tags["width"]).split(";")[0].replace("m", "").strip())
    except ValueError:
        return None


UNPAVED_KEY = 99  # lane key of dirt / gravel surface (its own material and physics)
UNPAVED = {"unpaved", "gravel", "fine_gravel", "dirt", "ground", "compacted", "earth", "mud", "sand", "grass",
           "pebblestone", "rock", "woodchips", "grass_paver"}


def is_unpaved(tags: dict) -> bool:
    """Dirt or gravel road (OSM surface=*, or a track graded rougher than grade1)."""
    s = str(tags.get("surface", "")).split(";")[0].strip()
    if s:
        return s in UNPAVED
    return tags.get("highway") == "track" and tags.get("tracktype") not in (None, "grade1")


def lanes_from_tags(tags: dict) -> int:
    """Number of lanes of this carriageway (lanes=*, else from width=*, else typical)."""
    try:
        n = int(str(tags.get("lanes", "")).split(";")[0])
        if n > 0:
            return n  # markings cap at MAX_LANES (lane_keys); the width does not
    except ValueError:
        pass
    w = _tag_width(tags)
    if w is not None:
        return max(1, int(round(w / LANE_W)))
    hw_type = tags.get("highway", "road")
    if hw_type.endswith("_link"):
        return 1
    if is_oneway(tags):
        return 2 if hw_type in ("motorway", "trunk") else 1
    return DEFAULT_LANES.get(hw_type, 2)


def half_width_from_tags(tags: dict) -> float:
    w = _tag_width(tags)
    if w is None:
        w = lanes_from_tags(tags) * LANE_W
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


def _match_ways(ways_xy: list[np.ndarray], pts: np.ndarray, tang: np.ndarray | None, max_d: float = 20.0,
                min_align: float = 0.8) -> np.ndarray:
    """Index of the nearest way running in the same direction as the path at each point
    (-1 if none within max_d). With tang=None any direction counts."""
    out = np.full(len(pts), -1)
    best = np.full(len(pts), np.inf)
    for wi, xy in enumerate(ways_xy):
        a, b = xy[:-1], xy[1:]
        ab = b - a
        seg_len = np.maximum(np.linalg.norm(ab, axis=1), 1e-9)
        u = ab / seg_len[:, None]
        for i0 in range(0, len(pts), 2048):
            p = pts[i0:i0 + 2048, None, :]
            t = np.clip(((p - a) * ab).sum(-1) / seg_len ** 2, 0, 1)
            d = np.linalg.norm(p - (a + ab * t[..., None]), axis=-1)
            if tang is not None:
                align = np.abs((tang[i0:i0 + 2048, None, :] * u[None]).sum(-1))
                d = np.where(align > min_align, d, np.inf)
            j = d.argmin(1)
            dm = d[np.arange(len(j)), j]
            sel = (dm < best[i0:i0 + 2048]) & (dm < max_d)
            best[i0:i0 + 2048][sel] = dm[sel]
            out[i0:i0 + 2048][sel] = wi
    return out


def _clean_runs(v: np.ndarray, min_run: int, closed: bool = False) -> np.ndarray:
    """Merge runs of equal values shorter than min_run into their longer neighbour."""
    v = np.asarray(v).copy()
    for _ in range(20):
        cuts = np.nonzero(np.diff(v))[0] + 1
        bounds = np.concatenate([[0], cuts, [len(v)]])
        lens = np.diff(bounds)
        if len(lens) <= 1 or lens.min() >= min_run:
            break
        k = int(np.argmin(lens))
        a, b = bounds[k], bounds[k + 1]
        left = v[a - 1] if a > 0 else None
        right = v[b] if b < len(v) else None
        if left is None or (right is not None and lens[k + 1] > lens[k - 1]):
            v[a:b] = right
        else:
            v[a:b] = left
    return v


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

    # width, lanes and one-way from the OSM way the route actually drives on: the nearest way
    # running in the same direction (a crossing road at a junction must not change them)
    vw = [w for w in ways if len(w.coords) >= 2]
    wxy = [proj.fwd_pts(w.coords) for w in vw]
    match = _match_ways(wxy, xy, tangents(xy, closed)) if vw else np.full(len(xy), -1)
    if vw and (match < 0).any():
        loose = _match_ways(wxy, xy[match < 0], None)
        match[match < 0] = loose
    if (match >= 0).any():
        idx = np.arange(len(xy))
        good = match >= 0
        match = match[np.clip(np.interp(idx, idx[good], idx[good]).round().astype(int), 0, len(xy) - 1)]
        tags = [vw[m].tags for m in match]
        hw = np.array([half_width_from_tags(t) for t in tags])
        key = np.array([min(lanes_from_tags(t), MAX_LANES) * 2 + int(is_oneway(t)) for t in tags])
        sp = [speed_from_tags(t) for t in tags]
        unp = np.array([int(is_unpaved(t)) for t in tags])
    else:
        hw, key = np.full(len(xy), 3.5), np.full(len(xy), 4)
        sp = [None] * len(xy)
        unp = np.zeros(len(xy), int)
    units = [u for v in sp if v for u in [v[1]]]
    speed_unit = max(set(units), key=units.count) if units else "km/h"
    speed = _clean_runs(np.array([v[0] if v and v[1] == speed_unit else -1.0 for v in sp]), int(100 / STEP), closed)
    speed = np.where(speed < 0, np.nan, speed)
    key = _clean_runs(key, int(60 / STEP), closed)  # lane changes: no blips shorter than 60 m
    unp = _clean_runs(unp, int(60 / STEP), closed).astype(bool)
    # widths change gently (no steps in the ribbon)
    hw = moving_average(_median(hw, 25), 31, closed)

    lit_ways = [(proj.fwd_pts(w.coords), 1.0 if w.tags.get("lit") in ("yes", "24/7", "automatic") else 0.0)
                for w in ways if len(w.coords) >= 2]
    lit_frac = np.nanmean(_nearest_way_hw(lit_ways, xy[::10], max_d=15.0)) if lit_ways else 0.0
    line = RoadLine(xy, np.zeros(len(xy)), hw, closed=closed, kind="main", lit=bool(lit_frac > 0.5),
                    lanes=key // 2, oneway=(key % 2).astype(bool), speed=speed, speed_unit=speed_unit,
                    unpaved=unp)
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
    _bury_dead_end_tunnels(lines)
    return Network(lines, main, _junctions(lines, jspecs))


CARRIAGEWAY_KINDS = {"motorway", "trunk", "primary", "secondary", "tertiary"}


def _carriageway_filter(main: RoadLine, max_d: float = 60.0):
    """keep(xy, tags): is this piece the other carriageway of a divided road the route is on
    (one-way, major, running alongside within max_d m, and not the route's own carriageway)?"""
    mtree = cKDTree(main.xy)
    mt = tangents(main.xy, main.closed)

    def keep(xy, tags):
        if not is_oneway(tags) or tags.get("highway") not in CARRIAGEWAY_KINDS or len(xy) < 2:
            return False
        q = resample(xy, 5.0)
        d, j = mtree.query(q)
        along = np.abs((tangents(q, False) * mt[j]).sum(1)) > 0.9
        return bool(np.median(d) <= max_d and np.median(d) > 3.0 and (along & (d <= max_d)).mean() > 0.6)
    return keep


def road_mode_with_side_roads(path_lonlat, ways: list[Way], proj: LocalProjection, hm: Heightmap,
                              corridor, structures: bool = True, carriageways_only: bool = False) -> Network:
    """The routed road plus every other drivable road inside the corridor.

    Side roads are clipped where they meet the main road's surface, and their ends there
    are pinned to the main road's height so the junction is seamless.
    carriageways_only: just the other carriageway(s) of divided roads the route drives on
    (so a dual carriageway is complete even without side roads).
    """
    net = road_mode(path_lonlat, ways, proj, hm, structures=structures, solve=False)
    main = net.main
    band = main_band(main, extra=0.8, skip_structures=True)
    deck = main_band(main, extra=0.8, only_structures=True) if structures else None
    side, jspecs = _network_lines(corridor, ways, proj, hm, cut_out=band, main=main, structures=structures,
                                  cut_struct=deck, keep=_carriageway_filter(main) if carriageways_only else None)
    lines = [main] + side
    solve_heights(lines, main, ground_fn=lambda q: _sample_h(hm, proj, q),
                  osm_crossings=_crossing_lines(ways, proj) if structures and (carriageways_only or not side) else None)
    jspecs = [(pt, rad, [(li + 1, sd) for li, sd in mem]) for pt, rad, mem in jspecs]
    _bury_dead_end_tunnels(lines)
    return Network(lines, main, _junctions(lines, jspecs) + _main_join_pads(side))


def _main_join_pads(side: list[RoadLine], back: float = 1.0):
    """A pad where each side road meets the main road. The side road stops on the main road's
    shoulder; the pad covers that strip and the corners. Its centre sits `back` m up the side
    road so it reaches over the main road's edge line but not out to its centre line."""
    out = []
    for ln in side:
        for sd, key in enumerate(ln.ends):
            if not str(key).startswith("main") or ln.length < 2 * back:
                continue
            s = back if sd == 0 else ln.length - back
            pt = np.array([np.interp(s, ln.s[: len(ln.xy)], ln.xy[:, 0]), np.interp(s, ln.s[: len(ln.xy)], ln.xy[:, 1])])
            h = float(np.interp(s, ln.s[: len(ln.h)], ln.h))
            out.append((pt, h, float(ln.hw.max()) + SHOULDER))
    return out


def _bury_dead_end_tunnels(lines, depth: float = 3.0):
    """A tunnel that stops without meeting another road (an underground car park, or cut off
    at the edge of the selection) ends underground, not at a portal: its last sample would
    otherwise make the terrain dig a pit down to it. Judged by the solved height: more than
    `depth` m under the natural ground. Real portals at dead ends are near ground level."""
    count: dict = {}
    for ln in lines:
        for key in ln.ends:
            count[key] = count.get(key, 0) + 1
    for ln in lines:
        st = ln.struct
        if st is None or len(st) < 2 or ln.h_dem is None or ln.closed:
            continue
        for side, key in enumerate(ln.ends):
            e, nb = (0, 1) if side == 0 else (-1, -2)
            if st[e] == 0 and st[nb] == 2 and count.get(key, 0) <= 1 and ln.h[e] < ln.h_dem[e] - depth:
                st[e] = 2


def _junctions(lines, jspecs):
    """(point, height, radius) per junction, height taken from the solved (shared) end."""
    out = []
    for pt, rad, mem in jspecs:
        li, side = mem[0]
        out.append((pt, float(lines[li].h[0 if side == 0 else -1]), rad))
    return out


def main_band(ln: RoadLine, extra: float = 0.8, skip_structures: bool = False, only_structures: bool = False):
    """Polygon covering the paved road (+extra m each side), following its varying width.

    skip_structures: leave out bridge decks and tunnels (nothing can join the road there;
    roads passing under a bridge or over a tunnel must not be cut and pinned to it).
    only_structures: just the bridge decks and tunnels (None if there are none).
    """
    xy = np.vstack([ln.xy, ln.xy[:1]]) if ln.closed else ln.xy
    hw = np.concatenate([ln.hw, ln.hw[:1]]) if ln.closed else ln.hw
    st = np.concatenate([ln.st(), ln.st()[:1]]) if ln.closed else ln.st()
    t = tangents(xy, False)
    nrm = np.column_stack([-t[:, 1], t[:, 0]]) * (hw + extra)[:, None]
    left, right = xy + nrm, xy - nrm
    deck = (st[:-1] > 0) & (st[1:] > 0)
    keep = ~deck if skip_structures else deck if only_structures else np.ones(len(deck), bool)
    quads = [Polygon([left[i], left[i + 1], right[i + 1], right[i]]) for i in np.nonzero(keep)[0]]
    quads = [q if q.is_valid else q.buffer(0) for q in quads]
    if only_structures:
        return unary_union(quads).buffer(0.05) if quads else None
    disc_ends = [] if ln.closed else [Point(xy[0]).buffer(hw[0] + extra), Point(xy[-1]).buffer(hw[-1] + extra)]
    return unary_union(quads + disc_ends).buffer(0.05)


def _network_lines(poly, ways: list[Way], proj: LocalProjection, hm: Heightmap, cut_out=None,
                   main: RoadLine | None = None, structures: bool = True, cut_struct=None, keep=None):
    """OSM ways inside `poly` -> smoothed RoadLines split at junctions, heights pinned.

    cut_out: area removed from ordinary roads (the main road's surface at ground level in road
    mode); cut_struct: area removed from bridges/tunnels (the main road's own decks and
    tunnels: the same structure, which must not be built twice). Road ends on either border
    are pinned to `main`'s height. keep(xy, tags): optional filter on whole OSM ways.
    """
    region = poly.difference(cut_out) if cut_out is not None else poly
    pregion = prep(region)
    region_s = poly.difference(cut_struct) if cut_struct is not None else poly
    _lazy: dict = {}

    def cut_all():
        if "cut" not in _lazy:
            parts = [g for g in (cut_out, cut_struct) if g is not None]
            _lazy["cut"] = unary_union(parts) if parts else None
        return _lazy["cut"]

    def region_all():
        if "reg" not in _lazy:
            _lazy["reg"] = poly.difference(cut_all()) if cut_all() is not None else poly
        return _lazy["reg"]

    if cut_struct is not None and main is not None:
        _mtree, _mt = cKDTree(main.xy), tangents(main.xy, main.closed)

    def runs_along_deck(xy) -> bool:
        """Does this ordinary way run along the main road over its deck / tunnel (rather than
        cross under / over it)?"""
        if cut_struct is None or main is None:
            return False
        q = resample(xy, 2.0)
        inside = shapely.contains_xy(cut_struct, q[:, 0], q[:, 1])
        if inside.sum() < 3:
            return False
        _, j = _mtree.query(q[inside])
        along = np.abs((tangents(q, False)[inside] * _mt[j]).sum(1)) > 0.9
        return bool(along.mean() > 0.8)
    crossings = _crossing_lines(ways, proj) if structures else []
    skip_tunnel = ("building_passage",) if structures else ("yes", "building_passage")
    ways = [w for w in ways if w.tags.get("tunnel") not in skip_tunnel and len(w.coords) >= 2]
    ways_xy = {w.id: proj.fwd_pts(w.coords) for w in ways}
    if keep is not None:
        ways = [w for w in ways if keep(ways_xy[w.id], w.tags)]
    pregion_s = prep(region_s)
    ways = [w for w in ways if (pregion_s if structures and struct_code(w.tags) else pregion)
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

    def on_border(area):
        return (lambda pt: area.distance(Point(pt)) < 0.5) if area is not None else (lambda pt: False)
    lines: list[RoadLine] = []
    free = 0
    for xy, tags, ka, kb in pieces:
        ls = LineString(xy)
        # A bridge/tunnel crosses the main road's ground-level parts at another level, it never
        # joins them: it is only cut where it is the main road's own deck / tunnel.
        is_struct = bool(structures and struct_code(tags))
        reg = region_s if is_struct else region
        on_main = on_border(cut_struct if is_struct else cut_out)
        if not is_struct and runs_along_deck(xy):
            # the main road's own street continuing onto its deck (OSM's bridge starts a little
            # later than the route's): the same surface, cut it like the deck itself
            reg, on_main = region_all(), on_border(cut_all())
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
                if k is None or on_main(pt):
                    k = f"main{free}" if on_main(pt) else f"free{free}"
                keys.append(k)
            rs = resample(c, STEP)
            rs = smooth_xy(rs, STEP, 5.0, False) if len(rs) > 4 else rs
            hw = np.full(len(rs), half_width_from_tags(tags))
            kind = tags.get("highway", "road")
            ln = RoadLine(rs, np.zeros(len(rs)), hw, kind=kind, name=tags.get("name", ""), ends=tuple(keys),
                          lit=tags.get("lit") in ("yes", "24/7", "automatic", "sunset-sunrise"),
                          lanes=np.full(len(rs), lanes_from_tags(tags)), oneway=np.full(len(rs), is_oneway(tags)),
                          speed=np.full(len(rs), (speed_from_tags(tags) or (np.nan,))[0]),
                          speed_unit=(speed_from_tags(tags) or (0, "km/h"))[1],
                          unpaved=np.full(len(rs), is_unpaved(tags)))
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
        lines[i].lift = LANE_LIFT * (rank % 4)  # at most 4.5 mm: a car feels bigger steps

    # Junctions (shared OSM nodes): the solver makes their ends one variable.
    ends: dict = {}
    for li, ln in enumerate(lines):
        for side, key in ((0, ln.ends[0]), (1, ln.ends[1])):
            if not str(key).startswith(("free", "main")):
                ends.setdefault(key, []).append((li, side))
    # A piece end is a portal / abutment (ground level) only where the structure meets ordinary
    # road. Where every road at a junction is the same structure (tunnels meeting underground,
    # a bridge made of several OSM ways) the end is inside it: pulling it to the elevation data
    # would drag the structure to the hill surface above / the valley floor below.
    def code(li):
        st = lines[li].struct
        return int(st.max()) if st is not None and len(st) else 0

    for key, members in ends.items():
        codes = {code(li) for li, _ in members}
        if len(members) >= 2 and len(codes) == 1 and 0 not in codes:
            for li, side in members:
                lines[li].struct[0 if side == 0 else -1] = code(li)
    if main is not None:  # a structure joining the main road's own deck / tunnel: inside it too
        mtree, mst = cKDTree(main.xy), main.st()
        for li, ln in enumerate(lines):
            for side, key in enumerate(ln.ends):
                if str(key).startswith("main") and code(li):
                    j = int(mtree.query(ln.xy[0 if side == 0 else -1])[1])
                    if mst[j] == code(li):
                        ln.struct[0 if side == 0 else -1] = mst[j]

    jspecs = []
    for key, members in ends.items():
        if len(members) < 2:
            continue
        li, side = members[0]
        pt = lines[li].xy[0 if side == 0 else -1]
        rad = max(lines[l].hw[0 if s == 0 else -1] for l, s in members) + SHOULDER + 0.5  # cover shoulders too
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


SHOULDER = 1.5  # m each side, beyond the paved lanes
SHOULDER_DROP = 0.04  # shoulders fall this much from the lane edge to their outer edge
LANE_LIFT = 0.0015  # per-rank lift between overlapping ribbons (stops z-fighting)
# Junction pads rise out of the road: the rim sits just under the surface it covers (lane or
# shoulder) and the centre just above every ribbon, so the drivable top surface has no lip.
PAD_RIM_SINK = 0.005
PAD_CENTRE_LIFT = 0.012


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
        # outward direction at an open line's two end samples (the ribbon stops square there)
        out_dir = np.zeros((n, 2))
        if not ln.closed and len(xy) >= 2:
            for row, a, b in ((0, xy[0], xy[1]), (n - 1, xy[-1], xy[-2])):
                v = a - b
                out_dir[row] = v / max(np.linalg.norm(v), 1e-9)
        out[-1] = np.column_stack([out[-1], code, out_dir])
    return np.vstack(out) if out else np.zeros((0, 8))


def junction_pads(net: Network, segs: int = 64, top_fn=None):
    """Junction pads that follow the roads meeting there (not flat discs).

    Returns a list of (centre_xy, centre_h, rim_xy (segs,2), rim_h (segs,)). Where a rim point
    lies on a lane or shoulder it sits PAD_RIM_SINK under that surface; the centre sits
    PAD_CENTRE_LIFT above the junction. The pad therefore rises out of the road with no edge
    to drive over, and tilts with the roads on a slope. Rim points over open ground (corners
    between roads) take the height of the nearest road.

    top_fn(pts, ref_h) -> drivable surface height (NaN off-road): the finished road meshes,
    once they exist. Without it the ribbons are modelled (good enough for shaping terrain);
    with it the result replaces the cached pads.
    """
    if top_fn is None and getattr(net, "_pads", None) is not None:
        return net._pads
    pads = []
    surf = road_surface(net)
    for xy, hgt, rad in net.junctions:
        ang = np.linspace(0, 2 * math.pi, segs, endpoint=False)
        rim = np.column_stack([xy[0] + rad * np.cos(ang), xy[1] + rad * np.sin(ang)])
        if len(surf.samples):
            _, idx = surf.tree.query(rim)
            # over open ground: nearest road's height, never far from the junction's
            rim_h = np.clip(surf.samples[idx, 2], hgt - 0.12 * rad, hgt + 0.12 * rad)
            top = (top_fn or surf.top)(rim, np.full(segs, hgt))
            ok = np.isfinite(top)
            rim_h[ok] = np.clip(top[ok], hgt - 0.12 * rad, hgt + 0.12 * rad) - PAD_RIM_SINK
            if ok.any() and not ok.all():
                # open-ground stretches of rim blend between the road-covered points either
                # side (going round the circle), so the pad edge stays smooth there
                k = np.nonzero(ok)[0]
                ang_k = np.concatenate([k - segs, k, k + segs])
                rim_h[~ok] = np.interp(np.nonzero(~ok)[0], ang_k, np.tile(rim_h[k], 3))
            # the rim edges between points must stay under any road they pass over too: probe
            # along each edge and lower both its ends below what's there
            nxt = np.roll(rim, -1, axis=0)
            fr = np.array([0.25, 0.5, 0.75])
            probe = (rim[:, None, :] * (1 - fr)[None, :, None] + nxt[:, None, :] * fr[None, :, None]).reshape(-1, 2)
            under = (top_fn or surf.top)(probe, np.full(len(probe), hgt)).reshape(segs, len(fr))
            cap = np.where(np.isfinite(under), under, np.inf).min(axis=1) - PAD_RIM_SINK
            has = np.isfinite(cap)
            rim_h[has] = np.minimum(rim_h[has], cap[has])
            nh = np.roll(has, 1)
            rim_h[nh] = np.minimum(rim_h[nh], np.roll(cap, 1)[nh])
        else:
            rim_h = np.full(segs, hgt)
        pads.append((np.asarray(xy, float), float(hgt) + PAD_CENTRE_LIFT, rim, rim_h))
    # Pads of nearby junctions overlap: tuck each rim under the other pads too (a few passes,
    # since lowering one rim lowers that pad's surface under its neighbours' rims).
    if len(pads) > 1:
        centres = np.array([p[0] for p in pads])
        rads = np.array([np.linalg.norm(p[2][0] - p[0]) for p in pads])
        ctree = cKDTree(centres)
        for _ in range(3):
            for i, (c, ch, rim, rh) in enumerate(pads):
                for j in ctree.query_ball_point(c, rads[i] + rads.max()):
                    if j == i:
                        continue
                    # + one rim chord: the edge from a point inside to its neighbour just
                    # outside crosses the other pad too
                    chord = 2 * math.pi * rads[i] / len(rim)
                    inside = np.linalg.norm(rim - centres[j], axis=1) < rads[j] + chord
                    if inside.any():
                        other = pad_height(pads[j], rim[inside]) - PAD_RIM_SINK
                        rh[inside] = np.minimum(rh[inside], other)
    net._pads = pads
    return pads


class RoadSurface:
    """Height of the drivable ribbons (lanes + sloping shoulders) at arbitrary points.

    Built from centreline samples carrying their tangent and grade, so the cross-section
    through a point is evaluated exactly even on a slope. Shoulders are modelled tucked
    under the roads they overlap, as build_roads will build them.
    """

    # sample columns
    X, Y, Z, HW, LID, TX, TY, GRADE, ST, LEN, ZL, ZR = range(12)

    def __init__(self, net: Network, step: float = 0.5):
        self.step = step
        rows, self.ranges = [], []
        for li, ln in enumerate(net.lines):
            n = max(2, int(ln.length / step) + 1)
            t = np.linspace(0, ln.length, n)
            xy = np.vstack([ln.xy, ln.xy[:1]]) if ln.closed else ln.xy
            h = np.concatenate([ln.h, ln.h[:1]]) if ln.closed else ln.h
            hw = np.concatenate([ln.hw, ln.hw[:1]]) if ln.closed else ln.hw
            x, y = np.interp(t, ln.s, xy[:, 0]), np.interp(t, ln.s, xy[:, 1])
            z = np.interp(t, ln.s, h) + ln.lift
            tx, ty = np.gradient(x), np.gradient(y)
            norm = np.maximum(np.hypot(tx, ty), 1e-9)
            grade = np.gradient(z) / np.maximum(np.gradient(t), 1e-9)
            # length of an open line (where its ribbon stops); closed loops never stop
            length = np.full(n, np.inf if ln.closed else ln.length)
            start = self.ranges[-1][1] if self.ranges else 0
            self.ranges.append((start, start + n, t))
            rows.append(np.column_stack([x, y, z, np.interp(t, ln.s, hw), np.full(n, float(li)),
                                         tx / norm, ty / norm, grade, t, length,
                                         z - SHOULDER_DROP, z - SHOULDER_DROP]))
        self.samples = np.vstack(rows) if rows else np.zeros((0, 12))
        self.tree = cKDTree(self.samples[:, :2]) if len(self.samples) else None
        self.reach = float(self.samples[:, self.HW].max()) + SHOULDER if len(self.samples) else 0.0
        self._others: dict = {}
        if len(net.lines) > 1:
            self._tuck_shoulders(net)

    def near_others(self, li: int, pts: np.ndarray, extra: float = 0.5, k: int = 8) -> np.ndarray:
        """Mask of pts (belonging to line li) lying on another road's lanes/shoulders, give or
        take `extra` m. Cheap: roads only overlap where they come close, so everything else
        can skip the surface queries."""
        if li not in self._others:
            a, b, _ = self.ranges[li]
            own = self.samples[a:b:4]
            near = self.tree.query_ball_point(own[:, :2], float(own[:, self.HW].max()) + SHOULDER + self.reach + 2.0)
            idx = np.unique(np.concatenate([np.asarray(n, int) for n in near])) if len(near) else np.zeros(0, int)
            idx = idx[self.samples[idx, self.LID] != li]
            self._others[li] = (cKDTree(self.samples[idx, :2]), self.samples[idx, self.HW]) if len(idx) else None
        other = self._others[li]
        if other is None or not len(pts):
            return np.zeros(len(pts), bool)
        tree, hw = other
        k = min(k, len(hw))
        d, i = tree.query(pts, k=k, distance_upper_bound=self.reach + extra)
        d, i = d.reshape(len(pts), k), i.reshape(len(pts), k)
        ok = np.isfinite(d)
        return (ok & (d <= np.where(ok, hw[np.where(ok, i, 0)], 0.0) + SHOULDER + extra)).any(axis=1)

    def _tuck_shoulders(self, net: Network, passes: int = 2):
        """Model each shoulder's outer edge as it will be built: tucked under the other roads
        (as tucked themselves; hence a couple of passes). Only where another road comes close
        enough to overlap; elsewhere the nominal slope stands."""
        S = self.samples
        L = np.column_stack([-S[:, self.TY], S[:, self.TX]]) * (S[:, self.HW] + SHOULDER)[:, None]
        for col, sign in ((self.ZL, 1.0), (self.ZR, -1.0)):
            outer = S[:, :2] + sign * L
            cand = np.concatenate([np.arange(a, b)[self.near_others(li, outer[a:b])]
                                   for li, (a, b, _) in enumerate(self.ranges)])
            for _ in range(passes):
                S[cand, col] = self.tuck(outer[cand], S[cand, col], S[cand, self.LID])

    def top(self, pts: np.ndarray, ref_h: np.ndarray, exclude=None, tol: float = 1.5,
            beyond: float = 0.0, k: int = 128, chunk: int = 2048, shoulders: bool = True) -> np.ndarray:
        """Highest ribbon surface at each point (NaN where no ribbon covers it). Only roads
        within `tol` m of ref_h count (not a bridge overhead); `exclude` skips a line (one id,
        or one per point). beyond > 0 also counts points up to that far past a shoulder,
        continuing its slope. shoulders=False: the lanes only."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        ref_h = np.broadcast_to(np.asarray(ref_h, float), (len(pts),))
        excl = None if exclude is None else np.broadcast_to(np.asarray(exclude, float), (len(pts),))
        if len(pts) > chunk:
            return np.concatenate([self.top(pts[i:i + chunk], ref_h[i:i + chunk],
                                            None if excl is None else excl[i:i + chunk], tol, beyond, k, chunk,
                                            shoulders)
                                   for i in range(0, len(pts), chunk)])
        out = np.full(len(pts), np.nan)
        if self.tree is None or not len(pts):
            return out
        S = self.samples
        k = min(k, len(S))
        dist, idx = self.tree.query(pts, k=k, distance_upper_bound=self.reach + beyond + 1e-6)
        dist, idx = dist.reshape(len(pts), k), idx.reshape(len(pts), k)
        valid = np.isfinite(dist)
        q = S[np.where(valid, idx, 0)]  # (m, k, 12)
        off = pts[:, None, :] - q[..., :2]
        along = off[..., 0] * q[..., self.TX] + off[..., 1] * q[..., self.TY]
        side = off[..., 1] * q[..., self.TX] - off[..., 0] * q[..., self.TY]  # >0: left
        lat = np.abs(side)
        hw = q[..., self.HW]
        lane = q[..., self.Z] + q[..., self.GRADE] * along
        zout = np.where(side > 0, q[..., self.ZL], q[..., self.ZR]) - q[..., self.Z]  # outer edge drop
        z = lane + np.where(lat > hw, zout * (lat - hw) / SHOULDER, 0.0)
        # A sample speaks for points beside it; the band widens with distance so the outside
        # of a bend has no gaps between neighbouring samples. Strictly within the line's
        # length only: two roads ending at the same junction must not cover each other there.
        half = 0.5 * self.step + 0.3 * lat + 1e-6
        station = q[..., self.ST] + along
        ok = (valid & (np.abs(along) <= half) & (lat <= hw + (SHOULDER if shoulders else 0.0) + beyond)
              & ((station > 1e-3) | ~np.isfinite(q[..., self.LEN]))
              & (station < q[..., self.LEN] - 1e-3)
              & (np.abs(q[..., self.Z] - ref_h.reshape(-1, 1)) < tol))
        if excl is not None:
            ok &= q[..., self.LID] != excl.reshape(-1, 1)
        zz = np.where(ok, z, -np.inf).max(axis=1)
        out[np.isfinite(zz)] = zz[np.isfinite(zz)]
        return out


    def merge_cover(self, pts: np.ndarray, ref_h: np.ndarray, tang: np.ndarray, own: int, ranks: np.ndarray,
                    min_align: float = 0.85, tol: float = 1.0, k: int = 64) -> np.ndarray:
        """Height of the lanes of a more important road (ranks) running the same way (merge /
        diverge: slip road beside a motorway) at each point; NaN where there is none."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        out = np.full(len(pts), np.nan)
        if self.tree is None or not len(pts):
            return out
        S = self.samples
        k = min(k, len(S))
        dist, idx = self.tree.query(pts, k=k, distance_upper_bound=self.reach)
        dist, idx = dist.reshape(len(pts), k), idx.reshape(len(pts), k)
        valid = np.isfinite(dist)
        q = S[np.where(valid, idx, 0)]
        off = pts[:, None, :] - q[..., :2]
        along = off[..., 0] * q[..., self.TX] + off[..., 1] * q[..., self.TY]
        lat = np.abs(off[..., 1] * q[..., self.TX] - off[..., 0] * q[..., self.TY])
        station = q[..., self.ST] + along
        lid = q[..., self.LID].astype(int)
        align = np.abs(tang[:, None, 0] * q[..., self.TX] + tang[:, None, 1] * q[..., self.TY])
        ok = (valid & (lid != own) & (ranks[lid] > ranks[own]) & (align > min_align)
              & (np.abs(along) <= 0.5 * self.step + 0.3 * lat + 1e-6) & (lat <= q[..., self.HW])
              & ((station > 1e-3) | ~np.isfinite(q[..., self.LEN])) & (station < q[..., self.LEN] - 1e-3)
              & (np.abs(q[..., self.Z] - np.broadcast_to(np.asarray(ref_h, float), (len(pts),))[:, None]) < tol))
        z = q[..., self.Z] + q[..., self.GRADE] * along
        zz = np.where(ok, z, -np.inf).max(axis=1)
        out[np.isfinite(zz)] = zz[np.isfinite(zz)]
        return out

    def tuck(self, pts: np.ndarray, z: np.ndarray, own, gap: float = 0.005) -> np.ndarray:
        """Lower free-edge points (z at pts, belonging to line `own`) to just under any other
        road surface there, so no edge stands above a surface a car can drive on."""
        top = self.top(pts, z, exclude=own)
        under = np.isfinite(top) & (z > top - gap)
        return np.where(under, top - gap, z)

    def tuck_edge(self, pts: np.ndarray, z: np.ndarray, own: int, gap: float = 0.005,
                  fr=(0.25, 0.5, 0.75), passes: int = 2) -> np.ndarray:
        """tuck() for an edge polyline: also probes along each segment, so where the segment
        passes over another road (its end vertices may both be off it) the edge stays under.
        Only as much as needed at each probe: no over-lowering that would fold the surface."""
        z = np.asarray(z, float).copy()
        if len(pts) < 2:
            return self.tuck(pts, z, own, gap)
        near = self.near_others(own, pts, extra=1.5)  # the vertex, or its segment, may overlap
        if not near.any():
            return z
        z[near] = self.tuck(pts[near], z[near], own, gap)
        f = np.asarray(fr)
        seg = np.nonzero(near[:-1] | near[1:])[0]
        a, b = pts[seg], pts[seg + 1]
        probe = (a[:, None, :] * (1 - f)[None, :, None] + b[:, None, :] * f[None, :, None]).reshape(-1, 2)
        for _ in range(passes):
            zp = (z[seg, None] * (1 - f)[None, :] + z[seg + 1, None] * f[None, :]).reshape(-1)
            top = self.top(probe, zp, exclude=own)
            over = np.where(np.isfinite(top), zp - (top - gap), 0.0).reshape(-1, len(f)).max(axis=1)
            over = np.maximum(over, 0.0)
            if not over.any():
                break
            drop = np.zeros(len(z))
            np.maximum.at(drop, seg, over)
            np.maximum.at(drop, seg + 1, over)
            z = z - drop
        return z


def road_surface(net: Network) -> RoadSurface:
    """The network's RoadSurface (built once; the network is final by the time it's asked)."""
    if getattr(net, "_surface", None) is None:
        net._surface = RoadSurface(net)
    return net._surface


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
    """Dense samples (x, y, h, hw, road_id, struct, end_dx, end_dy) along every line and over
    every junction pad. end_dx/dy: outward direction at a line's end sample (else 0).

    struct: 0 = road (terrain is flattened under it), 1 = bridge deck (terrain is only capped
    below the deck), 2 = tunnel (terrain ignores it), 3 = junction pad point (terrain sits just
    under the pad and blends out from its edge: a pad has no shoulders).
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
            out.append(np.column_stack([pts, pad_height(pad, pts), np.full(len(pts), 0.6),
                                        np.full(len(pts), 1e6 + pi), np.full(len(pts), 3.0),
                                        np.zeros((len(pts), 2))]))
    return np.vstack(out)


def as_shapely(net: Network, extra: float = 0.0):
    """Union of all road surfaces (+extra metres) as a shapely geometry."""
    from shapely.ops import unary_union

    geoms = []
    for ln in net.lines:
        coords = np.vstack([ln.xy, ln.xy[:1]]) if ln.closed else ln.xy
        geoms.append(LineString(coords).buffer(float(np.max(ln.hw)) + extra, cap_style="flat" if not ln.closed else "round"))
    return unary_union(geoms)

