"""Snap user clicks to the OSM road graph and route between them (Dijkstra).

Works in a local equirectangular metric frame around the request centre, which
is accurate to well under 1% over the few-km extents we deal with here.
(The build pipeline uses a proper pyproj transverse-Mercator frame.)
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from .overpass import Way

R_EARTH = 6_371_008.8


@dataclass
class LocalFrame:
    lon0: float
    lat0: float

    def __post_init__(self):
        self.kx = math.radians(1) * R_EARTH * math.cos(math.radians(self.lat0))
        self.ky = math.radians(1) * R_EARTH

    def fwd(self, lon, lat):
        return (np.asarray(lon) - self.lon0) * self.kx, (np.asarray(lat) - self.lat0) * self.ky

    def inv(self, x, y):
        return np.asarray(x) / self.kx + self.lon0, np.asarray(y) / self.ky + self.lat0


Snap = tuple[int, float, tuple[float, float], float]  # (segment idx, t, point, distance)


class RoadGraph:
    def __init__(self, ways: list[Way], frame: LocalFrame):
        self.frame = frame
        self.xy: dict[int, tuple[float, float]] = {}
        self.adj: dict[int, list[tuple[int, float]]] = {}
        seg_a, seg_b, seg_ids = [], [], []
        for w in ways:
            xs, ys = frame.fwd([c[0] for c in w.coords], [c[1] for c in w.coords])
            for nid, x, y in zip(w.nodes, xs, ys):
                self.xy[nid] = (float(x), float(y))
            for a, b in zip(w.nodes[:-1], w.nodes[1:]):
                d = math.dist(self.xy[a], self.xy[b])
                self.adj.setdefault(a, []).append((b, d))
                self.adj.setdefault(b, []).append((a, d))
                seg_a.append(self.xy[a])
                seg_b.append(self.xy[b])
                seg_ids.append((a, b))
        self.seg_a = np.array(seg_a, dtype=float).reshape(-1, 2)
        self.seg_b = np.array(seg_b, dtype=float).reshape(-1, 2)
        self.seg_ids = seg_ids

    def nearest(self, x: float, y: float) -> Snap | None:
        if not self.seg_ids:
            return None
        p = np.array([x, y])
        ab = self.seg_b - self.seg_a
        denom = np.einsum("ij,ij->i", ab, ab)
        denom[denom == 0] = 1e-12
        t = np.clip(np.einsum("ij,ij->i", p - self.seg_a, ab) / denom, 0, 1)
        proj = self.seg_a + ab * t[:, None]
        d = np.hypot(proj[:, 0] - x, proj[:, 1] - y)
        i = int(np.argmin(d))
        return i, float(t[i]), (float(proj[i, 0]), float(proj[i, 1])), float(d[i])

    def route(self, src: Snap, dst: Snap) -> list[tuple[float, float]] | None:
        """Shortest path between two snapped positions."""
        si, st, sp, _ = src
        di, dt, dp, _ = dst
        if si == di:
            return [sp, dp]
        sa, sb = self.seg_ids[si]
        da, db = self.seg_ids[di]
        len_s = math.dist(self.xy[sa], self.xy[sb])
        len_d = math.dist(self.xy[da], self.xy[db])
        SRC, DST = -1, -2
        start_edges = [(sa, st * len_s), (sb, (1 - st) * len_s)]
        to_dst = {da: dt * len_d, db: (1 - dt) * len_d}

        dist = {SRC: 0.0}
        prev: dict[int, int] = {}
        pq = [(0.0, SRC)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == DST:
                break
            if d > dist.get(u, math.inf):
                continue
            edges = start_edges if u == SRC else self.adj.get(u, [])
            if u in to_dst:
                edges = list(edges) + [(DST, to_dst[u])]
            for v, w in edges:
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        if DST not in prev:
            return None
        nodes = []
        u = prev[DST]
        while u != SRC:
            nodes.append(u)
            u = prev[u]
        nodes.reverse()
        return [sp] + [self.xy[n] for n in nodes] + [dp]


def bbox_around(points, margin_m: float) -> tuple[float, float, float, float]:
    lons = [p[0] for p in points]
    lats = [p[1] for p in points]
    lat_c = sum(lats) / len(lats)
    dlat = margin_m / 111_320
    dlon = margin_m / (111_320 * max(0.1, math.cos(math.radians(lat_c))))
    return min(lons) - dlon, min(lats) - dlat, max(lons) + dlon, max(lats) + dlat


def snap_path(ways: list[Way], waypoints: list[tuple[float, float]], max_snap_m: float = 150.0) -> dict:
    """Snap waypoints (lon, lat) to roads and join them along the road network.

    Waypoints farther than max_snap_m from any road stay where they are and are
    joined with straight segments.
    """
    lon0 = sum(p[0] for p in waypoints) / len(waypoints)
    lat0 = sum(p[1] for p in waypoints) / len(waypoints)
    frame = LocalFrame(lon0, lat0)
    g = RoadGraph(ways, frame)

    snaps: list[Snap | None] = []
    snapped_xy: list[tuple[float, float]] = []
    unsnapped: list[int] = []
    for i, (lon, lat) in enumerate(waypoints):
        x, y = (float(v) for v in frame.fwd(lon, lat))
        n = g.nearest(x, y)
        if n is None or n[3] > max_snap_m:
            snaps.append(None)
            snapped_xy.append((x, y))
            unsnapped.append(i)
        else:
            snaps.append(n)
            snapped_xy.append(n[2])

    path: list[tuple[float, float]] = [snapped_xy[0]]
    for i in range(1, len(waypoints)):
        seg = None
        if snaps[i - 1] is not None and snaps[i] is not None:
            seg = g.route(snaps[i - 1], snaps[i])
        if seg is None:
            seg = [snapped_xy[i - 1], snapped_xy[i]]
        path.extend(seg[1:])

    dedup = [path[0]]
    for p in path[1:]:
        if math.dist(p, dedup[-1]) > 0.05:
            dedup.append(p)

    def to_ll(pts):
        lon, lat = frame.inv([p[0] for p in pts], [p[1] for p in pts])
        return [[round(float(a), 7), round(float(b), 7)] for a, b in zip(lon, lat)]

    return {"path": to_ll(dedup), "snapped": to_ll(snapped_xy), "unsnapped": unsnapped}
