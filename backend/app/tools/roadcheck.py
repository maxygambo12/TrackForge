"""Road-quality diagnostic: grades (esp. bridge approaches), height steps where road
surfaces meet, and terrain poking through roads.

    python -m app.tools.roadcheck <track_id> [--side-roads]     (run from backend/)
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.config import BUILDS_DIR  # noqa: E402
from app.pipeline import geometry as G  # noqa: E402
from app.pipeline.build import BuildRequest, Builder  # noqa: E402
from app.services.jobs import load_meta  # noqa: E402


def surface_samples(net, step=1.0):
    """(x, y, z_surface, hw, line_id, struct) every `step` m along every line."""
    out = []
    for li, ln in enumerate(net.lines):
        n = max(2, int(ln.length / step) + 1)
        xy = np.vstack([ln.xy, ln.xy[:1]]) if ln.closed else ln.xy
        h = np.concatenate([ln.h, ln.h[:1]]) if ln.closed else ln.h
        hw = np.concatenate([ln.hw, ln.hw[:1]]) if ln.closed else ln.hw
        st = np.concatenate([ln.st(), ln.st()[:1]]) if ln.closed else ln.st()
        t = np.linspace(0, ln.length, n)
        out.append(np.column_stack([
            np.interp(t, ln.s, xy[:, 0]), np.interp(t, ln.s, xy[:, 1]), np.interp(t, ln.s, h) + ln.lift,
            np.interp(t, ln.s, hw), np.full(n, li), np.rint(np.interp(t, ln.s, st.astype(float))),
        ]))
    return np.vstack(out)


def grades(net, window=10.0):
    rows = []
    for li, ln in enumerate(net.lines):
        s, h = ln.s[: len(ln.h)], ln.h
        if len(s) < 3:
            continue
        k = max(1, int(window / 2.0))
        g = np.abs(h[k:] - h[:-k]) / np.maximum(s[k:] - s[:-k], 1e-6)
        st = ln.st()
        near = np.zeros(len(g), bool)
        idx = np.nonzero(st > 0)[0]
        if len(idx):
            # within 120 m of a structure end
            ends = [i for i in idx if (i == 0 or st[i - 1] == 0) or (i == len(st) - 1 or st[i + 1] == 0)]
            for e in ends:
                near |= np.abs(s[:len(g)] - s[e]) < 120
        rows.append((li, g, near, ln.kind))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("track_id")
    ap.add_argument("--side-roads", action="store_true")
    ap.add_argument("--no-lidar", action="store_true", help="coarse elevation only")
    ap.add_argument("--part", type=int, default=1, help="check only the first 1/N of the route")
    a = ap.parse_args(argv)
    d = load_meta(a.track_id)["request"]
    if a.part > 1 and d.get("path"):
        d = dict(d, path=d["path"][:max(8, len(d["path"]) // a.part)])
    req = BuildRequest.from_dict(d)
    o = req.options
    o.real_3d = False
    o.lidar_terrain = not a.no_lidar
    o.buildings = o.trees = o.satellite = o.street_furniture = o.walls = False
    if a.side_roads:
        o.side_roads = True
    scratch = BUILDS_DIR / f"_check_{a.track_id}"
    t0 = time.time()
    b = Builder(req, scratch, lambda *x: None)
    b.run(preview_only=True)
    net = b.net
    print(f"{len(net.lines)} lines, {len(net.junctions)} junctions, "
          f"{sum(ln.length for ln in net.lines) / 1000:.1f} km, built in {time.time() - t0:.0f}s")

    # A. grades
    allg, nearg = [], []
    worst = []
    for li, g, near, kind in grades(net):
        allg.append(g)
        nearg.append(g[near])
        j = int(np.argmax(g)) if len(g) else 0
        if len(g):
            worst.append((g[j], li, kind, bool(near[j])))
    allg = np.concatenate(allg)
    nearg = np.concatenate(nearg) if nearg else np.zeros(0)
    print(f"[grade] max {allg.max() * 100:.1f}%  p99 {np.percentile(allg, 99) * 100:.1f}%  "
          f">15%: {(allg > 0.15).mean() * 100:.2f}% of road")
    if len(nearg):
        print(f"[grade near bridge/tunnel ends] max {nearg.max() * 100:.1f}%  >10%: {(nearg > 0.10).mean() * 100:.1f}%")
    for gv, li, kind, near in sorted(worst, reverse=True)[:4]:
        print(f"   steepest: {gv * 100:.1f}% on line {li} ({kind}){' near structure' if near else ''}")

    # B. steps where road surfaces overlap (same level roads that should meet flush)
    S = surface_samples(net)
    tree = cKDTree(S[:, :2])
    pairs = tree.query_pairs(r=float(S[:, 3].max()), output_type="ndarray")
    if len(pairs):
        A, B = S[pairs[:, 0]], S[pairs[:, 1]]
        other = A[:, 4] != B[:, 4]
        d = np.linalg.norm(A[:, :2] - B[:, :2], axis=1)
        inside = d <= np.minimum(A[:, 3], B[:, 3])  # each centreline lies on the other's pavement
        flat = (A[:, 5] == 0) & (B[:, 5] == 0)
        m = other & inside & flat
        dz = np.abs(A[m, 2] - B[m, 2])
        legit = dz > 4.0  # grade-separated without bridge tags: ignore
        dz = dz[~legit]
        if len(dz):
            print(f"[intersections] overlapping surface pairs {len(dz)}: step >5 cm {(dz > 0.05).mean() * 100:.1f}%, "
                  f">20 cm {(dz > 0.20).mean() * 100:.1f}%, worst {dz.max():.2f} m")
    # node junctions
    mism = []
    for key in set(k for ln in net.lines for k in ln.ends if k is not None and not str(k).startswith(("free", "main"))):
        zs = [ln.h[0 if side == 0 else -1] + ln.lift for ln in net.lines for side, k in enumerate(ln.ends) if k == key]
        if len(zs) > 1:
            mism.append(max(zs) - min(zs))
    if mism:
        mism = np.array(mism)
        print(f"[junction nodes] {len(mism)}: spread >5 cm {(mism > 0.05).mean() * 100:.1f}%, worst {mism.max():.2f} m")
    if net.main is not None and len(net.lines) > 1:
        mt = cKDTree(net.main.xy)
        gaps = []
        for ln in net.lines[1:]:
            for side, k in enumerate(ln.ends):
                if str(k).startswith("main"):
                    p = ln.xy[0 if side == 0 else -1]
                    _, j = mt.query(p)
                    gaps.append(abs(ln.h[0 if side == 0 else -1] + ln.lift - net.main.h[j] - net.main.lift))
        if gaps:
            gaps = np.array(gaps)
            print(f"[side roads -> main] {len(gaps)} joins: step >5 cm {(gaps > 0.05).mean() * 100:.1f}%, worst {gaps.max():.2f} m")

    # C. terrain through roads
    pts2d, _, _ = G.terrain_points(b.domain, net, b.model)
    tpos, _ = G.terrain_mesh(b.domain, pts2d, b.model)
    terrain = LinearNDInterpolator(tpos[:, :2], tpos[:, 2])
    roads, sh, jn = G.build_road_surfaces(net)
    road = G.merged(*roads.values())
    st_tree = cKDTree(S[:, :2])
    for name, mb in (("roads", road), ("shoulders", sh), ("junctions", jn)):
        pos, _, _, idx = mb.arrays()
        if not len(idx):
            continue
        q = np.vstack([pos, pos[idx].mean(1)])
        tz = terrain(q[:, :2])
        st = S[st_tree.query(q[:, :2])[1], 5]
        ok = ~np.isnan(tz) & (st != 2)
        diff = tz[ok] - q[ok, 2]
        print(f"[terrain] {name:9s} clip {(diff > 0.005).mean() * 100:.2f}%  worst {max(0.0, diff.max()):.2f} m "
              f"(tunnels excluded)")
    shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
