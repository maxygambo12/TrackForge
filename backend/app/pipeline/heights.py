"""Network-wide road height solver.

All road heights are solved together as one sparse least-squares problem instead of
smoothing each road on its own and patching junctions afterwards. Per sample (every
~2 m along every road):

  * data      w_d (h - z_dem)^2                      stay close to the real elevation
                                                     (no pull on bridges / in tunnels)
  * curvature lam (h[i-1] - 2h[i] + h[i+1])^2        smooth vertical curves; far stiffer
                                                     on decks so they span straight
  * overlap   w_o (h_a + lift_a - h_b - lift_b)^2    roads whose pavements overlap meet flush
  * equality  junction ends and side-road joins share ONE variable (always identical)

then, re-solving until satisfied:
  * clearance  bridges stay >= BRIDGE_CLEARANCE above roads they cross
  * grade      sections steeper than their class limit get extra slope stiffness

Because decks have no elevation pull and high stiffness, a bridge spans straight between
the roads at either end and blends into them tangentially: no steep entry or exit.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString

BRIDGE_CLEARANCE = 5.5
SMOOTH_LEN = 20.0  # m: vertical smoothing length on ordinary road
DECK_STIFF = 400.0  # curvature multiplier on bridges / in tunnels
OVERLAP_W = 1e5  # roads whose pavements overlap must meet flush (visible steps otherwise)
SLOPE_W_MAX = 5.0  # cap on the grade-limit penalty, relative to the curvature weight
APPROACH = 250.0  # m: around a bridge/tunnel the elevation pull fades out and the road stiffens
APPROACH_STIFF = 256.0  # curvature multiplier at a bridge/tunnel end (4x the smoothing length), fading to 1
MAJOR = {"motorway", "trunk", "primary", "motorway_link", "trunk_link", "primary_link"}


def grade_limit(kind: str) -> float:
    if kind in MAJOR:
        return 0.08
    if kind == "main":
        return 0.12
    return 0.15


def _components(n, a, b):
    """Union-find over n items with edges (a, b) -> root per item."""
    p = np.arange(n)

    def find(x):
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    for i, j in zip(a, b):
        ri, rj = find(i), find(j)
        if ri != rj:
            p[rj] = ri
    return np.array([find(i) for i in range(n)])


def _dist_to_struct(ln) -> np.ndarray:
    """Distance along the line from each sample to the nearest bridge/tunnel sample (inf if none)."""
    st = ln.st()
    s = ln.s[: len(st)]
    k = np.nonzero(st > 0)[0]
    if not len(k):
        return np.full(len(st), np.inf)
    ss = s[k]
    j = np.clip(np.searchsorted(ss, s), 1, len(ss) - 1) if len(ss) > 1 else np.zeros(len(s), int)
    d = np.minimum(np.abs(s - ss[j]), np.abs(s - ss[np.maximum(j - 1, 0)]))
    if ln.closed:  # around the seam of a loop
        d = np.minimum(d, np.minimum(ln.length - s + ss[0], s + ln.length - ss[-1]))
    return d


def solve_heights(lines, main=None, ground_fn=None, osm_crossings=None, max_iter=8, step=2.0) -> dict:
    """Solve .h for every line in place (lines need .h_dem: raw elevation per point)."""
    if not lines:
        return {}
    sizes = [len(ln.xy) for ln in lines]
    off = np.concatenate([[0], np.cumsum(sizes)])
    N = int(off[-1])

    # ---- equality constraints -> shared variables
    ea, eb = [], []
    groups: dict = {}
    main_i = next((i for i, ln in enumerate(lines) if ln is main), None)
    mtree = cKDTree(main.xy) if main_i is not None else None
    for li, ln in enumerate(lines):
        for side, key in enumerate(ln.ends):
            if key is None or str(key).startswith("free"):
                continue
            v = off[li] if side == 0 else off[li + 1] - 1
            if str(key).startswith("main") and mtree is not None and li != main_i:
                j = int(mtree.query(ln.xy[0 if side == 0 else -1])[1])
                ea.append(off[main_i] + j)
                eb.append(v)
            else:
                groups.setdefault(key, []).append(v)
    for vs in groups.values():
        ea += [vs[0]] * (len(vs) - 1)
        eb += vs[1:]
    root = _components(N, ea, eb)
    _, var = np.unique(root, return_inverse=True)
    M = int(var.max()) + 1

    z = np.concatenate([ln.h_dem for ln in lines]).astype(float)
    st = np.concatenate([ln.st() for ln in lines])
    lift = np.concatenate([np.full(s, ln.lift) for s, ln in zip(sizes, lines)])
    hw = np.concatenate([ln.hw for ln in lines])
    xy = np.vstack([ln.xy for ln in lines])
    lid = np.repeat(np.arange(len(lines)), sizes)
    lam = (SMOOTH_LEN / step) ** 4

    blocks = []  # (row_idx, col_var, coef, rhs, weight) as arrays, row ids local to block

    # data: no pull on decks/in tunnels, fading in smoothly over the approaches so the change
    # from terrain slope to deck slope becomes one long vertical curve instead of a hump at
    # the abutment (the elevation data right at a bridge end is unreliable anyway)
    i = np.arange(N)
    t = np.clip(np.concatenate([_dist_to_struct(ln) for ln in lines]) / APPROACH, 0.0, 1.0)
    away = t * t * (3 - 2 * t)  # 0 at a bridge/tunnel, 1 from APPROACH metres away
    blocks.append((i, var[i], np.ones(N), z, np.maximum(away, 1e-6) ** 2))
    # curvature
    ta, tb, tc = [], [], []
    for li, ln in enumerate(lines):
        n = sizes[li]
        idx = np.arange(n) + off[li]
        if n >= 3:
            ta.append(idx[:-2]); tb.append(idx[1:-1]); tc.append(idx[2:])
        if ln.closed and n > 3:
            ta.append(np.array([idx[-2], idx[-1]])); tb.append(np.array([idx[-1], idx[0]]))
            tc.append(np.array([idx[0], idx[1]]))
    if ta:
        ta, tb, tc = np.concatenate(ta), np.concatenate(tb), np.concatenate(tc)
        k = len(ta)
        # Stiff only strictly inside a deck/tube: the vertical curve where it meets the road
        # sits on the approach at normal stiffness. Making the abutment stiff too forced the
        # deck slope to match the approach slope, dragging whole viaducts tens of metres off.
        # Approaches are stiffer too, so terrain-slope -> deck-slope is one long vertical curve.
        appr = APPROACH_STIFF ** (1.0 - away[tb])  # geometric fade: smoothing length eases out evenly
        stiff = np.where((st[ta] > 0) & (st[tb] > 0) & (st[tc] > 0), DECK_STIFF, appr) * lam
        r = np.arange(k)
        blocks.append((np.concatenate([r, r, r]), np.concatenate([var[ta], var[tb], var[tc]]),
                       np.concatenate([np.ones(k), -2 * np.ones(k), np.ones(k)]), np.zeros(k), stiff))
    # overlap (different roads whose centrelines lie on each other's pavement)
    n_overlap = 0
    pairs = cKDTree(xy).query_pairs(r=float(hw.max()), output_type="ndarray")
    if len(pairs):
        a, b = pairs[:, 0], pairs[:, 1]
        d = np.linalg.norm(xy[a] - xy[b], axis=1)
        keep = (lid[a] != lid[b]) & (d <= np.minimum(hw[a], hw[b])) & (st[a] == 0) & (st[b] == 0) \
            & (np.abs(z[a] - z[b]) < 4.0) & (var[a] != var[b])
        a, b = a[keep], b[keep]
        k = len(a)
        n_overlap = k
        if k:
            r = np.arange(k)
            blocks.append((np.concatenate([r, r]), np.concatenate([var[a], var[b]]),
                           np.concatenate([np.ones(k), -np.ones(k)]), lift[b] - lift[a], np.full(k, OVERLAP_W)))

    cross = _bridge_crossings(lines, off, ground_fn, osm_crossings)
    clear_need: dict = {}
    slope_w: dict = {}

    def assemble():
        R, C, V, B, W = [], [], [], [], []
        base = 0
        for rr, cc, vv, bb, ww in blocks:
            R.append(rr + base); C.append(cc); V.append(vv); B.append(bb); W.append(ww)
            base += len(bb)
        if clear_need:
            ks = np.array(list(clear_need.keys()))
            k = len(ks)
            R.append(np.arange(k) + base); C.append(var[ks]); V.append(np.ones(k))
            B.append(np.array([clear_need[q] for q in ks])); W.append(np.full(k, 2e4))
            base += k
        if slope_w:
            pa = np.array([q[0] for q in slope_w]); pb = np.array([q[1] for q in slope_w])
            k = len(pa)
            r = np.arange(k) + base
            R.append(np.concatenate([r, r])); C.append(np.concatenate([var[pa], var[pb]]))
            V.append(np.concatenate([np.ones(k), -np.ones(k)]))
            B.append(np.array([v[1] for v in slope_w.values()]))
            W.append(np.array([v[0] for v in slope_w.values()]))
            base += k
        A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(base, M))
        return A, np.concatenate(B), np.concatenate(W)

    h = z.copy()
    it = 0
    for it in range(1, max_iter + 1):
        A, b, w = assemble()
        AtW = A.T.multiply(w)
        x = spsolve((AtW @ A).tocsc(), AtW @ b)
        h = x[var]
        changed = False
        for bi, lower, gz in cross:
            below = h[lower] + lift[lower] if lower is not None else gz
            need = below + BRIDGE_CLEARANCE - lift[bi]
            if h[bi] < need - 0.05:
                clear_need[bi] = max(clear_need.get(bi, -1e9), need + 0.1)
                changed = True
        for li, ln in enumerate(lines):
            idx = np.arange(sizes[li]) + off[li]
            if len(idx) < 2:
                continue
            dh = np.diff(h[idx])
            ds = np.maximum(np.linalg.norm(np.diff(xy[idx], axis=0), axis=1), 0.5)
            g = np.abs(dh) / ds
            lim = np.where((st[idx[:-1]] > 0) | (st[idx[1:]] > 0), 0.06, grade_limit(ln.kind))
            for kk in np.nonzero(g > lim + 0.005)[0]:
                key = (int(idx[kk]), int(idx[kk + 1]))
                # Pull the step toward the limit (not toward flat), with capped stiffness:
                # pulling toward flat with ever-growing weight dragged long sections off.
                wt = min(slope_w.get(key, (lam * 0.01, 0.0))[0] * 4.0, SLOPE_W_MAX * lam)
                slope_w[key] = (wt, -np.sign(dh[kk]) * lim[kk] * ds[kk])  # row is h_a - h_b
                changed = True
        if not changed:
            break
    for li, ln in enumerate(lines):
        ln.h = h[off[li]:off[li + 1]].copy()
    return {"iterations": it, "variables": M, "overlap_pairs": n_overlap, "crossings": len(cross)}


def _bridge_crossings(lines, off, ground_fn, osm_crossings):
    """[(bridge_sample, lower_sample | None, ground_z | None)] where a bridge passes over a road."""
    out = []
    geoms = [LineString(ln.xy) for ln in lines]
    flat_ids = [li for li, ln in enumerate(lines) if (ln.st() == 0).any()]
    tree = STRtree([geoms[li] for li in flat_ids]) if flat_ids else None
    osm_tree = STRtree(osm_crossings) if osm_crossings else None
    for li, ln in enumerate(lines):
        s = ln.st()
        if not (s == 1).any():
            continue
        cuts = np.nonzero(np.diff((s == 1).astype(int)))[0] + 1
        for run in np.split(np.arange(len(s)), cuts):
            if s[run[0]] != 1 or len(run) < 9:
                continue
            g = LineString(ln.xy[run])

            def hits(other):
                inter = g.intersection(other)
                for q in getattr(inter, "geoms", [inter]):
                    if q.geom_type != "Point":
                        continue
                    p = np.array(q.coords[0])
                    k = int(np.argmin(np.linalg.norm(ln.xy[run] - p, axis=1)))
                    if not 4 <= k <= len(run) - 5:  # touching at the bridge's own approaches
                        continue
                    pc = other.project(q)
                    od = np.subtract(other.interpolate(pc + 1.0).coords[0], other.interpolate(max(pc - 1.0, 0)).coords[0])
                    rd = ln.xy[run[min(k + 1, len(run) - 1)]] - ln.xy[run[max(k - 1, 0)]]
                    cosang = abs(np.dot(od, rd)) / max(np.linalg.norm(od) * np.linalg.norm(rd), 1e-9)
                    if cosang < 0.87:  # really crossing underneath, not running alongside
                        yield int(run[k]), p

            if tree is not None:
                for k in tree.query(g, predicate="intersects"):
                    lj = flat_ids[k]
                    if lj == li:
                        continue
                    for bi, p in hits(geoms[lj]):
                        j = int(np.argmin(np.linalg.norm(lines[lj].xy - p, axis=1)))
                        if lines[lj].st()[j] == 0:
                            out.append((off[li] + bi, off[lj] + j, None))
            if osm_tree is not None and ground_fn is not None:
                for k in osm_tree.query(g, predicate="intersects"):
                    for bi, p in hits(osm_crossings[k]):
                        out.append((off[li] + bi, None, float(ground_fn(p[None, :])[0])))
    return out
