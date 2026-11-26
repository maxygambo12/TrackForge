"""Polyline + mesh utilities shared by the pipeline."""
from __future__ import annotations

import numpy as np

MAX_VERTS = 65_000  # KN5 uses 16-bit indices


# ----------------------------------------------------------------- polylines

def cumlen(xy: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(np.diff(xy[:, :2], axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def resample(xy: np.ndarray, step: float, closed: bool = False) -> np.ndarray:
    """Uniform arc-length resampling. For closed lines the result does not repeat the first point."""
    xy = np.asarray(xy, dtype=np.float64)
    if closed and np.linalg.norm(xy[0] - xy[-1]) > 1e-6:
        xy = np.vstack([xy, xy[:1]])
    s = cumlen(xy)
    total = s[-1]
    if total < 1e-6:
        return xy[:1].copy()
    n = max(2, int(round(total / step)) + 1)
    t = np.linspace(0, total, n)
    if closed:
        t = t[:-1]
    out = np.column_stack([np.interp(t, s, xy[:, k]) for k in range(xy.shape[1])])
    return out


def moving_average(v: np.ndarray, window: int, closed: bool = False) -> np.ndarray:
    """Centered moving average along axis 0; ends use shrinking windows (no edge bias)."""
    v = np.asarray(v, dtype=np.float64)
    n = len(v)
    window = int(window) | 1
    if window <= 1 or n < 3:
        return v.copy()
    r = window // 2
    if closed:
        pad = np.concatenate([v[-r:], v, v[:r]], axis=0) if r < n else v
        k = np.ones(window) / window
        if v.ndim == 1:
            return np.convolve(pad, k, mode="valid")[:n]
        return np.column_stack([np.convolve(pad[:, j], k, mode="valid")[:n] for j in range(v.shape[1])])
    c = np.cumsum(np.concatenate([np.zeros((1,) + v.shape[1:]), v], axis=0), axis=0)
    i = np.arange(n)
    rr = np.minimum(r, np.minimum(i, n - 1 - i))  # symmetric window shrinking at the ends
    lo, hi = i - rr, i + rr + 1
    cnt = (hi - lo).reshape((-1,) + (1,) * (v.ndim - 1))
    return (c[hi] - c[lo]) / cnt


def smooth_xy(xy: np.ndarray, step: float, radius_m: float, closed: bool, iterations: int = 2) -> np.ndarray:
    """Round off OSM polyline kinks. Endpoints of open lines stay fixed."""
    w = max(3, int(radius_m / step) * 2 + 1)
    out = xy.copy()
    for _ in range(iterations):
        out = moving_average(out, w, closed)
        if not closed:
            out[0], out[-1] = xy[0], xy[-1]
    return out


def tangents(xy: np.ndarray, closed: bool) -> np.ndarray:
    p = xy[:, :2]
    if closed:
        t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    else:
        t = np.gradient(p, axis=0)
    n = np.linalg.norm(t, axis=1, keepdims=True)
    n[n == 0] = 1
    return t / n


def grade_limit(h: np.ndarray, s: np.ndarray, max_grade: float, closed: bool = False) -> np.ndarray:
    h = h.copy()
    ds = np.diff(s)
    for _ in range(2 if closed else 1):
        for i in range(1, len(h)):
            lim = max_grade * ds[i - 1]
            h[i] = min(max(h[i], h[i - 1] - lim), h[i - 1] + lim)
        for i in range(len(h) - 2, -1, -1):
            lim = max_grade * ds[i]
            h[i] = min(max(h[i], h[i + 1] - lim), h[i + 1] + lim)
    return h


def fix_folds(edge: np.ndarray, tang: np.ndarray) -> np.ndarray:
    """On the inside of tight curves offset points can run backwards; clamp them."""
    out = edge.copy()
    for i in range(1, len(out)):
        if np.dot(out[i, :2] - out[i - 1, :2], tang[i]) < 0:
            out[i, :2] = out[i - 1, :2]
    return out


# ----------------------------------------------------------------- meshes

class MeshBuilder:
    """Accumulates triangles in ENU; converted to AC frame on export."""

    def __init__(self):
        self.pos: list[np.ndarray] = []
        self.uv: list[np.ndarray] = []
        self.nrm: list[np.ndarray | None] = []
        self.idx: list[np.ndarray] = []
        self.count = 0

    def add(self, pos, uv, idx, normals=None):
        pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
        self.pos.append(pos)
        self.uv.append(np.asarray(uv, dtype=np.float64).reshape(-1, 2))
        self.nrm.append(None if normals is None else np.asarray(normals, dtype=np.float64).reshape(-1, 3))
        self.idx.append(np.asarray(idx, dtype=np.int64).reshape(-1, 3) + self.count)
        self.count += len(pos)

    def empty(self) -> bool:
        return self.count == 0

    def arrays(self):
        """Returns (pos, uv, normals_or_None, idx). Normals are None if any part lacks them."""
        if self.empty():
            return np.zeros((0, 3)), np.zeros((0, 2)), None, np.zeros((0, 3), np.int64)
        has_n = all(n is not None for n in self.nrm)
        return (
            np.vstack(self.pos),
            np.vstack(self.uv),
            np.vstack(self.nrm) if has_n else None,
            np.vstack(self.idx),
        )


def strip_indices(n_sections: int, n_cols: int, closed: bool = False) -> np.ndarray:
    """Triangles for a grid of n_sections x n_cols vertices laid out section-major.

    Columns run left -> right across the strip, sections run forward. Produces
    up-facing (CCW from above) triangles when columns go left -> right in the
    direction of travel.
    """
    rows = n_sections if closed else n_sections - 1
    tris = []
    for c in range(n_cols - 1):
        i = np.arange(rows)
        j = (i + 1) % n_sections
        l0, r0 = i * n_cols + c, i * n_cols + c + 1
        l1, r1 = j * n_cols + c, j * n_cols + c + 1
        tris.append(np.column_stack([r0, r1, l0]))
        tris.append(np.column_stack([l0, r1, l1]))
    return np.vstack(tris) if tris else np.zeros((0, 3), np.int64)


def split_mesh(pos, nrm, uv, idx, max_verts: int = MAX_VERTS):
    """Split an indexed mesh into chunks of <= max_verts vertices.

    Triangles are visited in spatial (Morton-ish grid) order so chunks stay
    compact. Shared vertices are duplicated across chunk borders as needed.
    """
    pos = np.asarray(pos)
    idx = np.asarray(idx, dtype=np.int64)
    if len(pos) <= max_verts:
        return [(pos, nrm, uv, idx)]
    cen = pos[idx].mean(axis=1)
    lo, hi = cen.min(0), cen.max(0)
    cell = max((hi[0] - lo[0]), (hi[2] - lo[2] if pos.shape[1] > 2 else 0), 1.0) / 64
    gx = ((cen[:, 0] - lo[0]) / cell).astype(np.int64)
    gz = ((cen[:, -1] - lo[-1]) / cell).astype(np.int64)
    order = np.lexsort((gx, gz))  # row-major cell order keeps chunks compact
    out = []
    start = 0
    n = len(order)
    while start < n:
        # grow until the unique-vertex budget is reached
        seen: dict[int, int] = {}
        local = []
        k = start
        while k < n:
            tri = idx[order[k]]
            new = sum(1 for v in tri if v not in seen)
            if len(seen) + new > max_verts:
                break
            for v in tri:
                if v not in seen:
                    seen[v] = len(seen)
            local.append([seen[v] for v in tri])
            k += 1
        verts = np.fromiter(seen.keys(), dtype=np.int64, count=len(seen))
        out.append((pos[verts], None if nrm is None else nrm[verts], uv[verts], np.asarray(local, dtype=np.int64)))
        start = k
    return out


def grid_chunks(pos, idx, cell: float):
    """Group triangle indices by the XZ grid cell of their centroid (AC frame: X, Z)."""
    cen = pos[idx].mean(axis=1)
    keys = np.floor(cen[:, [0, 2]] / cell).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    return [np.nonzero(inv.ravel() == i)[0] for i in range(len(uniq))]


def submesh(pos, nrm, uv, idx, tri_ids):
    t = idx[tri_ids]
    verts, inv = np.unique(t.ravel(), return_inverse=True)
    return pos[verts], (None if nrm is None else nrm[verts]), uv[verts], inv.reshape(-1, 3)
