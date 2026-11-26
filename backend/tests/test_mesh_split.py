import numpy as np

from app.pipeline.meshutil import grid_chunks, split_mesh, submesh


def _grid(n):
    xs, zs = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    pos = np.column_stack([xs.ravel(), np.zeros(n * n), zs.ravel()])
    i = np.arange(n - 1)
    a = (i[:, None] * n + i[None, :]).ravel()
    tris = np.vstack([np.column_stack([a, a + 1, a + n]), np.column_stack([a + 1, a + n + 1, a + n])])
    uv = pos[:, [0, 2]] / n
    nrm = np.tile([0, 1.0, 0], (n * n, 1))
    return pos, nrm, uv, tris


def test_small_mesh_untouched():
    pos, nrm, uv, idx = _grid(10)
    parts = split_mesh(pos, nrm, uv, idx, 65000)
    assert len(parts) == 1 and parts[0][0] is pos


def test_split_respects_limit_and_preserves_geometry():
    pos, nrm, uv, idx = _grid(300)  # 90k vertices, ~178k triangles
    parts = split_mesh(pos, nrm, uv, idx, 65000)
    assert len(parts) >= 2
    assert all(len(p[0]) <= 65000 for p in parts)
    assert sum(len(p[3]) for p in parts) == len(idx)
    # every original triangle survives, with identical coordinates
    orig = {tuple(np.round(pos[t].ravel(), 6)) for t in idx[:2000]}
    got = set()
    for p, _, _, t in parts:
        got.update(tuple(np.round(p[tt].ravel(), 6)) for tt in t)
    assert orig <= got
    for p, n, u, t in parts:
        assert t.max() < len(p) and t.min() >= 0
        assert len(n) == len(p) == len(u)


def test_split_tiny_limit():
    pos, nrm, uv, idx = _grid(20)
    parts = split_mesh(pos, nrm, uv, idx, 50)
    assert all(len(p[0]) <= 50 for p in parts)
    assert sum(len(p[3]) for p in parts) == len(idx)


def test_grid_chunks_cover_all_triangles():
    pos, nrm, uv, idx = _grid(50)
    groups = grid_chunks(pos, idx, 10.0)
    assert sorted(np.concatenate(groups).tolist()) == list(range(len(idx)))
    p, n, u, t = submesh(pos, nrm, uv, idx, groups[0])
    assert t.max() == len(p) - 1
