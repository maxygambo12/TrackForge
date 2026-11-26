import math

import numpy as np

from app.pipeline import geometry as G
from app.pipeline.meshutil import MeshBuilder, cumlen, fix_folds, grade_limit, moving_average, resample, tangents
from app.pipeline.network import RoadLine, half_width_from_tags, smooth_heights


def _arc(radius=60.0, n=200, closed=False):
    t = np.linspace(0, 2 * math.pi if closed else math.pi, n, endpoint=not closed)
    return np.column_stack([radius * np.cos(t), radius * np.sin(t)])


def _tri_normals(pos, idx):
    return np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])


def test_resample_uniform_spacing():
    xy = np.array([[0, 0], [10, 0], [10, 7]], float)
    r = resample(xy, 1.0)
    d = np.linalg.norm(np.diff(r, axis=0), axis=1)
    assert abs(d.mean() - 1.0) < 0.06 and d.std() < 0.05
    np.testing.assert_allclose(r[0], xy[0])
    np.testing.assert_allclose(r[-1], xy[-1])


def test_moving_average_preserves_linear_ramp():
    v = np.linspace(0, 10, 50)
    np.testing.assert_allclose(moving_average(v, 7), v, atol=1e-9)


def test_grade_limit_enforced():
    s = np.arange(0, 100, 2.0)
    h = np.where(s > 50, 20.0, 0.0)  # a 20 m cliff
    out = grade_limit(h, s, 0.1)
    assert np.max(np.abs(np.diff(out) / np.diff(s))) <= 0.1 + 1e-9


def test_smooth_heights_removes_noise():
    s = np.arange(0, 1000, 2.0)
    rng = np.random.default_rng(1)
    raw = 0.05 * s + rng.normal(0, 1.5, len(s))
    sm = smooth_heights(raw, s, False)
    assert np.std(np.diff(sm)) < np.std(np.diff(raw)) / 5


def test_lane_widths_from_tags():
    assert half_width_from_tags({"highway": "residential"}) == 3.5
    assert half_width_from_tags({"highway": "primary", "lanes": "4"}) == 7.0
    assert half_width_from_tags({"highway": "service"}) == 2.5  # clamped to 5 m minimum
    assert half_width_from_tags({"highway": "secondary", "width": "9.5"}) == 4.75
    assert half_width_from_tags({"highway": "motorway", "lanes": "12"}) == 12.0  # max 24 m


def test_ribbon_is_up_facing_and_correct_width():
    xy = resample(_arc(), 2.0)
    ln = RoadLine(xy, np.full(len(xy), 100.0), np.full(len(xy), 3.5))
    road, sh = MeshBuilder(), MeshBuilder()
    G.build_road(ln, road, sh)
    pos, uv, nrm, idx = road.arrays()
    n = _tri_normals(pos, idx)
    assert np.all(n[:, 2] > 0), "all road triangles must face up (CCW from above)"
    left, right = pos[0::2], pos[1::2]
    w = np.linalg.norm(left[:, :2] - right[:, :2], axis=1)
    np.testing.assert_allclose(w, 7.0, atol=0.05)
    assert np.allclose(pos[:, 2], 100.0)
    spos, _, _, sidx = sh.arrays()
    assert np.all(_tri_normals(spos, sidx)[:, 2] > 0)
    assert spos[:, 2].min() >= 100.0 - 0.0401  # shoulders slope down 4 cm


def test_closed_loop_ribbon_has_no_uv_wrap_seam():
    xy = resample(_arc(closed=True), 2.0, closed=True)
    ln = RoadLine(xy, np.zeros(len(xy)), np.full(len(xy), 3.5), closed=True)
    road, sh = MeshBuilder(), MeshBuilder()
    G.build_road(ln, road, sh)
    pos, uv, _, idx = road.arrays()
    dv = np.abs(uv[idx][:, :, 1].max(1) - uv[idx][:, :, 1].min(1))
    assert dv.max() < 1.0  # no triangle spans the 0 -> total V jump
    assert abs(ln.length - 2 * math.pi * 60) < 1.0


def test_fold_fix_on_tight_inner_curve():
    xy = resample(_arc(radius=4.0, n=60), 0.5)
    T = tangents(xy, False)
    L = np.column_stack([-T[:, 1], T[:, 0]])
    inner = xy + L * 6.0  # offset larger than the radius -> folds
    fixed = fix_folds(inner, T)
    steps = np.einsum("ij,ij->i", np.diff(fixed, axis=0), T[1:])
    assert np.all(steps >= -1e-9)


def test_walls_face_outwards():
    xy = resample(np.array([[0, 0], [100, 0]], float), 2.0)
    ln = RoadLine(xy, np.zeros(len(xy)), np.full(len(xy), 3.5))
    mb = MeshBuilder()
    G.build_walls(ln, mb)
    pos, uv, nrm, idx = mb.arrays()
    tri_n = _tri_normals(pos, idx)
    # geometric winding agrees with the supplied normals
    assert np.all((tri_n * nrm[idx[:, 0]]).sum(1) > 0)
    # inner faces of the left wall (y > 0) point towards the road (-y)
    left_inner = (pos[idx[:, 0], 1] > 0) & (np.abs(nrm[idx[:, 0], 1]) > 0.9) & (pos[idx].mean(1)[:, 1] < 5.35)
    assert np.all(nrm[idx[left_inner, 0], 1] < 0)


def test_terrain_flattened_under_road_and_blends_out():
    samples = np.column_stack([np.arange(0, 100, 1.0), np.zeros(100), np.full(100, 10.0), np.full(100, 3.5)])
    model = G.TerrainModel(lambda xy: np.full(len(xy), 25.0), samples)
    h = model.height(np.array([[50.0, 0.0], [50.0, 5.0], [50.0, 15.0], [50.0, 60.0], [50.0, 4.5]]))
    assert h[0] < 10.0 - 0.3  # under the road
    assert 9.9 < h[1] < 10.0 - 0.04  # shoulder outer edge: just below the shoulder surface
    shoulder_surface_at_4_5 = 10.0 - 0.04 * (4.5 - 3.5) / G.SHOULDER
    assert h[4] < shoulder_surface_at_4_5  # never pokes through the shoulder
    assert 10.0 < h[2] < 25.0  # blending back to natural ground
    assert h[3] == 25.0  # natural terrain far away


def test_cumlen():
    assert cumlen(np.array([[0, 0], [3, 4], [3, 8]], float))[-1] == 9.0
