import numpy as np
from shapely.geometry import Point

from app.pipeline.heights import solve_heights
from app.pipeline.meshutil import resample
from app.pipeline.network import RoadLine, main_band


def _line(x0, x1, y=0.0, dem=None, struct=None, kind="main", ends=(None, None)):
    xy = resample(np.array([[x0, y], [x1, y]], float), 2.0)
    ln = RoadLine(xy, np.zeros(len(xy)), np.full(len(xy), 3.5), kind=kind, ends=ends)
    ln.h_dem = np.zeros(len(xy)) if dem is None else dem(xy)
    ln.h = ln.h_dem.copy()
    if struct is not None:
        ln.struct = struct(xy)
    return ln


def _grade(ln):
    return np.abs(np.diff(ln.h)) / np.linalg.norm(np.diff(ln.xy, axis=0), axis=1)


def test_long_viaduct_meets_the_ground_at_both_ends():
    # 1.2 km viaduct over a 150 m deep valley; the far bank is 60 m higher than the near one
    def dem(xy):
        x = xy[:, 0]
        return 60.0 * (x > 0) - 150.0 * np.exp(-(x / 300.0) ** 2)
    ln = _line(-1000, 1000, dem=dem, struct=lambda xy: (np.abs(xy[:, 0]) < 600).astype(np.int8))
    solve_heights([ln], ln)
    off = np.abs(ln.xy[:, 0]) > 700  # ordinary road beyond the abutments
    assert np.abs(ln.h - ln.h_dem)[off].max() < 2.0  # not dragged off the ground
    assert _grade(ln).max() < 0.125  # no steep entry/exit
    deck = np.abs(ln.xy[:, 0]) < 550
    assert np.abs(np.diff(_grade(ln)[deck[:-1] & deck[1:]])).max() < 0.005  # deck spans straight


def test_main_band_leaves_out_bridge_decks():
    ln = _line(-200, 200, struct=lambda xy: (np.abs(xy[:, 0]) < 100).astype(np.int8))
    full, skip = main_band(ln), main_band(ln, skip_structures=True)
    under_deck, on_road = Point(0, 0), Point(150, 0)
    assert full.contains(under_deck) and not skip.contains(under_deck)  # roads below aren't cut there
    assert skip.contains(on_road)  # ordinary road still cuts side roads


def test_overlapping_roads_meet_flush():
    # a side road shares the main road's pavement for 20 m, then climbs away up a hill
    a = _line(-100, 100, y=0.0, kind="residential")
    xy = resample(np.array([[0, 1.5], [20, 1.5], [120, 60]], float), 2.0)
    b = RoadLine(xy, np.zeros(len(xy)), np.full(len(xy), 3.5), kind="residential")
    b.h_dem = 0.6 + 0.1 * np.maximum(xy[:, 0] - 5.0, 0.0)
    b.h = b.h_dem.copy()
    solve_heights([a, b])
    shared = xy[:, 0] <= 18
    ha = np.interp(xy[shared, 0], a.xy[:, 0], a.h)
    assert np.abs(b.h[shared] - ha).max() < 0.02  # was ~4 cm with a weak overlap pull


def test_grade_limit_pulls_to_the_limit_not_flat():
    ln = _line(0, 200, dem=lambda xy: 0.25 * xy[:, 0], kind="residential")  # 25 % hill, limit 15 %
    solve_heights([ln])
    g = _grade(ln)
    assert g.max() <= 0.16
    assert np.median(g) > 0.12  # still climbs; not flattened


def test_short_bridge_in_a_valley_gets_long_vertical_curves():
    # 50 m bridge at the bottom of a V valley (8 % slopes either side)
    def dem(xy):
        return 0.08 * np.abs(xy[:, 0]) - 6.0 * (np.abs(xy[:, 0]) < 25)
    ln = _line(-400, 400, dem=dem, struct=lambda xy: (np.abs(xy[:, 0]) < 25).astype(np.int8))
    solve_heights([ln], ln)
    s, h = ln.s[: len(ln.h)], ln.h
    k = 5  # curvature over 10 m baselines
    kap = np.abs(h[2 * k:] - 2 * h[k:-k] + h[:-2 * k]) / ((s[2 * k:] - s[k:-k]) * (s[k:-k] - s[:-2 * k]))
    near = np.abs(ln.xy[k:-k, 0]) < 100
    assert 1.0 / kap[near].max() > 1000.0  # sag radius > 1 km: no bump at the bridge ends
