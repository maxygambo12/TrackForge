"""Offline tests for road snapping / routing (synthetic graph, no network)."""
from app.services.overpass import Way
from app.services.routing import snap_path

D = 0.001  # ~111 m of latitude

# An L-shaped road plus a dead-end spur:
#   (0,2D)
#     |
#   (0,D)---(D,D)
#     |
#   (0,0)
WAYS = [
    Way(1, [1, 2, 3], [(0.0, 0.0), (0.0, D), (0.0, 2 * D)]),
    Way(2, [2, 4], [(0.0, D), (D, D)]),
]


def test_snaps_onto_nearest_segment():
    r = snap_path(WAYS, [(0.0001, 0.0005)])
    lon, lat = r["snapped"][0]
    assert abs(lon) < 1e-6 and abs(lat - 0.0005) < 1e-6
    assert r["unsnapped"] == []


def test_routes_through_junction():
    # From the bottom stem to the east spur: path must pass via the junction (0, D).
    r = snap_path(WAYS, [(0.0, 0.0002), (0.0009, D)])
    assert any(abs(p[0]) < 1e-6 and abs(p[1] - D) < 1e-6 for p in r["path"])
    assert r["path"][0][1] < r["path"][-1][1]


def test_far_points_stay_unsnapped():
    r = snap_path(WAYS, [(0.0, 0.0), (0.05, 0.05)])
    assert r["unsnapped"] == [1]
    assert r["path"][-1] == [0.05, 0.05]
