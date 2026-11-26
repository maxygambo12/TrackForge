import math

import numpy as np

from app.geo.projection import LocalProjection, ac_to_enu, enu_to_ac, lonlat_to_pixel, metres_per_pixel


def test_origin_maps_to_zero():
    p = LocalProjection(7.42, 43.73)
    x, y = p.fwd(7.42, 43.73)
    assert abs(float(x)) < 1e-6 and abs(float(y)) < 1e-6


def test_round_trip_sub_millimetre():
    p = LocalProjection(-122.42, 37.77)
    rng = np.random.default_rng(0)
    lon = -122.42 + rng.uniform(-0.05, 0.05, 200)
    lat = 37.77 + rng.uniform(-0.05, 0.05, 200)
    x, y = p.fwd(lon, lat)
    lon2, lat2 = p.inv(x, y)
    assert np.max(np.abs(lon2 - lon)) < 1e-9
    assert np.max(np.abs(lat2 - lat)) < 1e-9


def test_metric_distances_match_geodesic():
    # 0.01 deg of latitude ~ 1111 m; east-west distance scales with cos(lat)
    p = LocalProjection(9.0, 45.0)
    x, y = p.fwd(9.0, 45.01)
    assert abs(float(y) - 1111.4) < 2.0
    x, y = p.fwd(9.01, 45.0)
    assert abs(float(x) - 111_319.5 * 0.01 * math.cos(math.radians(45))) < 2.0


def test_enu_to_ac_is_rotation_and_invertible():
    v = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]])
    a = enu_to_ac(v)
    np.testing.assert_allclose(a, [[1, 3, -2], [-4, -6, -5]])
    np.testing.assert_allclose(ac_to_enu(a), v)
    # determinant +1: a rotation, so triangle winding is preserved
    m = enu_to_ac(np.eye(3))
    assert abs(np.linalg.det(m) - 1.0) < 1e-12


def test_slippy_pixels():
    x, y = lonlat_to_pixel(0.0, 0.0, 0)
    assert abs(float(x) - 128) < 1e-9 and abs(float(y) - 128) < 1e-9
    assert abs(metres_per_pixel(0.0, 0) - 156543.03) < 0.1
