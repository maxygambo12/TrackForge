import io

import numpy as np
import shapely
from shapely.geometry import box

from app.geo.projection import LocalProjection
from app.pipeline import real3d as R
from app.services import dsm


def _surface(seed=0, size=120):
    """Surface / terrain grids (row 0 = south, 1 m): ground 50 m, a 14 x 10 m gabled house
    (planes) at x 20-34, y 20-30, a rough 16 m tree crown at (80, 80)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] + 0.5
    ground = np.full((size, size), 50.0)
    surf = ground.copy()
    house = (xx > 20) & (xx < 34) & (yy > 20) & (yy < 30)
    surf[house] = 56.0 + 2.5 * (1 - np.abs(yy[house] - 25) / 5)  # ridge along x
    d = np.hypot(xx - 80, yy - 80)
    tree = d < 6
    surf[tree] = 50 + 16 * (1 - (d[tree] / 7) ** 2) + rng.normal(0, 0.8, tree.sum())
    return surf, ground, house


def test_height_grids_find_the_house_not_the_tree():
    surf, ground, house = _surface()
    g = R._raster_grids(surf, ground)
    bmask, hag, vegh, planar = R._classify(*g, raster=True)
    assert bmask[house].mean() > 0.8  # the roof is found ...
    assert not bmask[74:86, 74:86].any()  # ... and the crown is not a roof
    r, c, th, tw = R.tree_peaks(vegh, 1.0)
    assert len(r) >= 1 and np.hypot(c.mean() - 80, r.mean() - 80) < 4 and th.max() > 12
    assert not (vegh[20:30, 20:34] > 0).any()  # and the roof is no tree


def test_terrain_holes_take_the_nearest_ground():
    surf, ground, _ = _surface()
    ground[20:31, 20:35] = np.nan  # terrain models leave holes under buildings
    g = R._raster_grids(surf, ground)
    assert np.isfinite(g[0]).all() and abs(g[0][25, 27] - 50.0) < 1e-6


class _Fake(dsm.RasterProvider):
    def __init__(self, name, box_ll, value):
        self.name, self.bbox, self.value = name, box_ll, value

    def grids(self, cx, cy, proj):
        if self.value is None:
            return None
        surf, ground, _ = _surface(size=cx.shape[0])
        return np.roll(surf, (40, 40), (0, 1)), ground  # past the tile margin: house at ENU x 20-34, y 20-30


def test_each_tile_uses_the_first_source_with_data():
    proj = LocalProjection(5.0, 52.0)
    empty = _Fake("empty", (4.0, 51.0, 6.0, 53.0), None)  # claims the area, has no data
    far = _Fake("far", (100.0, 0.0, 101.0, 1.0), 1)  # elsewhere in the world
    real = _Fake("real", (4.0, 51.0, 6.0, 53.0), 1)
    dom = box(0, 0, 500, 500)
    b, trees, covered, used = R.lidar_buildings_and_trees([empty, far, real], dom, proj)
    assert used == {"real": 1} and covered.area > 0.99 * dom.area
    _, _, covered, used = R.lidar_buildings_and_trees([empty, far], dom, proj)
    assert used == {} and covered.is_empty


def test_mapped_buildings_get_their_measured_height():
    proj = LocalProjection(5.0, 52.0)
    real = _Fake("real", (4.0, 51.0, 6.0, 53.0), 1)
    house = box(20, 20, 34, 30)
    shed = box(50, 50, 53, 53)  # mapped, but nothing stands there now
    measured = {}
    b, trees, _, _ = R.lidar_buildings_and_trees([real], box(0, 0, 500, 500), proj,
                                                 footprints=[house, shed], measured=measured)
    assert set(measured) == {0}
    assert b == []  # height grids measure mapped buildings, never invent them
    h, roof = measured[0]
    assert abs(h - 8.4) < 0.8 and roof > 1.2


def test_decode_ascii_grid_and_multipart_tiff():
    import rasterio
    from rasterio.transform import from_origin

    asc = ("ncols 4\nnrows 2\nxllcorner 100\nyllcorner 200\ncellsize 1\nNODATA_value -9999\n"
           "1 2 3 4\n5 6 7 -9999\n").encode()
    a = dsm._decode(b"\r\n--wcs\r\nContent-Type: image/x-aaigrid\r\n\r\n" + asc + b"\r\n--wcs--", (100, 200, 104, 202), 1.0)
    assert a.shape == (2, 4) and a[0, 0] == 1 and a[1, 2] == 7 and np.isnan(a[1, 3])

    buf = io.BytesIO()
    with rasterio.open(buf, "w", driver="GTiff", width=4, height=2, count=1, dtype="float32", crs="EPSG:28992",
                       transform=from_origin(100, 202, 1, 1), nodata=-9999) as ds:
        ds.write(np.array([[1, 2, 3, 4], [5, 6, 7, -9999]], np.float32), 1)
    tif = buf.getvalue()
    b = dsm._decode(b"--wcs\r\nContent-Type: text/xml\r\n\r\n<gml/>\r\n--wcs\r\nContent-Type: image/tiff\r\n\r\n" + tif,
                    (100, 200, 104, 202), 1.0)
    assert b.shape == (2, 4) and b[0, 3] == 4 and np.isnan(b[1, 3])


def test_every_country_is_registered():
    from app.services.lidar import PROVIDERS, providers_for

    names = " ".join(p.name for p in PROVIDERS)
    for c in ("USGS", "AHN", "England", "France", "Flanders", "NRW", "Poland", "Switzerland", "Canada", "New Zealand"):
        assert c in names
    paris = box(2.33, 48.85, 2.36, 48.87)
    assert [type(p).__name__ for p in providers_for(paris)] == ["FranceLidarHD"]
    assert providers_for(box(20.0, 0.0, 20.1, 0.1)) == []  # the middle of the Gulf of Guinea


class _Down(_Fake):
    calls = 0

    def grids(self, cx, cy, proj):
        type(self).calls += 1
        raise IOError("service down")


def test_a_service_that_is_down_is_skipped_quickly():
    proj = LocalProjection(5.0, 52.0)
    down = _Down("down", (4.0, 51.0, 6.0, 53.0), 1)
    real = _Fake("real", (4.0, 51.0, 6.0, 53.0), 1)
    dom = box(0, 0, 3000, 600)  # 5 tiles
    _, _, covered, used = R.lidar_buildings_and_trees([down, real], dom, proj)
    assert used == {"real": 5} and _Down.calls == 2


def test_rate_limits_are_waited_out(monkeypatch):
    import requests

    calls = []

    class R:
        def __init__(self, code):
            self.status_code, self.headers, self.content = code, {}, b"ok"

    seq = [429, 429, 200]
    monkeypatch.setattr(requests, "get", lambda *a, **k: (calls.append(1), R(seq[len(calls) - 1]))[1])
    slept = []
    monkeypatch.setattr("time.sleep", lambda s: slept.append(s))
    assert dsm._http("http://x", backoff=(1, 2, 3)) == b"ok"
    assert slept == [1, 2]
    calls.clear(); slept.clear()
    seq = [429] * 10
    try:
        dsm._http("http://x", backoff=(1, 2))
        raise AssertionError("should fail")
    except IOError as ex:
        assert "limiting requests" in str(ex)
