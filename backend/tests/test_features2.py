import numpy as np
import shapely
from shapely.geometry import LineString, box

from app.geo.projection import LocalProjection
from app.pipeline import real3d as R
from app.pipeline import water as W
from app.pipeline.meshutil import MeshBuilder
from app.pipeline.package import ext_config_ini


def _ground(xy):
    xy = np.atleast_2d(xy)
    return 100.0 + 0.01 * xy[:, 0]  # gentle slope east


def test_lake_bed_is_carved_under_a_water_surface():
    lake = box(0, 0, 100, 60)
    road = LineString([(-50, 30), (150, 30)]).buffer(4)  # a causeway across it
    bodies = W.water_bodies([lake], _ground, keep_out=road, domain=box(-200, -200, 300, 300))
    assert len(bodies) == 2  # the road splits the lake
    for w in bodies:
        assert not w.poly.intersects(road.buffer(-0.01))
    fn = W.carve(_ground, bodies)
    inside = np.array([[50.0, 10.0], [20.0, 50.0]])
    lvl = np.concatenate([b.level_at(inside[i:i + 1]) for i, b in
                          enumerate([next(b for b in bodies if b.poly.contains(shapely.Point(*p))) for p in inside])])
    assert (fn(inside) <= lvl - W.BED + 1e-6).all()  # bed under the water
    shore = np.array([[50.0, 0.05]])
    assert abs(fn(shore)[0] - _ground(shore)[0]) < 0.05  # banks stay where they are
    outside = np.array([[-20.0, -20.0], [130.0, 80.0]])
    assert np.allclose(fn(outside), _ground(outside))
    mb = MeshBuilder()
    assert W.water_mesh(bodies, mb) == 2
    pos, uv, nrm, idx = mb.arrays()
    assert len(idx) > 20 and np.allclose(nrm[:, 2], 1.0)
    cen = pos[idx].mean(axis=1)
    assert shapely.contains_xy(lake, cen[:, 0], cen[:, 1]).all()  # surface stays in the lake


def test_water_tags():
    from app.services.osm_features import _is_water

    assert _is_water({"natural": "water", "water": "lake"})
    assert _is_water({"waterway": "riverbank"}) and _is_water({"landuse": "reservoir"})
    assert not _is_water({"natural": "water", "water": "wastewater"})
    assert not _is_water({"landuse": "basin", "basin": "detention"})  # usually dry
    assert not _is_water({"natural": "water", "building": "yes"})


def test_street_lights_in_the_shader_patch_config():
    ini = ext_config_ini(["terrain_grass"], [], [(1.0, 7.5, -3.0), (40.0, 7.5, -3.0)], "street_lamp_glow")
    assert ini.count("[LIGHT_") == 2 and "POSITION = 40.00, 7.50, -3.00" in ini
    assert "MATERIALS = street_lamp_glow" in ini and "KEY_0 = ksEmissive" in ini
    assert "[LIGHT_" not in ext_config_ini(["terrain_grass"], [])


class _Flat:
    mosaic = None

    def sample(self, lon, lat):
        return np.full(np.shape(lon), 10.0)


class _Survey:
    """Laser ground 2 m higher than the coarse map (another vertical datum) with a 1 m ditch
    along y = 300, covering x < 1500 only."""
    name = "survey"

    def covers(self, area_ll):
        return True

    def grids(self, cx, cy, proj):
        g = 12.0 - 1.0 * (np.abs(cy - 300) < 2)
        g = np.where(cx < 1500, g, np.nan)
        return g + 0.0, g


def test_laser_ground_matches_datum_and_fades_out():
    proj = LocalProjection(5.0, 52.0)
    dom = box(0, 0, 2400, 600)
    hm = R.lidar_ground([_Survey()], dom, proj, _Flat())
    assert hm.tiles and hm.used == {"survey": 3}

    def h(x, y):
        lon, lat = proj.inv(np.array([float(x)]), np.array([float(y)]))
        return float(hm.sample(lon, lat)[0])

    assert abs(h(500, 100) - 10.0) < 0.05  # datum matched: no 2 m jump
    assert h(500, 300) < 9.4  # the ditch is there
    assert abs(h(2200, 100) - 10.0) < 1e-6  # coarse map past the survey
    xs = np.arange(1300, 1700, 2.0)
    prof = np.array([h(x, 300) for x in xs])
    assert np.abs(np.diff(prof)).max() < 0.1  # the ditch fades out, no step at the edge


def test_ponds_are_flat_and_rivers_fall():
    pond = box(0, 0, 80, 60)
    river = LineString([(0, 200), (1500, 200)]).buffer(10, cap_style="flat")
    bodies = W.water_bodies([pond, river], _ground, domain=box(-100, -100, 1700, 400))
    by_area = sorted(bodies, key=lambda b: b.poly.area)
    p, r = by_area
    pts = np.array([[5.0, 30.0], [75.0, 30.0]])
    assert abs(np.ptp(p.level_at(pts))) < 1e-6  # flat pond on sloping ground
    rp = np.array([[100.0, 200.0], [1400.0, 200.0]])
    lv = r.level_at(rp)
    assert lv[1] - lv[0] > 10  # the river follows the valley down (13 m over 1.3 km)


def test_tile_grids_are_shared_between_passes(tmp_path):
    from app.pipeline.real3d import GridCache

    class Counting(_Survey):
        calls = 0

        def grids(self, cx, cy, proj):
            type(self).calls += 1
            return super().grids(cx, cy, proj)

    proj = LocalProjection(5.0, 52.0)
    dom = box(0, 0, 1100, 500)
    cache = GridCache(tmp_path / "tiles")
    hm1 = R.lidar_ground([Counting()], dom, proj, _Flat(), grid_cache=cache)
    n = Counting.calls
    b, trees, covered, used = R.lidar_buildings_and_trees([Counting()], dom, proj, grid_cache=cache)
    assert Counting.calls == n and used == {"survey": 2}  # second pass: no new reads
    hm2 = R.lidar_ground([Counting()], dom, proj, _Flat())  # same result without the cache
    lon, lat = proj.inv(np.array([100.0, 300.0]), np.array([300.0, 100.0]))
    assert np.allclose(hm1.sample(lon, lat), hm2.sample(lon, lat), atol=1e-4)
    cache.clear()
    assert not (tmp_path / "tiles").exists()


def test_sea_is_on_the_right_of_the_coastline():
    dom = box(0, -300, 1000, 300)
    coast = [LineString([(-50, 20), (300, 0), (700, 40), (1050, 10)])]  # heading east: sea to the south
    sea = W.sea_polygons(coast, dom)
    assert len(sea) == 1
    s = sea[0]
    assert s.contains(shapely.Point(500, -200)) and not s.contains(shapely.Point(500, 200))
    assert abs(s.area - 1000 * 300) < 0.1 * 1000 * 300
    road = LineString([(0, -100), (1000, -100)]).buffer(5)  # a causeway out to sea
    bodies = W.sea_bodies(coast, dom, keep_out=road)
    assert all(not b.poly.intersects(road.buffer(-0.01)) for b in bodies)
    assert all(np.allclose(b.level, W.SEA_LEVEL) for b in bodies)
    # reversed line: the sea is now north
    rev = [LineString(list(coast[0].coords)[::-1])]
    assert W.sea_polygons(rev, dom)[0].contains(shapely.Point(500, 200))
    assert W.sea_polygons([LineString([(0, 1000), (100, 1000)])], dom) == []  # no coast here
