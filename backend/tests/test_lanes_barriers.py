import numpy as np
from shapely.geometry import Point

from app.pipeline import geometry as G
from app.pipeline.meshutil import MeshBuilder, resample
from app.pipeline.network import (Network, RoadLine, _carriageway_filter, _clean_runs, is_oneway, lanes_from_tags,
                                  main_band, road_samples)
from app.pipeline.textures import asphalt


def _line(x0, x1, y=0.0, hw=3.5, **kw):
    xy = resample(np.array([[x0, y], [x1, y]], float), 2.0)
    return RoadLine(xy, np.zeros(len(xy)), np.full(len(xy), hw), **kw)


def test_lanes_and_oneway_from_tags():
    assert is_oneway({"highway": "motorway"})  # implied by OSM
    assert not is_oneway({"highway": "motorway", "oneway": "no"})
    assert is_oneway({"highway": "primary", "junction": "roundabout"})
    assert lanes_from_tags({"highway": "motorway"}) == 2  # one carriageway
    assert lanes_from_tags({"highway": "primary", "lanes": "3", "oneway": "yes"}) == 3
    assert lanes_from_tags({"highway": "residential", "width": "10.5"}) == 3
    assert lanes_from_tags({"highway": "secondary_link"}) == 1


def test_short_lane_blips_are_merged():
    v = np.array([4] * 50 + [6] * 5 + [4] * 50 + [7] * 40)
    out = _clean_runs(v, 20)
    assert (out[:105] == 4).all() and (out[105:] == 7).all()


def test_road_surface_splits_where_lanes_change():
    ln = _line(0, 200)
    ln.lanes = np.where(ln.xy[:, 0] < 100, 2, 3)
    ln.oneway = np.where(ln.xy[:, 0] < 100, False, True)
    roads, sh = {}, MeshBuilder()
    G.build_road(ln, roads, sh)
    assert set(roads) == {2 * 2 + 0, 3 * 2 + 1}
    a = roads[4].arrays()[0][:, 0]
    b = roads[7].arrays()[0][:, 0]
    assert a.max() <= 101 and b.min() >= 97  # meet at the change, sharing the seam


def test_lane_texture_has_a_divider_per_lane():
    img = np.asarray(asphalt(lanes=3, oneway=True).convert("L"), float)
    row = img[5]  # inside the first dash
    lo, hi = 0.055, 0.945
    for k in (1, 2):
        u = lo + (hi - lo) * k / 3
        assert row[int(u * img.shape[1])] > 180  # white divider
    assert row[int(0.5 * img.shape[1])] < 140  # no centre line on a 3-lane one-way road


def test_deck_band_only_covers_the_bridge():
    ln = _line(-200, 200)
    ln.struct = (np.abs(ln.xy[:, 0]) < 50).astype(np.int8)
    deck = main_band(ln, only_structures=True)
    assert deck.contains(Point(0, 0))
    assert deck.bounds[0] > -60 and deck.bounds[2] < 60
    assert main_band(_line(0, 100), only_structures=True) is None


def test_other_carriageway_is_recognised():
    main = _line(0, 1000)
    keep = _carriageway_filter(main)
    other = np.array([[1000.0, 18.0], [0.0, 18.0]])  # the opposite carriageway, 18 m away
    assert keep(other, {"highway": "motorway", "oneway": "yes"})
    assert not keep(other, {"highway": "residential", "oneway": "yes"})  # not a major road
    assert not keep(np.array([[500.0, -300.0], [500.0, 300.0]]), {"highway": "motorway"})  # crossing
    assert not keep(np.array([[0.0, 0.5], [1000.0, 0.5]]), {"highway": "motorway"})  # its own carriageway


def test_barriers_never_stand_on_a_road():
    road = _line(-100, 100)
    net = Network([road], road, [])
    model = G.TerrainModel(lambda xy: np.zeros(len(xy)), road_samples(net))
    along = (np.array([[-50.0, 4.2], [50.0, 4.2]]), "guard_rail")  # on the shoulder: kept
    across = (np.array([[0.0, -30.0], [0.0, 30.0]]), "jersey_barrier")  # across the road: cut there
    rail, conc = MeshBuilder(), MeshBuilder()
    G.build_barriers([along, across], net, model, rail, conc)
    rp = rail.arrays()[0]
    assert len(rp) and np.ptp(rp[:, 0]) > 90
    cp = conc.arrays()[0]
    assert len(cp) and not (np.abs(cp[:, 1]) < 3.4).any()  # nothing on the lanes
