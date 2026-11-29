import numpy as np
from shapely.geometry import LineString, box

from app.pipeline import geometry as G
from app.pipeline.build import merge_missing_buildings
from app.pipeline.furniture import build_furniture
from app.pipeline.meshutil import MeshBuilder, resample
from app.pipeline.network import (Network, RoadLine, apply_structures, clean_struct, junction_pads,
                                  pad_height, road_samples, struct_code)
from app.services.osm_features import Building


def _valley(xy):
    """Natural ground: a 40 m deep valley around x = 0."""
    return -40.0 * np.exp(-(xy[:, 0] / 60.0) ** 2)


def _line(x0, x1, y=0.0, h=None, struct=None):
    xy = resample(np.array([[x0, y], [x1, y]], float), 2.0)
    ln = RoadLine(xy, np.zeros(len(xy)) if h is None else h(xy), np.full(len(xy), 3.5))
    if struct is not None:
        ln.struct = struct(xy)
    return ln


def test_struct_codes_and_cleaning():
    assert struct_code({"bridge": "yes"}) == 1 and struct_code({"bridge": "viaduct"}) == 1
    assert struct_code({"tunnel": "yes"}) == 2
    assert struct_code({"tunnel": "building_passage"}) == 0 and struct_code({"bridge": "no"}) == 0
    st = np.array([0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0], np.int8)
    out = clean_struct(st, min_run=3)
    assert out[2] == 0  # lone blip removed
    assert (out[7:15] == 1).all()  # short gap inside a bridge filled


def test_bridge_deck_is_straight_over_a_valley():
    ln = _line(-200, 200, h=_valley, struct=lambda xy: (np.abs(xy[:, 0]) < 120).astype(np.int8))
    apply_structures(ln, _valley, [], ramp_approaches=True)
    mid = np.abs(ln.xy[:, 0]) < 100
    assert np.ptp(ln.h[mid]) < 0.6  # nearly flat deck instead of a 40 m dip
    assert ln.h[np.argmin(np.abs(ln.xy[:, 0]))] > -1.0


def test_bridge_clears_a_road_underneath():
    flat = lambda xy: np.zeros(len(xy))  # noqa: E731
    ln = _line(-150, 150, h=flat, struct=lambda xy: (np.abs(xy[:, 0]) < 60).astype(np.int8))
    under = LineString([(0, -50), (0, 50)])  # perpendicular road at ground level
    apply_structures(ln, flat, [under], ramp_approaches=True)
    k = np.argmin(np.abs(ln.xy[:, 0]))
    assert ln.h[k] >= 5.4  # clearance over the road below
    grade = np.abs(np.diff(ln.h)) / 2.0
    outside = np.abs(ln.xy[1:, 0]) > 62
    assert grade[outside].max() <= 0.071  # approach ramps are grade-limited


def test_terrain_stays_below_all_roads_and_under_bridge_decks():
    # road A at 0 m; road B 10 m away at 4 m (switchback); bridge deck C at 12 m over A
    a = _line(-100, 100, y=0.0)
    b = _line(-100, 100, y=10.0, h=lambda xy: np.full(len(xy), 4.0))
    c = _line(-60, 60, y=0.0, h=lambda xy: np.full(len(xy), 12.0), struct=lambda xy: np.ones(len(xy), np.int8))
    c.xy = np.column_stack([np.zeros(len(c.xy)), c.xy[:, 0]])  # rotate: crosses A
    net = Network([a, b, c], a, [])
    model = G.TerrainModel(lambda xy: np.full(len(xy), 6.0), road_samples(net))
    pts = np.array([[0.0, 3.5], [0.0, 6.5], [30.0, 5.0]])  # A's shoulder, B's shoulder, between
    hz = model.height(pts)
    assert hz[0] < 0.0  # below A, even though B is nearer-high
    assert hz[1] < 4.0  # below B
    under_c = model.height(np.array([[0.0, 30.0]]))[0]
    assert under_c <= 12.0 - G.DECK_DEPTH - 0.3  # capped under the deck


def test_junction_pad_tilts_with_roads():
    up = lambda xy: 0.1 * xy[:, 0]  # noqa: E731  10 % slope along x
    a = _line(-50, 0, h=up)
    b = _line(0, 50, h=up)
    net = Network([a, b], a, [(np.array([0.0, 0.0]), 0.0, 6.0)])
    (pad,) = junction_pads(net)
    c, ch, rim, rh = pad
    east = rh[np.argmax(rim[:, 0])]
    west = rh[np.argmin(rim[:, 0])]
    assert east - west > 0.8  # follows the slope (flat disc would give 0)
    assert abs(pad_height(pad, np.array([[0.0, 0.0]]))[0] - ch) < 1e-9


def test_bridge_meshes():
    ln = _line(-100, 100, h=lambda xy: np.full(len(xy), 20.0),
               struct=lambda xy: (np.abs(xy[:, 0]) < 80).astype(np.int8))
    model = G.TerrainModel(lambda xy: np.zeros(len(xy)), np.array([[1e4, 1e4, 0, 3.5, 0, 0]]))
    c, s, r = MeshBuilder(), MeshBuilder(), MeshBuilder()
    assert G.build_structures(ln, model, c, s, r) == 1
    assert not c.empty() and not r.empty() and not s.empty()  # deck, parapets, pillars
    spos = s.arrays()[0]
    assert spos[:, 2].min() < 0 and spos[:, 2].max() <= 20.0 - G.DECK_DEPTH + 1e-6


def test_furniture_placement():
    ln = _line(-100, 100)
    ln.lit = True
    net = Network([ln], ln, [])
    model = G.TerrainModel(lambda xy: np.zeros(len(xy)), road_samples(net))
    items = [(0.0, 0.0, "traffic_signals", {}), (20.0, 1.0, "stop", {}), (-30.0, 0.0, "crossing", {"crossing": "zebra"})]
    meshes, counts, _ = build_furniture(net, model, items)
    assert counts["traffic_signals"] == 1 and counts["signs"] == 1 and counts["crossings"] == 1
    assert counts["street_lamps"] >= 4  # automatic lamps along a lit road
    poles = meshes["poles"].arrays()[0]
    assert np.abs(poles[:, 1]).min() > 3.5 + G.SHOULDER  # poles stand beyond the shoulder
    zebra = meshes["zebra"].arrays()[0]
    assert np.abs(zebra[:, 1]).max() <= 3.5 + 1e-6  # stripes stay on the carriageway


def test_overture_merge_skips_overlaps():
    osm = [Building(box(0, 0, 1, 1), None, None)]
    extra = [Building(box(0.1, 0.1, 0.9, 0.9), None, None), Building(box(5, 5, 6, 6), None, None)]
    out = merge_missing_buildings(osm, extra)
    assert len(out) == 1 and out[0].polygon.bounds == (5.0, 5.0, 6.0, 6.0)


def test_crossroads_surface_has_no_lip():
    """Four roads meeting at a junction on a slope: the drivable top surface (lanes, shoulders,
    pad) must have no step a car would feel."""
    slope = lambda xy: 0.04 * xy[:, 0] + 0.02 * xy[:, 1]  # noqa: E731
    arms = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        xy = resample(np.array([[0.0, 0.0], [60.0 * dx, 60.0 * dy]]), 2.0)
        arms.append(RoadLine(xy, slope(xy), np.full(len(xy), 3.5), kind="residential", ends=("J", f"free{dx}{dy}")))
    for i, ln in enumerate(arms):
        ln.lift = 0.0015 * i
    net = Network(arms, arms[0], [(np.array([0.0, 0.0]), 0.0, 3.5 + G.SHOULDER + 0.5)])
    roads, sh, jn = G.build_road_surfaces(net)
    top = G.MeshTop(*roads.values(), sh, jn)
    # transects every 0.5 m across the junction, sampled every 1 cm: a step (lip) keeps its
    # size at any spacing, a fold where two roads that disagree at a corner meet does not
    t = np.arange(-9.0, 9.0001, 0.01)
    for c in np.arange(-9.0, 9.0001, 0.5):
        for pts in (np.column_stack([t, np.full_like(t, c)]), np.column_stack([np.full_like(t, c), t])):
            z = top(pts, 0.0)
            dz = np.abs(np.diff(z))
            ok = np.isfinite(dz)
            assert (dz[ok] - 0.5 * 0.01).max() < 0.005  # beyond a 50 % slope: < 5 mm
