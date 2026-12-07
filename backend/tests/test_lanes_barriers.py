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


def test_tunnels_meeting_underground_stay_tunnels_at_the_junction():
    """Tunnel pieces that meet each other at a node are inside the tunnel there (not portals):
    pulling those ends to the elevation data would drag the tunnel to the hill surface."""
    from shapely.geometry import box
    from app.geo.projection import LocalProjection
    from app.pipeline.build import FlatHeightmap
    from app.pipeline.network import _network_lines
    from app.services.overpass import Way

    lon0, lat0, d = 7.42, 43.73, 0.001  # ~80-110 m steps
    P = {1: (lon0, lat0), 2: (lon0 + d, lat0), 3: (lon0 + 2 * d, lat0), 4: (lon0 + d, lat0 + d), 5: (lon0 - d, lat0)}
    tun = {"highway": "service", "tunnel": "yes"}
    ways = [Way(10, [5, 1], [P[5], P[1]], {"highway": "residential"}),  # ordinary road up to the portal at 1
            Way(11, [1, 2], [P[1], P[2]], tun), Way(12, [2, 3], [P[2], P[3]], tun), Way(13, [2, 4], [P[2], P[4]], tun)]
    proj = LocalProjection.for_points(list(P.values()))
    poly = box(-500, -500, 500, 500)
    lines, _ = _network_lines(poly, ways, proj, FlatHeightmap())
    at = {}
    for ln in lines:
        for side, key in enumerate(ln.ends):
            at.setdefault(key, []).append(int(ln.st()[0 if side == 0 else -1]))
    assert at[2] == [2, 2, 2]  # underground junction: inside the tunnel
    assert sorted(at[1]) == [0, 0]  # portal: the tunnel meets ordinary road here


def test_underground_dead_end_is_not_a_portal():
    from app.pipeline.network import _bury_dead_end_tunnels

    deep = _line(0, 100, ends=("J", "X"))  # tunnel ending deep inside a hill
    deep.struct = np.full(len(deep.xy), 2, np.int8); deep.struct[[0, -1]] = 0
    deep.h_dem = np.full(len(deep.xy), 30.0)  # hill surface 30 m above the road
    portal = _line(0, 100, y=50, ends=("K", "Y"))  # tunnel ending at a real portal
    portal.struct = deep.struct.copy()
    portal.h_dem = np.full(len(portal.xy), 0.5)
    _bury_dead_end_tunnels([deep, portal])
    assert deep.struct[-1] == 2 and deep.struct[0] == 2  # both ends underground (no other road there)
    assert portal.struct[-1] == 0 and portal.struct[0] == 0  # at ground level: real portals


def test_main_roads_own_street_does_not_overlap_its_deck():
    """An ordinary OSM way continuing along the route onto its bridge (OSM's bridge starts later
    than the route's) is the same surface: cut at the deck. A road crossing under is kept."""
    from shapely.geometry import box
    from app.geo.projection import LocalProjection
    from app.pipeline.build import FlatHeightmap
    from app.pipeline.network import _network_lines
    from app.services.overpass import Way

    proj = LocalProjection.for_points([(7.0, 45.0), (7.006, 45.001)])
    main = _line(0, 400)
    main.struct = ((main.xy[:, 0] > 100) & (main.xy[:, 0] < 200)).astype(np.int8)
    along = proj.inv_pts(np.array([[150.0, 0.3], [380.0, 0.3]]))  # the route's street, onto the deck
    under = proj.inv_pts(np.array([[150.0, -80.0], [150.0, 80.0]]))  # crossing under the bridge
    ways = [Way(1, [1, 2], [tuple(p) for p in along], {"highway": "primary"}),
            Way(2, [3, 4], [tuple(p) for p in under], {"highway": "residential"})]
    band = main_band(main, extra=0.8, skip_structures=True)
    deck = main_band(main, extra=0.8, only_structures=True)
    lines, _ = _network_lines(box(-500, -500, 500, 500), ways, proj, FlatHeightmap(), cut_out=band, main=main,
                              cut_struct=deck)
    kinds = {ln.kind: ln for ln in lines}
    if "primary" in kinds:  # whatever is left of the route's street is off the deck
        on_deck = (kinds["primary"].xy[:, 0] > 101) & (kinds["primary"].xy[:, 0] < 199)
        assert not on_deck.any()
    assert np.ptp(kinds["residential"].xy[:, 1]) > 150  # passes under, uncut


def test_slip_road_merges_instead_of_lying_on_the_main_road():
    main = _line(-50, 250, kind="main")
    xy = resample(np.array([[0.0, -11.0], [200.0, -4.0]]), 2.0)  # converging at ~2 degrees
    ramp = RoadLine(xy, np.full(len(xy), 0.0), np.full(len(xy), 2.5), kind="motorway_link", lift=0.003)
    net = Network([main, ramp], main, [])
    roads, sh = {}, MeshBuilder()
    G.build_roads(net, roads, sh)
    pos = G.merged(*roads.values()).arrays()[0]
    ramp_v = pos[pos[:, 1] < -0.5]  # the main road's own vertices sit at y = +-3.5 exactly
    ramp_v = ramp_v[np.abs(ramp_v[:, 1] + 3.5) > 1e-6]
    assert ramp_v[:, 1].max() < -3.5 + 0.4  # never reaches more than ~a probe step into the main lanes
    inside = ramp_v[ramp_v[:, 1] > -3.5]  # trimmed edges reaching onto the main road's lanes
    assert len(inside) and np.abs(inside[:, 2]).max() < 1e-6  # ... sit exactly at its height: no step


def test_trees_have_solid_trunks_and_realistic_sizes():
    from shapely.geometry import LineString, box
    road = _line(-100, 100)
    net = Network([road], road, [])
    model = G.TerrainModel(lambda xy: np.zeros(len(xy)), road_samples(net))
    wood = (box(-80, 20, 80, 120), 1 / 35.0)
    P, K = G.scatter_trees([wood], np.array([[0.0, -15.0]]), [], None, box(-200, -200, 200, 200), cap=200,
                           near=LineString(road.xy))
    assert len(P) == 200 and (K == G.TREE_STREET).sum() == 1  # the mapped tree always survives
    assert P[:, 1].max() < 120 and np.percentile(P[K == G.TREE_WOOD][:, 1], 90) < 70  # nearest the road kept
    crowns, trunks = MeshBuilder(), MeshBuilder()
    G.build_trees(P, model, crowns, kinds=K, trunks=trunks)
    tp, _, tn, ti = trunks.arrays()
    assert len(ti) == len(P) * 12  # 6 sides x 2 triangles per trunk
    c = tp[ti].mean(1)
    tree_xy = P[np.arange(len(ti)) // 12]
    face_n = np.cross(tp[ti[:, 1]] - tp[ti[:, 0]], tp[ti[:, 2]] - tp[ti[:, 0]])
    outward = ((c[:, :2] - tree_xy) * face_n[:, :2]).sum(1)
    assert (outward > 0).all()  # every side faces out: a solid you collide with
    cp = crowns.arrays()[0]
    heights = cp[:, 2].reshape(-1, 4).max(1).reshape(4, -1)[0]
    wood_h = heights[K == G.TREE_WOOD]
    assert wood_h.min() > 9.5 and wood_h.max() < 20.5  # woods: 10-20 m trees


def test_speed_limit_signs_where_the_limit_changes():
    from app.pipeline.furniture import build_furniture, speed_from_sign, speed_sign_spots, tex_signs
    from app.pipeline.network import parse_maxspeed

    assert parse_maxspeed("35 mph") == (35.0, "mph") and parse_maxspeed("50") == (50.0, "km/h")
    assert parse_maxspeed("none") is None and parse_maxspeed("FR:urban") is None
    assert speed_from_sign({"traffic_sign": "DE:274[60]"}) == (60.0, "km/h")
    assert speed_from_sign({"traffic_sign": "US:R2-1", "maxspeed": "45 mph"}) == (45.0, "mph")
    assert speed_from_sign({"traffic_sign": "DE:206"}) is None  # a stop sign, not a speed limit

    road = _line(0, 4000, kind="main")
    road.speed = np.where(road.xy[:, 0] < 2000, 30.0, 50.0)
    road.speed_unit = "mph"
    net = Network([road], road, [])
    spots = speed_sign_spots(net)
    at_change = [(p, f, v) for p, f, v in spots if abs(p[0] - 2000) < 30]
    assert {v for _, _, v in at_change} == {30.0, 50.0}  # one for each direction
    for p, f, v in at_change:  # each faces the traffic it is for, standing on its right
        travel = -f
        assert (v == 50.0) == (travel[0] > 0)
        assert np.sign(p[1]) == (-1 if travel[0] > 0 else 1)
    model = G.TerrainModel(lambda xy: np.zeros(len(xy)), road_samples(net))
    meshes, counts, atlas = build_furniture(net, model, [(1000.0, -6.0, "traffic_sign", {"traffic_sign": "US:R2-1[30]"})],
                                            us_style=True)
    assert counts["speed_signs"] >= 4 and atlas.size == (256 * 5, 256)  # stop, yield, bus + 30, 50
    assert tex_signs((25, 55), us_style=False).size == (256 * 5, 256)


def test_detached_houses_are_houses_with_proper_walls():
    from shapely.geometry import box
    fp = box(0, 0, 18, 14)  # 252 m2 untagged footprint
    assert G.plan_building(fp, "yes", None, None, sparse=True).style == "house"
    assert G.plan_building(fp, "yes", None, None, sparse=False).style == "apartments"  # town block
    spec = G.plan_building(fp, "yes", 5.0, None, sparse=True)  # ML height to the ridge: 5 m
    assert spec.roof_shape != "flat" and spec.wall_height >= 2.6
    assert abs(spec.wall_height + spec.roof_height - 5.0) < 1e-6  # total height kept


def test_racing_line_cuts_corners_inside_the_road():
    from app.pipeline.package import racing_line

    # a 90-degree bend of radius 30 m between two straights, road half-width 5 m
    a = np.linspace(0, np.pi / 2, 60)
    bend = np.column_stack([100 + 30 * np.sin(a), 30 - 30 * np.cos(a)])
    xy = np.vstack([np.column_stack([np.linspace(0, 99, 50), np.zeros(50)]), bend,
                    np.column_stack([np.full(50, 130.0), np.linspace(31, 130, 50)])])
    hw = np.full(len(xy), 5.0)
    s, o, P = racing_line(xy, hw, closed=False)
    assert np.abs(o).max() <= 4.0 + 1e-6  # 1 m margin inside the road
    assert abs(o[0]) < 1e-6 and abs(o[-1]) < 1e-6  # starts / ends on the centreline (gates)
    k = int(np.argmin(np.abs(s - (99 + 30 * np.pi / 4))))  # bend apex
    assert o[k] > 2.5  # the bend turns left: the line hugs the inside (left)
    j = int(np.argmin(np.abs(s - 60)))
    assert o[j] < -1.0  # and swings wide (right) on the way in

    def curvature(Q):
        d = np.diff(Q, axis=0)
        h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        return np.abs(np.diff(h)).max() / 2.0

    C = np.column_stack([np.interp(s, *[np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]), xy[:, i]][::1]) for i in (0, 1)])
    assert curvature(P) < 0.75 * curvature(C)  # a gentler path than the centreline


def test_stop_line_across_the_approaching_lane_and_lights_under_lamps():
    from app.pipeline.furniture import build_furniture

    road = _line(0, 400, kind="main")
    net = Network([road], road, [])
    model = G.TerrainModel(lambda xy: np.zeros(len(xy)), road_samples(net))
    lamps = []
    items = [(200.0, 0.0, "stop", {"highway": "stop", "direction": "forward"}),
             (300.0, 9.0, "street_lamp", {})]
    meshes, counts, _ = build_furniture(net, model, items, lamps_auto=False, lamps_out=lamps)
    assert counts["stop_lines"] == 1 and counts["street_lamps"] == 1
    pos = meshes["zebra"].arrays()[0]
    assert np.abs(pos[:, 0] - 200).max() <= 0.21  # a 0.4 m bar at the node
    hw = float(road.hw[0])
    # traffic heading +x (way direction, "forward") keeps right: the bar spans y in [-hw, 0]
    assert pos[:, 1].max() <= 0.0 and pos[:, 1].min() >= -hw
    assert len(lamps) == 1 and 7.0 < lamps[0][2] < 8.0  # light just under the lamp head
    assert not meshes["lamp_glow"].empty()


def test_tree_budget_grows_with_the_route():
    from app.pipeline.build import tree_cap

    assert tree_cap(5000) == 30000 and tree_cap(39000) == 58500 and tree_cap(200000) == 80000


def test_dirt_roads_get_their_own_surface():
    from app.pipeline.network import UNPAVED_KEY, is_unpaved
    from app.pipeline.package import SURFACES_INI
    from app.pipeline.textures import gravel_road

    assert is_unpaved({"surface": "gravel"}) and is_unpaved({"highway": "track", "tracktype": "grade3"})
    assert not is_unpaved({"surface": "asphalt"}) and not is_unpaved({"highway": "residential"})
    road = _line(0, 300, kind="main")
    road.unpaved = road.xy[:, 0] > 150
    keys = road.lane_keys()
    assert (keys[road.unpaved] == UNPAVED_KEY).all() and (keys[~road.unpaved] != UNPAVED_KEY).all()
    net = Network([road], road, [])
    roads, sh, jn = G.build_road_surfaces(net)
    assert UNPAVED_KEY in roads and len(roads) == 2
    gx = roads[UNPAVED_KEY].arrays()[0]
    assert gx[:, 0].min() > 140  # the gravel mesh covers the dirt section only
    assert "KEY=GRAVEL" in SURFACES_INI and gravel_road().size == (512, 1024)


def test_left_hand_traffic_mirrors_signs_signals_and_stop_lines():
    from app.pipeline.furniture import build_furniture, speed_sign_spots

    road = _line(0, 4000, kind="main")
    road.speed = np.where(road.xy[:, 0] < 2000, 30.0, 50.0)
    net = Network([road], road, [])
    for left in (False, True):
        for p, f, v in speed_sign_spots(net, left_hand=left):
            travel = -f
            kerb_y = 1 if (travel[0] > 0) == left else -1  # heading +x: right is -y, left is +y
            assert np.sign(p[1]) == kerb_y
    model = G.TerrainModel(lambda xy: np.zeros(len(xy)), road_samples(net))
    stop = [(1000.0, 0.0, "stop", {"highway": "stop", "direction": "forward"})]  # traffic heading +x
    r, _, _ = build_furniture(net, model, stop, lamps_auto=False, left_hand=False)
    l, _, _ = build_furniture(net, model, stop, lamps_auto=False, left_hand=True)
    ry, ly = r["zebra"].arrays()[0][:, 1], l["zebra"].arrays()[0][:, 1]
    assert ry.max() <= 0 and ly.min() >= 0  # the stop line across the approaching lane: right / left half
    rs, ls = r["poles"].arrays()[0][:, 1], l["poles"].arrays()[0][:, 1]
    assert rs.mean() < 0 < ls.mean()  # and the sign on the kerb side


def test_country_lookup_falls_back_offline(tmp_path, monkeypatch):
    from app.services import country as C

    monkeypatch.setattr(C, "CACHE", tmp_path)
    assert C.country_at(-0.12, 51.5, online=False)["left_hand"]  # London
    assert C.country_at(139.7, 35.68, online=False)["iso"] == "JP"
    assert not C.country_at(2.35, 48.86, online=False)["left_hand"]  # Paris


def test_implicit_speed_limit_codes():
    from app.pipeline.network import speed_from_tags

    assert speed_from_tags({"maxspeed": "50"}) == (50.0, "km/h")
    assert speed_from_tags({"maxspeed": "FR:rural"}) == (80.0, "km/h")
    assert speed_from_tags({"maxspeed:type": "GB:nsl_single"}) == (60.0, "mph")
    assert speed_from_tags({"source:maxspeed": "BE-VLG:rural"}) == (70.0, "km/h")
    assert speed_from_tags({"zone:maxspeed": "DE:urban"}) == (50.0, "km/h")
    assert speed_from_tags({"source:maxspeed": "DE:zone30"}) == (30.0, "km/h")
    assert speed_from_tags({"maxspeed": "none"}) is None and speed_from_tags({}) is None
    assert speed_from_tags({"maxspeed": "XX:rural"}) is None  # unknown country: no guess


def test_yellow_centre_lines():
    from app.pipeline.textures import asphalt

    a = np.asarray(asphalt(lanes=2, yellow_centre=True)).astype(int)
    b = np.asarray(asphalt(lanes=2)).astype(int)
    centre = slice(250, 262)
    yellowish = lambda im: ((im[:100, centre, 0] - im[:100, centre, 2]) > 80).mean()  # noqa: E731
    assert yellowish(a) > 0.2 and yellowish(b) < 0.01


def test_conifers_from_shape_tags_and_climate():
    from app.pipeline.build import conifer_prior

    assert conifer_prior(10, [100.0])[0] < 0.1 and conifer_prior(62, [100.0])[0] > 0.7
    assert conifer_prior(34, [1700.0])[0] > 0.7 > conifer_prior(34, [100.0])[0]  # mountains vs lowland
    road = RoadLine(np.array([[-50.0, 0.0], [50.0, 0.0]]), np.zeros(2), np.full(2, 3.5))
    net = Network([road], road, [])
    model = G.TerrainModel(lambda xy: np.zeros(len(xy)), road_samples(net))
    P = np.array([[0.0, 30.0], [10.0, 30.0]])
    mb = MeshBuilder()
    G.build_trees(P, model, mb, kinds=np.array([G.TREE_WOOD, G.TREE_WOOD]), heights=np.array([20.0, 20.0]),
                  widths=np.array([12.0, 12.0]), conifer=np.array([True, False]))
    pos, uv, _, idx = mb.arrays()
    per_tree = pos.reshape(4, 2, 4, 3)  # 4 cards x 2 trees x 4 corners
    width = lambda t: np.ptp(per_tree[0, t, :, :2], axis=0).max()  # noqa: E731
    assert width(0) <= 0.42 * 20 + 1e-6 < width(1)  # the conifer is narrow
    uvt = uv.reshape(4, 2, 4, 2)
    assert uvt[:, 0, :, 0].min() >= 0.5 and uvt[:, 1, :, 0].max() <= 0.5  # atlas halves


def test_guardrails_where_the_ground_drops_away():
    # a road along a hillside: the ground falls away steeply on its right (y < 0) for 200 m
    road = _line(0, 600, kind="main")
    net = Network([road], road, [])

    def ground(xy):
        xy = np.atleast_2d(xy)
        cliff = (xy[:, 0] > 200) & (xy[:, 0] < 400) & (xy[:, 1] < -6)
        return np.where(cliff, -8.0, 0.0)

    rails = G.dropoff_guardrails(net, ground)
    assert len(rails) == 1
    xy, kind = rails[0]
    assert kind == "guard_rail" and (xy[:, 1] < 0).all()  # on the drop side only
    assert 190 <= xy[:, 0].min() <= 215 and 385 <= xy[:, 0].max() <= 410
    mapped = [(np.array([[200.0, xy[0, 1]], [400.0, xy[0, 1]]]), "guard_rail")]
    assert G.dropoff_guardrails(net, ground, existing=mapped) == []  # mapped already: no second rail
    road.struct = np.where((road.xy[:, 0] > 150) & (road.xy[:, 0] < 450), 1, 0).astype(np.int8)
    assert G.dropoff_guardrails(net, ground) == []  # a bridge has parapets
