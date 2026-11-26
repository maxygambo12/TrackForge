import numpy as np
from shapely.geometry import Polygon, box

from app.geo.projection import LocalProjection
from app.pipeline import geometry as G
from app.pipeline.build import FlatHeightmap
from app.pipeline.meshutil import MeshBuilder
from app.pipeline.network import road_mode_with_side_roads
from app.services.overpass import Way


def _flat_model():
    samples = np.array([[1e4, 1e4, 0.0, 3.5]])  # no road nearby
    return G.TerrainModel(lambda xy: np.zeros(len(xy)), samples)


def test_plan_building_defaults_and_tags():
    house = G.plan_building(box(0, 0, 10, 8), "house", None, None)
    assert house.style == "house" and house.roof_shape == "gabled"
    assert 4 < house.wall_height < 7 and 1 < house.roof_height < 4
    tower = G.plan_building(box(0, 0, 30, 30), "yes", 120.0, None)
    assert tower.style == "apartments" and tower.roof_shape == "flat"
    assert abs(tower.wall_height - 120.0) < 1e-6
    lv = G.plan_building(box(0, 0, 30, 20), "apartments", None, 6)
    assert abs(lv.wall_height - (6 * 3.0 + 0.6)) < 1e-6
    shop = G.plan_building(box(0, 0, 40, 30), "retail", None, None, roof_shape="hipped", roof_height=3)
    assert shop.style == "commercial" and shop.roof_shape == "hipped" and shop.roof_height == 3
    part = G.plan_building(box(0, 0, 10, 10), "yes", 30.0, None, min_height=20.0)
    assert abs(part.wall_height - 10.0) < 1e-6


def _normals_ok(mb: MeshBuilder):
    pos, _, nrm, idx = mb.arrays()
    geo = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])
    return np.all((geo * nrm[idx[:, 0]]).sum(1) > 0)


def test_gabled_house_geometry():
    model = _flat_model()
    walls, flat, pitched = {}, MeshBuilder(), MeshBuilder()
    spec = G.plan_building(box(0, 0, 12, 8), "house", None, None)
    assert G.build_building(spec, model, walls, flat, pitched)
    assert flat.empty() and not pitched.empty()
    pos, _, nrm, idx = pitched.arrays()
    assert np.all(nrm[:, 2] > 0.3)  # roof slopes face up
    assert abs(pos[:, 2].max() - (spec.wall_height + spec.roof_height)) < 0.05
    assert _normals_ok(pitched) and _normals_ok(walls["house"])
    wpos, _, wn, widx = walls["house"].arrays()
    centre = np.array([6.0, 4.0])
    out = ((wpos[widx].mean(1)[:, :2] - centre) * wn[widx[:, 0], :2]).sum(1)
    assert np.all(out > 0)  # walls face outwards


def test_flat_roof_and_min_height():
    model = _flat_model()
    walls, flat, pitched = {}, MeshBuilder(), MeshBuilder()
    spec = G.plan_building(Polygon([(0, 0), (20, 0), (20, 10), (10, 20), (0, 10)]), "office", 25.0, None,
                           min_height=5.0)
    assert G.build_building(spec, model, walls, flat, pitched)
    pos, _, nrm, _ = flat.arrays()
    assert np.allclose(nrm[:, 2], 1.0) and np.allclose(pos[:, 2], 25.0)
    wpos = walls["commercial"].arrays()[0]
    assert abs(wpos[:, 2].min() - 5.0) < 1e-6  # part starts 5 m up


def test_side_roads_join_main_road():
    proj = LocalProjection(9.0, 45.0)
    # main road: 600 m west-east; side road: north-south crossing it in the middle
    main_ll = proj.inv_pts(np.array([[-300.0, 0.0], [300.0, 0.0]]))
    side_ll = proj.inv_pts(np.array([[0.0, -200.0], [0.0, 0.0], [0.0, 200.0]]))
    ways = [
        Way(1, [1, 2], [tuple(p) for p in main_ll], {"highway": "primary"}),
        Way(2, [3, 4, 5], [tuple(p) for p in side_ll], {"highway": "residential"}),
    ]
    corridor = box(-320, -150, 320, 150)
    net = road_mode_with_side_roads(main_ll.tolist(), ways, proj, FlatHeightmap(), corridor)
    assert net.main is net.lines[0]
    side = net.lines[1:]
    assert len(side) == 2  # side road cut in two by the main road's surface, clipped to the corridor
    hw = float(net.main.hw.max())
    for ln in side:
        assert ln.ends[0].startswith("main") or ln.ends[1].startswith("main")
        near = min(np.abs(ln.xy[0, 1]), np.abs(ln.xy[-1, 1]))
        assert hw < near < hw + 1.5  # stops at the main road's edge
        assert np.abs(ln.xy[:, 1]).max() <= 150.5  # stays inside the corridor
