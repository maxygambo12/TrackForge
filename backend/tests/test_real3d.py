import numpy as np
import shapely
from shapely.geometry import box

from app.pipeline import geometry as G
from app.pipeline import real3d as R
from app.pipeline.meshutil import MeshBuilder
from app.pipeline.network import Network, RoadLine, road_samples
from app.services.osm_features import Building


def _crowns(centres, size=80):
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    H = np.zeros((size, size))
    for (cy, cx, h, r) in centres:
        H = np.maximum(H, h * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r ** 2)))
    return H


def test_tree_peaks_find_each_crown_with_its_height():
    H = _crowns([(20, 20, 18.0, 3.0), (20, 50, 9.0, 2.5), (60, 30, 25.0, 4.0)])
    r, c, h, w = R.tree_peaks(H, 1.0)
    found = sorted(zip(r, c, h.round()), key=lambda t: t[2])
    assert len(found) == 3
    assert [round(f[2]) for f in found] == [9, 18, 25] or all(abs(a - b) <= 1.5 for a, b in zip([f[2] for f in found], [9, 18, 25]))
    assert (w >= 2.5).all() and (w <= 14).all()
    assert len(R.tree_peaks(np.full((40, 40), 1.5), 1.0)[0]) == 0  # shrubs / lawn: no trees


def _scene(seed=0):
    """Points over 80 x 80 m: ground at 100 m, a 12 x 10 m house (flat roof, 6 m, one echo)
    and a tree (rough crown up to 15 m, several echoes)."""
    rng = np.random.default_rng(seed)
    n = 80 * 80 * 4
    xy = rng.uniform(0, 80, (n, 2))
    z = np.full(n, 100.0)
    cls = np.full(n, 2, np.uint8)
    nr = np.ones(n, np.uint8)
    house = (xy[:, 0] > 20) & (xy[:, 0] < 32) & (xy[:, 1] > 20) & (xy[:, 1] < 30)
    z[house] = 106.0 + rng.normal(0, 0.03, house.sum())
    cls[house] = 1
    d = np.hypot(xy[:, 0] - 58, xy[:, 1] - 55)
    tree = d < 5
    z[tree] = 100 + 15 * (1 - d[tree] / 6) + rng.normal(0, 1.0, tree.sum())
    cls[tree] = 1
    nr[tree] = rng.integers(2, 4, tree.sum())
    return xy, z, cls, nr


def test_lidar_classifies_house_and_tree_without_survey_labels():
    xy, z, cls, nr = _scene()
    g = R._grids(xy, z, cls, nr, 0.0, 0.0, 80, 80)
    bmask, hag, vegh, _ = R._classify(*g)
    b = R._buildings_from_mask(bmask, hag, 0.0, 0.0, box(0, 0, 80, 80))
    assert len(b) == 1
    poly, h, roof = b[0]
    assert abs(poly.area - 120) < 40 and abs(h - 6.0) < 1.0 and roof == 0.0  # flat 6 m roof
    assert poly.contains(shapely.Point(26, 25))
    r, c, th, tw = R.tree_peaks(vegh, 1.0)
    assert len(r) >= 1 and np.hypot(c.mean() - 58, r.mean() - 55) < 4 and th.max() > 10
    assert not bmask[50:60, 53:63].any()  # the tree is not a building


def test_lidar_buildings_give_heights_and_add_the_missing():
    mapped = Building(box(0, 0, 1, 1), None, None)
    existing = [(box(0, 0, 10, 10), mapped)]
    lidar = [(box(0.5, 0.5, 10, 10), 7.5, 2.0), (box(50, 50, 60, 58), 6.0, 0.0)]
    added = R.apply_lidar_buildings(existing, lidar)
    assert mapped.height == 7.5 and mapped.roof_shape == "gabled" and mapped.roof_height == 2.0
    assert len(added) == 1 and added[0][0].bounds == (50.0, 50.0, 60.0, 58.0)


def test_measured_tree_sizes_are_used():
    road = RoadLine(np.array([[-50.0, 0.0], [50.0, 0.0]]), np.zeros(2), np.full(2, 3.5))
    net = Network([road], road, [])
    model = G.TerrainModel(lambda xy: np.zeros(len(xy)), road_samples(net))
    P = np.array([[0.0, 30.0], [10.0, 30.0]])
    P2, K, H, W = G.scatter_trees([], None, [], None, box(-100, -100, 100, 100), cap=10,
                                  extra=(P, np.array([G.TREE_WOOD, G.TREE_PARK]), np.array([22.0, 7.0]),
                                         np.array([9.0, 4.0])), return_sizes=True)
    assert sorted(H.tolist()) == [7.0, 22.0]
    mb = MeshBuilder()
    G.build_trees(P2, model, mb, kinds=K, heights=H, widths=W)
    tops = mb.arrays()[0][:, 2].reshape(-1, 4).max(1).reshape(4, -1)[0]
    assert sorted(np.round(tops - (-0.2)).tolist()) == [7.0, 22.0]


def test_ept_nodes_only_where_the_area_is(monkeypatch, tmp_path):
    from app.services.lidar import USGS3DEP

    p = USGS3DEP()
    p.TARGET_CELL = 200.0  # bounds 800 m -> depth 2 (200 m cells)
    hier = {"0-0-0-0": {"0-0-0-0": 10, "1-0-0-0": 10, "1-1-1-0": 10, "1-0-1-0": -1, "2-0-0-0": 5, "2-3-3-0": 5},
            "1-0-1-0": {"2-0-2-0": 7, "2-1-3-0": 7, "3-0-4-0": 9}}
    monkeypatch.setattr(p, "_hierarchy", lambda base, key, d: hier[key])
    ept = {"bounds": [0, 0, 0, 800, 800, 800]}
    nodes = set(p._nodes("x", ept, box(10, 10, 150, 590), tmp_path))
    assert nodes == {"0-0-0-0", "1-0-0-0", "2-0-0-0", "2-0-2-0"}  # depth <= 2, touching the area


def test_an_older_survey_fills_where_the_newest_has_no_points(monkeypatch, tmp_path):
    from app.services import lidar as L

    monkeypatch.setattr(L, "CACHE", tmp_path)
    area = box(-116.0, 34.0, -115.999, 34.001)
    x0, y0 = L._merc(-116.0, 34.0)
    x1, y1 = L._merc(-115.999, 34.001)
    mid = (x0 + x1) / 2
    rng = np.random.default_rng(1)

    def pts(xa, xb, n=4000):
        xyz = np.column_stack([rng.uniform(xa, xb, n), rng.uniform(y0, y1, n), np.full(n, 100.0)])
        return xyz, np.full(n, 2, np.uint8), np.ones(n, np.uint8)

    data = {"new": pts(x0, mid), "old": pts(x0, x1)}  # the new survey covers only the west half
    p = L.USGS3DEP()
    monkeypatch.setattr(p, "coverage", lambda a: [("new", 2020, "u/new/ept.json", area), ("old", 2010, "u/old/ept.json", area)])
    monkeypatch.setattr(p, "_get", lambda url: b'{"bounds": [0, 0, 0, 1, 1, 1]}')
    monkeypatch.setattr(p, "_nodes", lambda base, ept, am, d: [base.split("/")[-1]])
    monkeypatch.setattr(p, "_node_points", lambda base, k, d: data[k])
    xyz, c, nr = p.points(area)
    west, east = xyz[:, 0] < mid - 10, xyz[:, 0] > mid + 10
    assert east.sum() > 1000  # filled from the older survey
    newer_west = np.isin(xyz[west, 0], data["new"][0][:, 0]).mean()
    assert newer_west > 0.97  # the west stays the newer survey's
