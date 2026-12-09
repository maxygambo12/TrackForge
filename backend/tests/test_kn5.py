import struct

import numpy as np
import pytest
from PIL import Image

from app.export.dds import decode_bc1, dds_bgra, dds_dxt1, encode_bc1
from app.export.exporter import Kn5Exporter
from app.export.kn5_reader import read_kn5
from app.export.kn5_writer import KMaterial, KNode, kn5_bytes, prop
from app.pipeline.package import read_fast_lane, write_fast_lane
from app.pipeline.scene import Dummy, Material, Mesh, Scene, Texture, dummy_matrix


def _quad():
    pos = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], np.float32)
    nrm = np.tile([0, 1, 0], (4, 1)).astype(np.float32)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    idx = np.array([[0, 2, 1], [0, 3, 2]])
    return pos, nrm, uv, idx


def test_round_trip(tmp_path):
    pos, nrm, uv, idx = _quad()
    mat = KMaterial("m0", maps=[("txDiffuse", 0, "t.dds")], props=[prop("ksAmbient", 0.4), prop("ksEmissive", c=(1, 2, 3))])
    root = KNode("root", children=[
        KNode("1ROAD_a", cls=2, positions=pos, normals=nrm, uvs=uv, indices=idx, material=0, cast_shadows=False),
        KNode("AC_START_0", cls=1, matrix=dummy_matrix([1, 2, 3], [0, 0, 1])),
    ])
    data = kn5_bytes([("t.dds", b"DDS 1234")], [mat], root)
    assert data[:6] == b"sc6969" and struct.unpack("<i", data[6:10])[0] == 5
    p = tmp_path / "x.kn5"
    p.write_bytes(data)
    k = read_kn5(p, load_textures=True)
    assert k.version == 5
    assert k.texture_data == {"t.dds": b"DDS 1234"}
    assert k.materials[0]["shader"] == "ksPerPixel"
    assert k.materials[0]["maps"] == {"txDiffuse": "t.dds"}
    assert abs(k.materials[0]["props"]["ksAmbient"] - 0.4) < 1e-6
    nodes = {n.name: n for n in k.root.walk()}
    m = nodes["1ROAD_a"]
    np.testing.assert_allclose(m.positions, pos)
    np.testing.assert_allclose(m.uvs, uv)
    np.testing.assert_array_equal(m.indices, idx)
    assert m.flags == (0, 1, 0)
    np.testing.assert_allclose(nodes["AC_START_0"].matrix[3, :3], [1, 2, 3])


def test_writer_rejects_oversized_mesh():
    n = 70000
    big = KNode("big", cls=2, positions=np.zeros((n, 3)), normals=np.tile([0, 1, 0], (n, 1)),
                uvs=np.zeros((n, 2)), indices=np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="split"):
        kn5_bytes([], [KMaterial("m")], KNode("root", children=[big]))


def test_exporter_splits_and_groups(tmp_path):
    n = 300
    xs, zs = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32))
    pos = np.column_stack([xs.ravel(), np.zeros(n * n, np.float32), zs.ravel()])
    i = np.arange(n - 1)
    a = (i[:, None] * n + i[None, :]).ravel()
    idx = np.vstack([np.column_stack([a, a + n, a + 1]), np.column_stack([a + 1, a + n, a + n + 1])])
    sc = Scene()
    sc.add_texture(Texture("g.dds", dds_dxt1(Image.new("RGB", (8, 8), (10, 200, 10)))))
    sc.add_material(Material("grass", textures={"txDiffuse": "g.dds"}))
    sc.meshes.append(Mesh("1GRASS_t", "grass", pos, np.tile([0, 1, 0], (n * n, 1)).astype(np.float32),
                          pos[:, [0, 2]] / n, idx))
    sc.meshes.append(Mesh("tree", "grass", pos[:4], np.tile([0, 1, 0], (4, 1)).astype(np.float32),
                          np.zeros((4, 2), np.float32), np.array([[0, 1, 2]]), group="objects"))
    sc.dummies.append(Dummy("AC_PIT_0", dummy_matrix([0, 1, 0])))
    files = Kn5Exporter().export(sc, tmp_path, "trk")
    assert [f.name for f in files] == ["trk.kn5", "trk_objects.kn5"]
    k = read_kn5(files[0])
    meshes = [x for x in k.root.walk() if x.cls == 2]
    assert len(meshes) >= 2 and all(len(x.positions) <= 65000 for x in meshes)
    assert sum(len(x.indices) for x in meshes) == len(idx)
    assert len({x.name for x in meshes}) == len(meshes)  # unique names
    assert any(x.name == "AC_PIT_0" for x in k.root.walk())
    k2 = read_kn5(files[1])
    assert not any(x.name.startswith("AC_") for x in k2.root.walk())


def test_dummy_matrix_orientation():
    m = dummy_matrix([5, 1, -3], [1, 0, 0])
    np.testing.assert_allclose(m[2, :3], [1, 0, 0])  # +Z forward
    np.testing.assert_allclose(m[1, :3], [0, 1, 0])  # +Y up
    np.testing.assert_allclose(m[0, :3], np.cross([0, 1, 0], [1, 0, 0]))
    np.testing.assert_allclose(m[3, :3], [5, 1, -3])


def test_bc1_encode_decode_quality():
    from app.pipeline import textures as TX

    for tex in (TX.asphalt(), TX.grass(), TX.facade()):
        a = np.asarray(tex.convert("RGB"))
        dec = decode_bc1(encode_bc1(a), a.shape[1], a.shape[0])
        assert np.abs(dec.astype(int) - a.astype(int)).mean() < 4
    # near worst case for BC1: high-frequency random colour
    rng = np.random.default_rng(3)
    small = rng.integers(0, 255, (16, 16, 3)).astype(np.uint8)
    img = np.asarray(Image.fromarray(small).resize((64, 64), Image.BILINEAR))
    dec = decode_bc1(encode_bc1(img), 64, 64)
    assert np.abs(dec.astype(int) - img.astype(int)).mean() < 12
    flat = np.full((8, 8, 3), (90, 140, 200), np.uint8)
    assert np.abs(decode_bc1(encode_bc1(flat), 8, 8).astype(int) - flat).max() <= 8


def test_dds_headers():
    d = dds_dxt1(Image.new("RGB", (64, 32)))
    assert d[:4] == b"DDS " and d[84:88] == b"DXT1"
    h, w, _, _, mips = struct.unpack("<5I", d[12:32])
    assert (w, h, mips) == (64, 32, 7)
    total = sum(max(1, (64 >> i + 3) // 1 and ((max(1, 64 >> i) + 3) // 4)) * ((max(1, 32 >> i) + 3) // 4) * 8 for i in range(7))
    assert len(d) == 128 + total
    b = dds_bgra(Image.new("RGBA", (4, 4), (1, 2, 3, 4)), mipmaps=False)
    assert b[128:132] == bytes([3, 2, 1, 4])


def test_fast_lane_round_trip(tmp_path):
    t = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    pts = np.column_stack([100 * np.cos(t), np.zeros_like(t), 100 * np.sin(t)])
    p = tmp_path / "fast_lane.ai"
    write_fast_lane(p, pts, np.full(300, 4.0), np.full(300, 4.0), closed=True)
    ver, rec = read_fast_lane(p)
    assert ver == 7 and len(rec) == 300
    np.testing.assert_allclose(rec["p"], pts, atol=1e-4)
    assert abs(rec["len"][-1] - 2 * np.pi * 100 * 299 / 300) < 1.0
    size = p.stat().st_size
    assert size == 16 + 300 * 20 + 4 + 300 * 72 + 4


def test_draw_distances_written_and_patched(tmp_path):
    import shutil
    import numpy as np
    from app.export.exporter import Kn5Exporter
    from app.export.kn5_reader import read_kn5
    from app.export.lods import lod_out_for
    from app.pipeline.scene import Material, Mesh, Scene, Texture
    from app.tools.set_lods import patch_kn5

    sc = Scene()
    sc.add_texture(Texture("t.dds", b"DDS " + b"\0" * 124))
    sc.add_material(Material("m", textures={"txDiffuse": "t.dds"}))
    tri = (np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], np.float32), np.tile([0, 1, 0], (3, 1)).astype(np.float32),
           np.zeros((3, 2), np.float32), np.array([[0, 1, 2]]))
    for name in ("1GRASS_terrain", "trees_0", "1WALL_rail", "street_signs"):
        sc.meshes.append(Mesh(name, "m", *tri))
    sc.meshes.append(Mesh("trees_preview", "m", *tri, game=False))  # never in the KN5
    out = Kn5Exporter().export(sc, tmp_path, "t")
    kn = read_kn5(out[0], load_geometry=False)
    lods = {n.name: n.lod[1] for n in kn.root.walk() if n.cls == 2}
    assert "trees_preview" not in lods
    assert lods["1GRASS_terrain"] == 0.0 and lods["trees_0"] == lod_out_for("trees") > 0
    # an old file (all zeros) gets patched in place
    old = tmp_path / "old.kn5"
    shutil.copy(out[0], old)
    with open(old, "r+b") as f:
        for n in kn.root.walk():
            if n.cls == 2:
                f.seek(n.lod_offset); f.write(b"\0" * 8)
    assert patch_kn5(old) == (3, 4)
    again = {n.name: n.lod[1] for n in read_kn5(old).root.walk() if n.cls == 2}
    assert again == lods and patch_kn5(old) == (0, 4)
    g = read_kn5(old)  # geometry still intact
    assert len([n for n in g.root.walk() if n.cls == 2 and n.positions is not None and len(n.positions) == 3]) == 4
