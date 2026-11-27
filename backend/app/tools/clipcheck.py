"""Diagnostic: how often does terrain poke through road / junction surfaces?

    python -m app.tools.clipcheck <track_id>   (run from backend/)
"""
import sys
import time

import numpy as np
from scipy.interpolate import LinearNDInterpolator

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from app.config import BUILDS_DIR  # noqa: E402
from app.pipeline import geometry as G  # noqa: E402
from app.pipeline.build import BuildRequest, Builder  # noqa: E402
from app.pipeline.meshutil import MeshBuilder  # noqa: E402
from app.services.jobs import load_meta  # noqa: E402

tid = sys.argv[1] if len(sys.argv) > 1 else "area_test"
req = BuildRequest.from_dict(load_meta(tid)["request"])
req.options.buildings = req.options.trees = False
req.options.satellite = False
b = Builder(req, BUILDS_DIR / f"_clip_{tid}", lambda *a: None)
t = time.time()
b.run(preview_only=True)
pts2d, _, _ = G.terrain_points(b.domain, b.net, b.model)
tpos, ttri = G.terrain_mesh(b.domain, pts2d, b.model)
terrain = LinearNDInterpolator(tpos[:, :2], tpos[:, 2])


from scipy.spatial import cKDTree
allp = np.vstack([ln.xy for ln in b.net.lines])
allst = np.concatenate([ln.st() for ln in b.net.lines])
stree = cKDTree(allp)


def check(name, mb):
    pos, _, _, idx = mb.arrays()
    if not len(idx):
        print(f"{name:10s} (none)")
        return
    q = np.vstack([pos, pos[idx].mean(1), (pos[idx[:, 0]] + pos[idx[:, 1]]) / 2])
    tz = terrain(q[:, :2])
    st = allst[stree.query(q[:, :2])[1]]
    for label, m in (("road", st == 0), ("bridge", st == 1), ("tunnel", st == 2)):
        ok = ~np.isnan(tz) & m
        if not ok.any():
            continue
        diff = tz[ok] - q[ok, 2]
        over = diff > 0.005
        print(f"{name:10s} {label:6s} points {ok.sum():7d}  terrain above: {over.sum():5d} ({100 * over.mean():.2f}%)"
              f"  worst {max(0, diff.max()):.2f} m")


road, sh, jn = MeshBuilder(), MeshBuilder(), MeshBuilder()
for ln in b.net.lines:
    G.build_road(ln, road, sh)
G.build_junctions(b.net, jn)
check("roads", road)
check("shoulders", sh)
check("junctions", jn)
print(f"{len(b.net.lines)} lines, {len(b.net.junctions)} junctions, {time.time() - t:.1f}s")

print("structures:", sum(1 for ln in b.net.lines if ln.struct is not None and ln.struct.any()),
      "lines with bridges/tunnels;", int(sum((ln.st() == 1).sum() for ln in b.net.lines) * 2), "m bridge,",
      int(sum((ln.st() == 2).sum() for ln in b.net.lines) * 2), "m tunnel")
tun = allp[allst == 2]
if len(tun):
    tt = cKDTree(tun)
    pos, _, _, idx = sh.arrays()
    q = np.vstack([pos, pos[idx].mean(1)])
    tz = terrain(q[:, :2]); st = allst[stree.query(q[:, :2])[1]]
    bad = (tz - q[:, 2] > 0.005) & (st == 0)
    dist = tt.query(q[bad, :2])[0]
    print(f"road/shoulder clips within 25 m of a tunnel portal: {(dist < 25).mean() * 100:.0f}% of {bad.sum()}")

__import__("shutil").rmtree(BUILDS_DIR / f"_clip_{tid}", ignore_errors=True)  # scratch build
