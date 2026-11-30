"""Roof probe: can the satellite photo reliably show buildings that no map has?

Learns what roofs look like in THIS area from the buildings OSM / Overture already have
(same imagery, same season, same roof styles), then tests itself on parts of the corridor it
did not train on, and proposes buildings where no footprint exists yet. Nothing is added to
any build: this only measures whether the idea is accurate enough, and shows its proposals.

Run it yourself (it survives closing Claude, and can run overnight), from backend\\:

    .venv\\Scripts\\python -m app.tools.roofprobe all work_fun_5

Steps (each can also be run alone): collect -> evaluate. collect is resumable: stop it any
time and run it again, finished chunks are kept. A chunk that hangs is skipped after
CHUNK_TIMEOUT seconds and retried once at the end. Results go to data\\roofprobe\\<track>\\:
report.txt (accuracy) and review.png (close-ups of proposed new buildings).

Needs: pip install scikit-image scikit-learn (into the venv).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import shapely  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from app.config import BUILDS_DIR, DATA_DIR  # noqa: E402

ZOOM, CH = 16, 6  # 512 px Mapbox tiles; 6x6 tiles per chunk (3072 px)
CHUNK_TIMEOUT = 300  # s per chunk before it is skipped
OUT = DATA_DIR / "roofprobe"


def log(msg, tid=None):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    if tid:
        with open(OUT / tid / "log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ----------------------------------------------------------------------------- setup

def prepare(tid):
    """Corridor, known footprints and roads (lon/lat), saved once (needs the route built)."""
    d = OUT / tid
    d.mkdir(parents=True, exist_ok=True)
    prep = d / "prep.pkl"
    if prep.exists():
        return pickle.load(open(prep, "rb"))
    from app.pipeline import build as B
    from app.pipeline.build import BuildRequest, Builder
    from app.services.jobs import load_meta

    meta = load_meta(tid)
    if not meta:
        raise SystemExit(f"No build called {tid!r} in {BUILDS_DIR}")
    req = BuildRequest.from_dict(meta["request"])
    o = req.options
    o.buildings = True
    o.trees = o.satellite = o.street_furniture = o.walls = False
    cap = {}

    class _Stop(Exception):
        pass

    def spy(self, feats, opt):
        cap["feats"] = feats
        raise _Stop

    B.Builder._objects = spy
    sc = BUILDS_DIR / f"_roofprobe_{tid}"
    log("Building the route network (about 2 minutes) ...", tid)
    b = Builder(req, sc, lambda *a: None)
    try:
        b.run(preview_only=True)
    except _Stop:
        pass
    finally:
        shutil.rmtree(sc, ignore_errors=True)
    proj = b.proj
    band = B.G_road_band(b.net, 0.0)
    data = {
        "known": [bb.polygon for bb in cap["feats"].buildings],
        "roads": shapely.transform(band, lambda c: proj.inv_pts(c)),
        "corridor": shapely.Polygon(proj.inv_pts(np.asarray(b.domain.buffer(10).convex_hull.exterior.coords))),
    }
    pickle.dump(data, open(prep, "wb"))
    log(f"Route ready: {len(data['known'])} known footprints", tid)
    return data


def chunk_list(prep):
    from app.services.tiles import tile_bounds, tile_range

    w, s, e, n = prep["corridor"].bounds
    tx0, ty0, tx1, ty1 = tile_range((w, s, e, n), ZOOM, 512)
    out = []
    for cy in range(ty0, ty1 + 1, CH):
        for cx in range(tx0, tx1 + 1, CH):
            tiles = [(x, y) for y in range(cy, min(cy + CH, ty1 + 1)) for x in range(cx, min(cx + CH, tx1 + 1))
                     if prep["corridor"].intersects(shapely.box(*tile_bounds(ZOOM, x, y)))]
            if tiles:
                out.append((cx, cy, tiles))
    return out


def mosaic(tiles):
    from app.services.imagery import tile_source
    from app.services.tiles import build_mosaic, tile_bounds

    src = tile_source()
    if src is None:
        raise SystemExit("MAPBOX_TOKEN is not set (see .env)")
    url_for, cache, ext, tsize = src
    need = set(map(tuple, tiles))
    ws, ss, es, ns = zip(*(tile_bounds(ZOOM, x, y) for x, y in tiles))
    bb = (min(ws) + 1e-9, min(ss) + 1e-9, max(es) - 1e-9, max(ns) - 1e-9)
    mos = build_mosaic(bb, ZOOM, url_for, cache, ext, tile_size=tsize, fill=(0, 0, 0), workers=4,
                       tile_filter=lambda z, x, y: (x, y) in need)
    return mos, bb


# ----------------------------------------------------------------------------- per chunk

def raster(polys, mos, shape):
    im = Image.new("L", (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(im)
    for poly in polys:
        for g in getattr(poly, "geoms", [poly]):
            if g.is_empty or g.geom_type != "Polygon" or len(g.exterior.coords) < 3:
                continue
            c = np.asarray(g.exterior.coords)
            px, py = mos.pixel_of(c[:, 0], c[:, 1])
            d.polygon(list(zip(px, py)), fill=1)
            for r in g.interiors:
                if len(r.coords) >= 3:
                    c = np.asarray(r.coords)
                    px, py = mos.pixel_of(c[:, 0], c[:, 1])
                    d.polygon(list(zip(px, py)), fill=0)
    return np.asarray(im, bool)


def seg_features(img, road, mpp):
    """Split the photo into regions of similar colour; describe each region."""
    from skimage.segmentation import felzenszwalb

    f = img.astype(np.float32)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    br = f.mean(-1)
    exg = 2 * G - R - B
    mx = f.max(-1)
    sat = (mx - f.min(-1)) / np.maximum(mx, 1)
    gm = np.hypot(ndi.sobel(br, 0), ndi.sobel(br, 1))
    ctx, ctx_exg = ndi.uniform_filter(br, 15), ndi.uniform_filter(exg, 15)
    # Region splitting stalls (minutes) on big flat areas, e.g. the black of tiles outside the
    # corridor: fill those with noise (they are excluded from results anyway) and work in
    # 1024 px windows, which is also much faster.
    src = img.copy()
    blank = src.sum(-1) == 0
    if blank.any():
        src[blank] = np.random.default_rng(0).integers(0, 256, (int(blank.sum()), 3), dtype=np.uint8)
    lab = np.zeros(img.shape[:2], np.int32)
    nxt, win = 0, 1024
    for y0 in range(0, img.shape[0], win):
        for x0 in range(0, img.shape[1], win):
            part = felzenszwalb(src[y0:y0 + win, x0:x0 + win], scale=60, sigma=0.6,
                                min_size=max(4, int(10 / mpp ** 2))).astype(np.int32)
            lab[y0:y0 + win, x0:x0 + win] = part + nxt
            nxt += int(part.max()) + 1
    n = int(lab.max()) + 1
    idx = np.arange(n)
    area = np.bincount(lab.ravel(), minlength=n).astype(np.float64)

    def m(a):
        return np.asarray(ndi.mean(a, lab, idx), np.float64)

    yy, xx = np.mgrid[0:lab.shape[0], 0:lab.shape[1]].astype(np.float32)
    mx_, my_ = m(xx), m(yy)
    vxx, vyy, vxy = m(xx * xx) - mx_ ** 2, m(yy * yy) - my_ ** 2, m(xx * yy) - mx_ * my_
    tr, det = vxx + vyy, vxx * vyy - vxy ** 2
    l1 = tr / 2 + np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l2 = np.maximum(tr - l1, 1e-6)
    rect_area = 12 * np.sqrt(l1 * l2)  # equivalent rectangle sqrt(12 l1) x sqrt(12 l2)
    shadow = np.min(np.stack([m(np.roll(br, s, (0, 1))) for s in ((4, 0), (-4, 0), (0, 4), (0, -4))]), 0) - m(br)
    brm = m(br)
    F = np.column_stack([
        np.log(area * mpp * mpp + 1), m(R), m(G), m(B), brm, np.sqrt(np.maximum(m(br * br) - brm ** 2, 0)),
        m(exg), m(sat), m(gm), m(ctx) - brm, m(ctx_exg), area / np.maximum(rect_area, 1), np.sqrt(l1 / l2),
        shadow, m(road.astype(np.float32)), m((br < 50).astype(np.float32)),
    ]).astype(np.float32)
    return lab, F, area


def run_chunk(tid, cx, cy):
    """Worker (own process): one chunk -> data/roofprobe/<tid>/chunks/c_<cx>_<cy>.npz"""
    prep = prepare(tid)
    tiles = next(t for x, y, t in chunk_list(prep) if (x, y) == (cx, cy))
    mos, bb = mosaic(tiles)
    img = np.ascontiguousarray(mos.image[..., :3])
    box = shapely.box(*bb)
    tree = shapely.STRtree(prep["known"])
    kmask = raster([prep["known"][i] for i in tree.query(box)], mos, img.shape)
    road = raster([prep["roads"].intersection(box)], mos, img.shape)
    valid = img.sum(-1) > 0
    lat = (bb[1] + bb[3]) / 2
    mpp = 156543.03 * np.cos(np.radians(lat)) / (2 ** ZOOM) * 256 / 512
    lab, F, area = seg_features(img, road, mpp)
    idx = np.arange(lab.max() + 1)
    out = OUT / tid / "chunks" / f"c_{cx}_{cy}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, F=F, area=area.astype(np.float32),
        kfrac=np.asarray(ndi.mean(kmask.astype(np.float32), lab, idx), np.float32),
        near=np.asarray(ndi.mean(ndi.binary_dilation(kmask, iterations=3).astype(np.float32), lab, idx), np.float32),
        vfrac=np.asarray(ndi.mean(valid.astype(np.float32), lab, idx), np.float32),
        lab=lab, kmask=np.packbits(kmask), road=np.packbits(road),
        meta=np.array(json.dumps({"bb": bb, "tiles": tiles, "mpp": mpp, "shape": list(img.shape[:2]),
                                  "origin": list(mos.origin_px)})),
    )


def collect(tid):
    prep = prepare(tid)
    cdir = OUT / tid / "chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    chunks = chunk_list(prep)
    log(f"{len(chunks)} imagery chunks to process", tid)
    t0 = time.time()
    for attempt in (1, 2):
        todo = [(cx, cy) for cx, cy, _ in chunks if not (cdir / f"c_{cx}_{cy}.npz").exists()]
        for k, (cx, cy) in enumerate(todo):
            t = time.time()
            try:
                r = subprocess.run([sys.executable, "-m", "app.tools.roofprobe", "_chunk", tid, str(cx), str(cy)],
                                   cwd=str(Path(__file__).resolve().parents[2]), timeout=CHUNK_TIMEOUT,
                                   capture_output=True, text=True)
                ok = r.returncode == 0
                tail = [ln for ln in (r.stderr + r.stdout).splitlines() if ln.strip() and "Warning" not in ln]
                why = "" if ok else (tail[-1][:200] if tail else f"exit code {r.returncode}")
            except subprocess.TimeoutExpired:
                ok, why = False, f"took over {CHUNK_TIMEOUT}s"
            done = sum(1 for cx_, cy_, _ in chunks if (cdir / f"c_{cx_}_{cy_}.npz").exists())
            state = "ok" if ok else f"skipped ({why})"
            log(f"chunk {cx},{cy}: {state} in {time.time() - t:.0f}s  [{done}/{len(chunks)} done, "
                f"{(time.time() - t0) / 60:.0f} min so far]", tid)
        if attempt == 1 and any(not (cdir / f"c_{cx}_{cy}.npz").exists() for cx, cy, _ in chunks):
            log("Retrying skipped chunks once ...", tid)
    left = [f"{cx},{cy}" for cx, cy, _ in chunks if not (cdir / f"c_{cx}_{cy}.npz").exists()]
    log(f"Collect finished: {len(chunks) - len(left)}/{len(chunks)} chunks" +
        (f"; still failing: {', '.join(left)}" if left else ""), tid)


# ----------------------------------------------------------------------------- evaluate

def _load(tid):
    out = []
    for f in sorted((OUT / tid / "chunks").glob("c_*.npz")):
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        out.append({"file": f, "F": z["F"], "area": z["area"], "kfrac": z["kfrac"], "near": z["near"],
                    "vfrac": z["vfrac"], "mpp": meta["mpp"], "meta": meta})
    return out


def _labels(c):
    am2 = c["area"] * c["mpp"] ** 2
    ok = (c["vfrac"] > 0.9) & (am2 >= 6) & (am2 <= 1500)
    y = np.full(len(c["F"]), -1)
    y[ok & (c["kfrac"] >= 0.6)] = 1  # mostly inside a known footprint: roof
    y[ok & (c["near"] <= 0.0)] = 0  # nowhere near one: not a roof
    return y


def _fit(cs):
    from sklearn.ensemble import HistGradientBoostingClassifier

    X = np.vstack([c["F"][_labels(c) >= 0] for c in cs])
    Y = np.concatenate([_labels(c)[_labels(c) >= 0] for c in cs])
    w = np.where(Y == 1, (Y == 0).sum() / max((Y == 1).sum(), 1), 1.0)
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=48, l2_regularization=1.0)
    clf.fit(X, Y, sample_weight=w)
    return clf, int((Y == 1).sum()), int((Y == 0).sum())


def _buildings(c, p, thr):
    """Merge neighbouring confident roof regions into buildings: [(rect_px, overlaps_known, near_known)]."""
    z = np.load(c["file"])
    lab = z["lab"]
    H, W = c["meta"]["shape"]
    kmask = np.unpackbits(z["kmask"])[: H * W].reshape(H, W).astype(bool)
    road = np.unpackbits(z["road"])[: H * W].reshape(H, W).astype(bool)
    am2 = c["area"] * c["mpp"] ** 2
    good = (p >= thr) & (c["vfrac"] > 0.9) & (am2 >= 4) & (am2 <= 1500)
    lab2, _ = ndi.label(good[lab])
    near_mask = ndi.binary_dilation(kmask, iterations=3)
    out = []
    for k, sl in enumerate(ndi.find_objects(lab2)):
        if sl is None:
            continue
        sub = lab2[sl] == k + 1
        if not 25 <= sub.sum() * c["mpp"] ** 2 <= 1200 or road[sl][sub].mean() > 0.1:
            continue
        yy, xx = np.nonzero(sub)
        mrr = shapely.MultiPoint(np.column_stack([xx + sl[1].start, yy + sl[0].start])).convex_hull.minimum_rotated_rectangle
        if mrr.geom_type != "Polygon" or sub.sum() / max(mrr.area, 1) < 0.55:  # a line of pixels: no roof
            continue
        ce = np.asarray(mrr.exterior.coords)[:4]
        e1, e2 = np.linalg.norm(ce[1] - ce[0]), np.linalg.norm(ce[2] - ce[1])
        if max(e1, e2) / max(min(e1, e2), 1e-6) > 4.0:
            continue
        out.append((mrr, float(kmask[sl][sub].mean()), float(near_mask[sl][sub].mean())))
    return out, kmask


def evaluate(tid, review_thr=0.9):
    cs = _load(tid)
    if len(cs) < 4:
        raise SystemExit("Not enough chunks collected yet: run collect first")
    lines = []

    def say(s):
        log(s, tid)
        lines.append(s)

    folds = [[c for i, c in enumerate(cs) if i % 2 == 0], [c for i, c in enumerate(cs) if i % 2 == 1]]
    for fi in (0, 1):
        clf, npos, nneg = _fit(folds[fi])
        say(f"Trained on half the corridor: {npos} roof / {nneg} non-roof regions; testing on the other half")
        for c in folds[1 - fi]:
            c["p"] = clf.predict_proba(c["F"])[:, 1]
    say("")
    say("threshold | region precision | known buildings found | new buildings proposed")
    proposals = {}
    for thr in (0.5, 0.7, 0.8, 0.9, 0.95):
        tp = fp = found = total = new = 0
        props = []
        for c in cs:
            y = _labels(c)
            sel = y >= 0
            pr = c["p"][sel] >= thr
            tp += int((pr & (y[sel] == 1)).sum())
            fp += int((pr & (y[sel] == 0)).sum())
            bl, kmask = _buildings(c, c["p"], thr)
            kl, kn = ndi.label(kmask)
            total += kn
            if kn and bl:
                det = np.zeros(kmask.shape, bool)
                for mrr, _, _ in bl:
                    x0, y0, x1, y1 = (int(v) for v in mrr.bounds)
                    det[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1] = True
                found += int((np.asarray(ndi.maximum(det.astype(int), kl, np.arange(1, kn + 1))) > 0).sum())
            for mrr, kov, near in bl:
                if near == 0:
                    new += 1
                    props.append((c, mrr))
        proposals[thr] = props
        say(f"{thr:9.2f} | {tp / max(tp + fp, 1):16.3f} | {found:6d} of {total:<6d}       | {new}")
    # close-ups of proposals for a human to judge (are they really buildings?)
    props = proposals.get(review_thr, [])
    rng = np.random.default_rng(1)
    pick = [props[i] for i in rng.choice(len(props), min(36, len(props)), replace=False)] if props else []
    tiles, mos_cache = [], {}
    for c, mrr in pick:
        key = str(c["file"])
        if key not in mos_cache:
            mos_cache = {key: mosaic(c["meta"]["tiles"])[0].image[..., :3]}
        img = mos_cache[key]
        cx_, cy_ = mrr.centroid.x, mrr.centroid.y
        x0, y0 = int(max(cx_ - 45, 0)), int(max(cy_ - 45, 0))
        crop = Image.fromarray(np.ascontiguousarray(img[y0:y0 + 90, x0:x0 + 90])).convert("RGB")
        ImageDraw.Draw(crop).line([(x - x0, y - y0) for x, y in mrr.exterior.coords], fill=(255, 0, 255), width=1)
        tiles.append(crop.resize((180, 180), Image.NEAREST))
    if tiles:
        cols = 6
        sheet = Image.new("RGB", (cols * 182, ((len(tiles) + cols - 1) // cols) * 182), (255, 255, 255))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * 182, (i // cols) * 182))
        sheet.save(OUT / tid / "review.png")
        say(f"\nreview.png: {len(tiles)} close-ups of proposed new buildings at threshold {review_thr} (magenta)")
    (OUT / tid / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    say(f"Report written to {OUT / tid / 'report.txt'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["all", "collect", "evaluate", "_chunk"])
    ap.add_argument("track_id")
    ap.add_argument("cx", nargs="?", type=int)
    ap.add_argument("cy", nargs="?", type=int)
    a = ap.parse_args(argv)
    (OUT / a.track_id).mkdir(parents=True, exist_ok=True)
    if a.step == "_chunk":
        run_chunk(a.track_id, a.cx, a.cy)
        return
    if a.step in ("all", "collect"):
        collect(a.track_id)
    if a.step in ("all", "evaluate"):
        evaluate(a.track_id)


if __name__ == "__main__":
    main()
