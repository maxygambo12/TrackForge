"""Airborne LiDAR point clouds where a country publishes them (the "local upgrade" layer).

Providers expose `coverage(area_ll)` and `points(area_ll)`. Points are returned in Web
Mercator (EPSG:3857) with ASPRS classes (1 unclassified, 2 ground, 3/4/5 low/medium/high
vegetation, 6 building) and each point's number of returns (several = vegetation). Implemented:

* USGS 3DEP (United States, public domain): the Entwine Point Tile (EPT) copies in the AWS
  open-data bucket usgs-lidar-public. The newest survey covering each area wins.

Countries that publish surface / terrain height grids instead of points are in services.dsm;
providers_for() returns every source that may cover an area, point clouds first, and real3d
picks per tile whichever actually has data there.
"""
from __future__ import annotations

import io
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
import shapely.prepared

from ..config import CACHE_DIR

CACHE = CACHE_DIR / "lidar"
CACHE.mkdir(parents=True, exist_ok=True)
KEEP_CLASSES = (1, 2, 3, 4, 5, 6)  # 1 = unclassified: some surveys only label ground


def _merc(lon, lat):
    x = np.radians(lon) * 6378137.0
    y = np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * 6378137.0
    return x, y


def _to_merc(geom_ll):
    return shapely.transform(geom_ll, lambda c: np.column_stack(_merc(c[:, 0], c[:, 1])))


class USGS3DEP:
    name = "USGS 3DEP (public domain)"
    INDEX = "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson"
    TARGET_CELL = 120.0  # m: deepest octree cells fetched (~1.5-2 points / m2: houses and treetops)

    def __init__(self):
        self._sets = None

    def _datasets(self):
        if self._sets is None:
            path = CACHE / "usgs_resources.geojson"
            if not path.exists():
                import requests
                r = requests.get(self.INDEX, timeout=120)
                r.raise_for_status()
                path.write_bytes(r.content)
            d = json.loads(path.read_text("utf-8"))
            names = [f["properties"]["name"] for f in d["features"]]
            geoms = shapely.from_geojson([json.dumps(f["geometry"]) for f in d["features"]])
            urls = [f["properties"]["url"] for f in d["features"]]
            years = [max([int(y) for y in re.findall(r"(?:19|20)\d\d", n)] or [0]) for n in names]
            self._sets = (names, geoms, urls, years, shapely.STRtree(geoms))
        return self._sets

    def coverage(self, area_ll):
        """[(name, year, url, geometry lon/lat)] covering the area, newest first."""
        names, geoms, urls, years, tree = self._datasets()
        hits = [i for i in tree.query(area_ll) if geoms[i].intersects(area_ll)]
        hits.sort(key=lambda i: -years[i])
        return [(names[i], years[i], urls[i], geoms[i]) for i in hits]

    def covers(self, area_ll):
        return bool(self.coverage(area_ll))

    # ---- EPT
    @staticmethod
    def _get(url, timeout=60):
        import requests
        for attempt in range(4):
            try:
                r = requests.get(url, timeout=timeout)
                if r.status_code == 200:
                    return r.content
                if r.status_code == 404:
                    return None
            except requests.RequestException:
                pass
        raise IOError(f"LiDAR download failed: {url.split('?')[0]}")

    def _hierarchy(self, base, key, ds_dir):
        ds_dir.mkdir(parents=True, exist_ok=True)
        path = ds_dir / f"h_{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        data = self._get(f"{base}/ept-hierarchy/{key}.json")
        h = json.loads(data) if data else {}
        path.write_text(json.dumps(h))
        return h

    def _nodes(self, base, ept, area_m, ds_dir):
        """EPT node keys intersecting area_m down to the depth giving TARGET_CELL cells."""
        b = ept["bounds"]
        size = b[3] - b[0]
        max_d = int(np.ceil(np.log2(size / self.TARGET_CELL)))
        prep = shapely.prepared.prep(area_m)

        def touches(k):
            d, x, y, _ = (int(v) for v in k.split("-"))
            cs = size / 2 ** d
            return d <= max_d and prep.intersects(
                shapely.box(b[0] + x * cs, b[1] + y * cs, b[0] + (x + 1) * cs, b[1] + (y + 1) * cs))

        out, todo = [], ["0-0-0-0"]
        while todo:  # only open hierarchy pages for cells that touch the area
            for k, n in self._hierarchy(base, todo.pop(), ds_dir).items():
                if not touches(k):
                    continue
                if n == -1:
                    todo.append(k)
                elif n > 0:
                    out.append(k)
        return out

    def _node_points(self, base, key, ds_dir):
        path = ds_dir / f"{key}.v2.npz"
        if path.exists():
            z = np.load(path)
            return z["xyz"], z["c"], z["nr"]
        import laspy
        data = self._get(f"{base}/ept-data/{key}.laz")
        if not data:
            xyz, c, nr = np.zeros((0, 3)), np.zeros(0, np.uint8), np.zeros(0, np.uint8)
        else:
            las = laspy.read(io.BytesIO(data))
            c = np.asarray(las.classification, np.uint8)
            keep = np.isin(c, KEEP_CLASSES)
            xyz = np.column_stack([np.asarray(las.x)[keep], np.asarray(las.y)[keep], np.asarray(las.z)[keep]])
            c = c[keep]
            nr = np.asarray(las.number_of_returns, np.uint8)[keep]
        np.savez_compressed(path, xyz=xyz.astype(np.float64), c=c, nr=nr)
        return xyz, c, nr

    def points(self, area_ll, progress=None):
        """(xyz (N, 3) EPSG:3857 metres, class (N,), returns (N,)); newest survey per place."""
        remaining = area_ll
        parts_xyz, parts_c, parts_nr = [], [], []
        sets = self.coverage(area_ll)
        jobs = []
        for name, year, url, geom in sets:
            if remaining.is_empty:
                break
            take = remaining.intersection(geom)
            if take.is_empty or take.area < 1e-9:
                continue
            remaining = remaining.difference(geom)
            base = url.rsplit("/", 1)[0]
            ds_dir = CACHE / name
            ds_dir.mkdir(parents=True, exist_ok=True)
            ept_path = ds_dir / "ept.json"
            if not ept_path.exists():
                ept_path.write_bytes(self._get(url))
            ept = json.loads(ept_path.read_text())
            take_m = _to_merc(take)
            for k in self._nodes(base, ept, take_m, ds_dir):
                jobs.append((base, k, ds_dir, take_m))
        done = [0]

        def work(job):
            base, k, ds_dir, take_m = job
            xyz, c, nr = self._node_points(base, k, ds_dir)
            if len(xyz):
                inside = shapely.contains_xy(take_m, xyz[:, 0], xyz[:, 1])
                xyz, c, nr = xyz[inside], c[inside], nr[inside]
            done[0] += 1
            if progress:
                progress(done[0] / max(1, len(jobs)))
            return xyz, c, nr

        with ThreadPoolExecutor(max_workers=8) as pool:
            for xyz, c, nr in pool.map(work, jobs):
                if len(xyz):
                    parts_xyz.append(xyz)
                    parts_c.append(c)
                    parts_nr.append(nr)
        if not parts_xyz:
            return np.zeros((0, 3)), np.zeros(0, np.uint8), np.zeros(0, np.uint8)
        return np.vstack(parts_xyz), np.concatenate(parts_c), np.concatenate(parts_nr)


def _providers():
    from .dsm import RASTER_PROVIDERS
    return [USGS3DEP()] + RASTER_PROVIDERS


PROVIDERS = _providers()


def providers_for(area_ll):
    """Every provider that may have data somewhere in the area (point clouds first)."""
    out = []
    for p in PROVIDERS:
        try:
            if p.covers(area_ll):
                out.append(p)
        except Exception:
            continue
    return out
