"""National surface / terrain height grids (DSM + DTM) published without an account.

Most countries publish their airborne LiDAR as two rasters rather than point clouds: a
surface model (first return: roofs and treetops) and a terrain model (bare ground). Their
difference is the height of every building and tree, which is all real3d needs.

Each provider answers `heights(bounds, crs)`-style requests through `grids(cx, cy, proj)`:
given ENU cell centres it returns (surface, ground) sampled onto them, NaN where it has no
data. Downloads are cached per provider and window.

Providers (all keyless; licences in the README):
  Netherlands  AHN (PDOK WCS, 0.5 m)              England  EA LiDAR composite (WCS, 1 m)
  France       IGN LiDAR HD (Geoplateforme WMS-R)  Flanders DHM Vlaanderen II (WCS, 1 m)
  Germany/NRW  Geobasis NRW DOM / DGM (WCS, 1 m)   Poland   GUGiK NMPT / NMT (WCS)
  Switzerland  swisstopo swissSURFACE3D / swissALTI3D (STAC, 0.5 m COG)
  Canada       NRCan HRDEM LiDAR projects (STAC, 1 m COG)
  New Zealand  LINZ national DSM / DEM 1 m (open-data bucket COGs)
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import shapely
from scipy import ndimage as ndi

from ..config import CACHE_DIR

CACHE = CACHE_DIR / "dsm"
CACHE.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "TrackForge/1.0"}
MIN_VALID = -500.0  # anything below is a nodata fill value (-9999, -32767, -3.4e38 ...)


@lru_cache(maxsize=None)
def _to_native(epsg):
    import pyproj
    return pyproj.Transformer.from_crs(4326, epsg, always_xy=True)


BACKOFF = (5, 15, 30, 60)  # s: waits after "too many requests" / "busy" replies


def _http(url, params=None, timeout=120, backoff=BACKOFF):
    """GET with retries. Rate limits (429) and busy servers (502/503/504) are waited out with a
    growing pause (or the server's Retry-After); other network errors are retried quickly."""
    import time

    import requests
    last = None
    waits = list(backoff)
    quick = 2
    while True:
        try:
            r = requests.get(url, params=params, timeout=timeout, headers=UA)
            if r.status_code == 200:
                return r.content
            if r.status_code in (400, 404):
                return None
            last = f"HTTP {r.status_code}"
            if r.status_code in (429, 502, 503, 504) and waits:
                ra = r.headers.get("Retry-After", "")
                time.sleep(min(float(ra), 120.0) if ra.replace(".", "", 1).isdigit() else waits[0])
                waits.pop(0)
                continue
        except requests.RequestException as ex:
            last = type(ex).__name__
        if quick <= 0:
            break
        quick -= 1
    raise IOError(f"height grid download failed ({last}"
                  + ("; the server is limiting requests, try again later" if last == "HTTP 429" else "")
                  + f"): {url.split('?')[0]}")


def _clean(a, nodata=None):
    a = np.asarray(a, np.float32)
    bad = ~np.isfinite(a) | (a < MIN_VALID) | (a > 9000)
    if nodata is not None:
        bad |= a == np.float32(nodata)
    return np.where(bad, np.nan, a)


def _decode(content, bounds, res):
    """A raster response (GeoTIFF, a multipart wrapping one, or an ASCII grid) as an array
    covering bounds (north row first) at res, NaN = no data."""
    import rasterio
    from rasterio.windows import from_bounds

    if content is None:
        return None
    k = min([i for i in (content.find(b"II*\x00"), content.find(b"MM\x00*")) if i >= 0], default=-1)
    if k >= 0:  # GeoTIFF (possibly inside a multipart response)
        with rasterio.open(io.BytesIO(content[k:])) as ds:
            if ds.dtypes[0] == "uint8":
                return None  # a rendered picture, not heights
            w = from_bounds(*bounds, transform=ds.transform)
            ny, nx = _shape(bounds, res)
            a = ds.read(1, window=w, out_shape=(ny, nx), boundless=True, fill_value=np.nan, masked=False,
                        resampling=rasterio.enums.Resampling.bilinear)
            return _clean(a, ds.nodata)
    txt = content.decode("latin1")
    i = txt.find("ncols")
    if i >= 0:  # ESRI ASCII grid (Poland)
        body = txt[i:].split("\r\n--")[0].split("\n--")[0]
        head = dict(re.findall(r"(?im)^\s*(ncols|nrows|xllcorner|yllcorner|xllcenter|yllcenter|cellsize|nodata_value)\s+(\S+)", body))
        ncol, nrow, cs = int(head["ncols"]), int(head["nrows"]), float(head["cellsize"])
        lines = body.splitlines()
        start = next(j for j, ln in enumerate(lines) if re.match(r"^\s*[-\d.]", ln) and not re.match(r"(?i)^\s*[a-z]", ln))
        vals = np.array(" ".join(lines[start:]).split(), np.float32)[: ncol * nrow]
        if len(vals) < ncol * nrow:
            return None
        grid = vals.reshape(nrow, ncol)
        x0 = float(head.get("xllcorner", float(head.get("xllcenter", 0)) - cs / 2))
        y0 = float(head.get("yllcorner", float(head.get("yllcenter", 0)) - cs / 2))
        grid = _clean(grid, head.get("nodata_value") and float(head["nodata_value"]))
        return _resample(grid, (x0, y0, x0 + ncol * cs, y0 + nrow * cs), bounds, res)
    return None


def _sample(a, rows, cols):
    """Bilinear sample of a at fractional (row, col); cells next to no-data use their valid
    neighbours only, and NaN where most of the weight is no data."""
    ok = np.isfinite(a)
    v = ndi.map_coordinates(np.where(ok, a, 0.0), [rows, cols], order=1, mode="constant", cval=0.0)
    w = ndi.map_coordinates(ok.astype(np.float32), [rows, cols], order=1, mode="constant", cval=0.0)
    return np.where(w > 0.5, v / np.maximum(w, 1e-6), np.nan).astype(np.float32)


def _shape(bounds, res):
    return int(round((bounds[3] - bounds[1]) / res)), int(round((bounds[2] - bounds[0]) / res))


def _resample(grid, gb, bounds, res):
    """grid (north row first) over gb -> the bounds window at res (bilinear, NaN outside)."""
    ny, nx = _shape(bounds, res)
    gres_x = (gb[2] - gb[0]) / grid.shape[1]
    gres_y = (gb[3] - gb[1]) / grid.shape[0]
    xs = bounds[0] + (np.arange(nx) + 0.5) * res
    ys = bounds[3] - (np.arange(ny) + 0.5) * res
    cols = (xs - gb[0]) / gres_x - 0.5
    rows = (gb[3] - ys) / gres_y - 0.5
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return _sample(grid, rr, cc)


class RasterProvider:
    """Base: subclasses set name, epsg, bbox (lon/lat) and res, and implement _fetch."""
    name = "?"
    epsg = 4326
    bbox = (-180, -90, 180, 90)
    res = 1.0
    licence = ""

    def coverage(self, area_ll):
        """[(name, year, url, geometry)] like the point-cloud providers: the provider's box."""
        box = shapely.box(*self.bbox)
        return [(self.name, 0, "", box)] if box.intersects(area_ll) else []

    def covers(self, area_ll):
        return shapely.box(*self.bbox).intersects(area_ll)

    def _fetch(self, which, bounds):  # -> array over bounds at self.res (north row first) or None
        raise NotImplementedError

    def _cached(self, which, bounds):
        key = hashlib.sha1(json.dumps([self.name, which, [round(b, 1) for b in bounds], self.res]).encode()).hexdigest()[:20]
        path = CACHE / f"{type(self).__name__}_{key}.npz"
        if path.exists():
            z = np.load(path)
            return z["a"] if z["a"].size else None
        a = self._fetch(which, bounds)
        np.savez_compressed(path, a=np.zeros(0, np.float32) if a is None else a.astype(np.float32))
        return a

    def grids(self, cx, cy, proj):
        """(surface, ground) sampled at ENU cell centres cx, cy (2-D arrays); NaN = no data.
        None when the provider has nothing here."""
        lon, lat = proj.inv(cx.ravel(), cy.ravel())
        x, y = _to_native(self.epsg).transform(lon, lat)
        pad = 4 * self.res
        bounds = (np.floor((x.min() - pad) / 10) * 10, np.floor((y.min() - pad) / 10) * 10,
                  np.ceil((x.max() + pad) / 10) * 10, np.ceil((y.max() + pad) / 10) * 10)
        out = []
        for which in ("dsm", "dtm"):
            a = self._cached(which, bounds)
            if a is None or not np.isfinite(a).any():
                return None
            rows = (bounds[3] - y) / self.res - 0.5
            cols = (x - bounds[0]) / self.res - 0.5
            out.append(_sample(a, rows, cols).reshape(cx.shape))
        return out[0], out[1]


class WCSProvider(RasterProvider):
    url = {"dsm": "", "dtm": ""}
    coverage_id = {"dsm": "", "dtm": ""}
    axes = ("x", "y")
    fmt = "image/tiff"

    def _fetch(self, which, bounds):
        x0, y0, x1, y1 = bounds
        params = [("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"),
                  ("coverageId", self.coverage_id[which]), ("format", self.fmt),
                  ("subset", f"{self.axes[0]}({x0},{x1})"), ("subset", f"{self.axes[1]}({y0},{y1})")]
        return _decode(_http(self.url[which], params), bounds, self.res)


class AHN(WCSProvider):
    name = "AHN Netherlands (PDOK, CC0)"
    epsg, bbox, res = 28992, (3.2, 50.7, 7.3, 53.7), 0.5
    url = {"dsm": "https://service.pdok.nl/rws/ahn/wcs/v1_0", "dtm": "https://service.pdok.nl/rws/ahn/wcs/v1_0"}
    coverage_id = {"dsm": "dsm_05m", "dtm": "dtm_05m"}


class EnglandEA(WCSProvider):
    name = "Environment Agency LiDAR, England (OGL)"
    epsg, bbox, res = 27700, (-6.5, 49.8, 2.0, 55.9), 1.0
    url = {"dsm": "https://environment.data.gov.uk/spatialdata/lidar-composite-digital-surface-model-first-return-dsm-1m/wcs",
           "dtm": "https://environment.data.gov.uk/spatialdata/lidar-composite-digital-terrain-model-dtm-1m/wcs"}
    coverage_id = {"dsm": "df4e3ec3-315e-48aa-aaaf-b5ae74d7b2bb__Lidar_Composite_Elevation_FZ_DSM_1m",
                   "dtm": "13787b9a-26a4-4775-8523-806d13af58fc__Lidar_Composite_Elevation_DTM_1m"}
    axes = ("E", "N")


class NRW(WCSProvider):
    name = "Geobasis NRW, Germany (dl-de/zero-2-0)"
    epsg, bbox, res = 25832, (5.8, 50.3, 9.5, 52.6), 1.0
    url = {"dsm": "https://www.wcs.nrw.de/geobasis/wcs_nw_dom", "dtm": "https://www.wcs.nrw.de/geobasis/wcs_nw_dgm"}
    coverage_id = {"dsm": "nw_dom", "dtm": "nw_dgm"}


class Flanders(WCSProvider):
    name = "DHM Vlaanderen II, Flanders (Modellicentie Gratis Hergebruik)"
    epsg, bbox, res = 31370, (2.5, 50.65, 5.95, 51.55), 1.0
    url = {"dsm": "https://geo.api.vlaanderen.be/DHMV/wcs", "dtm": "https://geo.api.vlaanderen.be/DHMV/wcs"}
    coverage_id = {"dsm": "DHMVII_DSM_1m", "dtm": "DHMVII_DTM_1m"}


class Poland(WCSProvider):
    name = "GUGiK NMPT / NMT, Poland (open)"
    epsg, bbox, res = 2180, (14.0, 49.0, 24.2, 54.9), 1.0
    url = {"dsm": "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMPT/GRID1/WCS/DigitalSurfaceModel",
           "dtm": "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMT/GRID1/WCS/DigitalTerrainModelFormatTIFF"}
    coverage_id = {"dsm": "DSM_PL-KRON86-NH", "dtm": "DTM_PL-KRON86-NH_TIFF"}
    fmts = {"dsm": "image/x-aaigrid", "dtm": "image/tiff"}  # the DSM's TIFF is a rendered picture

    def _fetch(self, which, bounds):
        self.fmt = self.fmts[which]
        return super()._fetch(which, bounds)


class FranceLidarHD(RasterProvider):
    name = "IGN LiDAR HD, France (Licence Ouverte 2.0)"
    epsg, bbox, res = 2154, (-5.3, 41.3, 9.7, 51.2), 1.0
    URL = "https://data.geopf.fr/wms-r"
    LAYER = {"dsm": "IGNF_LIDAR-HD_MNS_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93",
             "dtm": "IGNF_LIDAR-HD_MNT_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93"}

    def _fetch(self, which, bounds):
        ny, nx = _shape(bounds, self.res)
        params = {"service": "WMS", "version": "1.3.0", "request": "GetMap", "layers": self.LAYER[which],
                  "styles": "", "crs": f"EPSG:{self.epsg}", "bbox": ",".join(str(b) for b in bounds),
                  "width": nx, "height": ny, "format": "image/geotiff"}
        return _decode(_http(self.URL, params), bounds, self.res)


class COGMosaic(RasterProvider):
    """Tiles / projects published as cloud-optimised GeoTIFFs: read just the window needed
    from each (newest first) and fill the gaps from older ones."""

    def sources(self, which, bounds):  # -> [url] newest first, all in self.epsg
        raise NotImplementedError

    def _fetch(self, which, bounds):
        import rasterio
        from rasterio.windows import Window, from_bounds

        ny, nx = _shape(bounds, self.res)
        out = np.full((ny, nx), np.nan, np.float32)
        env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1",
                   CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff", GDAL_HTTP_USERAGENT=UA["User-Agent"],
                   GDAL_HTTP_TIMEOUT="90", GDAL_HTTP_CONNECTTIMEOUT="20")
        with rasterio.Env(**env):
            for url in self.sources(which, bounds):
                if np.isfinite(out).all():
                    break
                try:
                    with rasterio.open(url) as ds:
                        # read only the overlap (boundless reads of big remote files are slow)
                        full = Window(0, 0, ds.width, ds.height)
                        w = from_bounds(*bounds, transform=ds.transform).round_offsets().round_lengths()
                        try:
                            w = w.intersection(full)
                        except rasterio.errors.WindowError:
                            continue
                        if w.width < 1 or w.height < 1:
                            continue
                        raw = _clean(ds.read(1, window=w), ds.nodata)
                        a = _resample(raw, ds.window_bounds(w), bounds, self.res)
                except rasterio.errors.RasterioIOError as ex:
                    raise IOError(f"height grid read failed: {url}") from ex
                gap = ~np.isfinite(out)
                out[gap] = a[gap]
        return out if np.isfinite(out).any() else None


class Switzerland(COGMosaic):
    name = "swisstopo swissSURFACE3D / swissALTI3D, Switzerland (open, OGD)"
    epsg, bbox, res = 2056, (5.9, 45.8, 10.5, 47.85), 0.5
    STAC = "https://data.geo.admin.ch/api/stac/v0.9/collections/{}/items"
    COLL = {"dsm": "ch.swisstopo.swisssurface3d-raster", "dtm": "ch.swisstopo.swissalti3d"}

    def sources(self, which, bounds):
        import pyproj
        t = pyproj.Transformer.from_crs(self.epsg, 4326, always_xy=True)
        lon, lat = t.transform([bounds[0], bounds[2], bounds[0], bounds[2]], [bounds[1], bounds[1], bounds[3], bounds[3]])
        bb = f"{min(lon)},{min(lat)},{max(lon)},{max(lat)}"
        items, url = [], self.STAC.format(self.COLL[which])
        params = {"bbox": bb, "limit": 100}
        while url:
            j = json.loads(_http(url, params) or b"{}")
            items += j.get("features", [])
            nxt = [l for l in j.get("links", []) if l.get("rel") == "next"]
            url, params = (nxt[0]["href"], None) if nxt else (None, None)
        items.sort(key=lambda f: f.get("properties", {}).get("datetime") or "", reverse=True)
        out = []
        for f in items:
            cog = [a["href"] for a in f["assets"].values()
                   if "cloud-optimized" in (a.get("type") or "") and abs((a.get("eo:gsd") or a.get("gsd") or 0) - 0.5) < 1e-6]
            out += cog[:1]
        return out


class CanadaHRDEM(COGMosaic):
    name = "NRCan HRDEM LiDAR, Canada (Open Government Licence - Canada)"
    epsg, bbox, res = 3979, (-141.0, 41.6, -52.0, 83.2), 1.0
    SEARCH = "https://datacube.services.geo.ca/stac/api/collections/hrdem-lidar/items"

    def sources(self, which, bounds):
        import pyproj
        t = pyproj.Transformer.from_crs(self.epsg, 4326, always_xy=True)
        lon, lat = t.transform([bounds[0], bounds[2], bounds[0], bounds[2]], [bounds[1], bounds[1], bounds[3], bounds[3]])
        bb = f"{min(lon)},{min(lat)},{max(lon)},{max(lat)}"
        items, url, params = [], self.SEARCH, {"bbox": bb, "limit": 50}
        while url and len(items) < 200:
            j = json.loads(_http(url, params) or b"{}")
            items += j.get("features", [])
            nxt = [l for l in j.get("links", []) if l.get("rel") == "next"]
            url, params = (nxt[0]["href"], None) if nxt else (None, None)
        items.sort(key=lambda f: f.get("properties", {}).get("datetime") or "", reverse=True)
        return ["/vsicurl/" + f["assets"][which]["href"] for f in items if which in f.get("assets", {})]


class NewZealand(COGMosaic):
    name = "LINZ national DSM / DEM 1 m, New Zealand (CC BY 4.0)"
    epsg, bbox, res = 2193, (165.8, -47.4, 178.7, -34.3), 1.0
    BASE = "https://nz-elevation.s3.ap-southeast-2.amazonaws.com/new-zealand/new-zealand/{}/2193/"
    COLL = {"dsm": "dsm_1m", "dtm": "dem_1m"}

    def __init__(self):
        self._index = None

    def _sheets(self):
        """[(sheet, bbox lon/lat)] for the 1:50k sheets the national mosaics are cut into."""
        if self._index is None:
            path = CACHE / "nz_sheets.json"
            if not path.exists():
                col = json.loads(_http(self.BASE.format("dsm_1m") + "collection.json"))
                names = [l["href"][2:-5] for l in col["links"] if l["rel"] == "item"]

                def bb(n):
                    return n, json.loads(_http(self.BASE.format("dsm_1m") + n + ".json"))["bbox"]

                with ThreadPoolExecutor(max_workers=16) as pool:
                    path.write_text(json.dumps(list(pool.map(bb, names))))
            self._index = json.loads(path.read_text())
        return self._index

    def sources(self, which, bounds):
        import pyproj
        t = pyproj.Transformer.from_crs(self.epsg, 4326, always_xy=True)
        lon, lat = t.transform([bounds[0], bounds[2], bounds[0], bounds[2]], [bounds[1], bounds[1], bounds[3], bounds[3]])
        win = shapely.box(min(lon), min(lat), max(lon), max(lat))
        return ["/vsicurl/" + self.BASE.format(self.COLL[which]) + n + ".tiff"
                for n, b in self._sheets() if shapely.box(*b).intersects(win)]


RASTER_PROVIDERS = [AHN(), EnglandEA(), NRW(), Flanders(), FranceLidarHD(), Poland(), Switzerland(),
                    CanadaHRDEM(), NewZealand()]
