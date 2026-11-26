"""Fuzzy place/road search.

Sources, queried in parallel:
  * Photon (komoot, OSM)  - built for search-as-you-type, strong on POIs (raceways, passes...)
  * Mapbox Geocoding v6   - typo-tolerant, strong on streets/places (only with MAPBOX_TOKEN)
  * Nominatim (OSM)       - only for "deep" searches (Enter), per its no-autocomplete policy

Results are merged, de-duplicated and re-ranked locally with accent-insensitive fuzzy
matching, a feature-type weight and a bias towards the current map view. Coordinates in
many formats (decimal, DMS, Google/OSM/Apple map links) are recognised before any lookup.
"""
from __future__ import annotations

import math
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher

from ..config import NOMINATIM_URL
from .http import session
from .imagery import token as mapbox_token

PHOTON_URL = "https://photon.komoot.io/api/"
MAPBOX_URL = "https://api.mapbox.com/search/geocode/v6/forward"

_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="search")
_cache: dict[tuple, tuple[float, list]] = {}
_cache_lock = threading.Lock()
_nom_lock = threading.Lock()
_nom_last = [0.0]
CACHE_TTL = 3600
_down_until: dict[str, float] = {}  # provider -> time until which it is skipped (circuit breaker)


def _guarded(name: str, fn, *args) -> list:
    """Run a provider; on failure skip it for 60 s so typing stays fast."""
    if _down_until.get(name, 0) > time.time():
        return []
    try:
        return fn(*args)
    except Exception:
        _down_until[name] = time.time() + 60
        return []


@dataclass
class Result:
    name: str
    label: str  # secondary line: street / city / region / country
    lat: float
    lon: float
    kind: str  # track | road | place | poi | address | region | coords
    source: str
    bbox: list[float] | None = None  # w, s, e, n
    score: float = 0.0
    sources: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        d = asdict(self)
        d["score"] = round(self.score, 3)
        return d


# ------------------------------------------------------------------ text helpers

ABBREV = {
    "rd": "road", "st": "street", "ave": "avenue", "av": "avenue", "blvd": "boulevard", "hwy": "highway",
    "mt": "mount", "mtn": "mountain", "dr": "drive", "ln": "lane", "pkwy": "parkway", "rte": "route",
    "ct": "court", "pl": "place", "sq": "square", "n": "north", "s": "south", "e": "east", "w": "west",
    "str": "strasse", "ste": "sainte", "cv": "cove", "nat": "national", "pk": "park",
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = s.replace("ß", "ss")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return " ".join(ABBREV.get(t, t) for t in s.split())


STOP = {"de", "la", "le", "les", "du", "des", "di", "del", "della", "da", "do", "dos", "das", "el", "los", "las",
        "the", "of", "and", "at", "on", "in", "von", "der", "die", "das", "und", "a", "an", "y", "e"}


def similarity(query: str, text: str) -> float:
    """0..1, tolerant to typos, word order, accents and extra words in the candidate."""
    q, t = norm(query), norm(text)
    if not q or not t:
        return 0.0
    if t == q:
        return 1.0
    whole = SequenceMatcher(None, q, t).ratio()
    prefix = 1.0 if t.startswith(q) else (0.92 if any(w.startswith(q) for w in t.split()) else 0.0)
    qt, tt = q.split(), t.split()
    # filler words ("de", "la", "the"...) shouldn't make unrelated names look similar
    if len([w for w in qt if w not in STOP]) >= 1:
        qt = [w for w in qt if w not in STOP] or qt
        tt = [w for w in tt if w not in STOP] or tt
    per = []
    for w in qt:
        best = 0.0
        for v in tt:
            r = SequenceMatcher(None, w, v).ratio()
            if v.startswith(w) and len(w) >= 3:
                r = max(r, 0.9)
            best = max(best, r)
        per.append(best)
    tokens = sum(per) / len(per)
    coverage = min(1.0, len(qt) / max(1, len(tt)))  # prefer names that aren't much longer
    return max(whole, prefix * (0.85 + 0.15 * coverage), tokens * (0.8 + 0.2 * coverage))


KIND_WEIGHT = {"track": 1.0, "road": 0.85, "place": 0.85, "region": 0.7, "poi": 0.55, "address": 0.6, "coords": 1.0}

TRACK_VALUES = {"raceway", "motorsport", "karting", "race_track", "track"}
ROAD_KEYS = {"highway"}
PLACE_VALUES = {"city", "town", "village", "hamlet", "suburb", "locality", "neighbourhood", "quarter", "island",
                "municipality", "borough"}
REGION_VALUES = {"state", "county", "region", "country", "province", "district", "mountain_range", "peak", "pass",
                 "mountain_pass", "valley", "lake", "bay"}


def _kind_osm(key: str, value: str) -> str:
    if value in TRACK_VALUES or key == "sport" and value == "motor":
        return "track"
    if key in ROAD_KEYS:
        return "road"
    if key == "place" and value in PLACE_VALUES or value in PLACE_VALUES:
        return "place"
    if value in REGION_VALUES or key in ("boundary", "natural"):
        return "region"
    return "poi"


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(min(1.0, math.sqrt(a)))


# ------------------------------------------------------------------ coordinates

_NUM = r"[-+]?\d+(?:[.,]\d+)?"


def _dms_to_deg(deg, minutes, seconds, hemi) -> float:
    v = abs(float(deg)) + float(minutes or 0) / 60 + float(seconds or 0) / 3600
    return -v if (hemi or "").upper() in ("S", "W") or str(deg).startswith("-") else v


def parse_coords(q: str) -> tuple[float, float] | None:
    """Return (lat, lon) for decimal, DMS or map-link input."""
    s = q.strip()
    # map links: Google (@lat,lon or q=lat,lon or !3dlat!4dlon), OSM (#map=z/lat/lon or mlat/mlon), Apple (ll=)
    m = (re.search(r"@(" + _NUM + r"),(" + _NUM + r")", s)
         or re.search(r"!3d(" + _NUM + r")!4d(" + _NUM + r")", s)
         or re.search(r"[?&](?:q|ll|query|center)=(" + _NUM + r")(?:,|%2C)\s*(" + _NUM + r")", s))
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        return (lat, lon) if abs(lat) <= 90 and abs(lon) <= 180 else None
    m = re.search(r"map=\d+(?:\.\d+)?/(" + _NUM + r")/(" + _NUM + r")", s)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.search(r"mlat=(" + _NUM + r").*mlon=(" + _NUM + r")", s)
    if m:
        return float(m.group(1)), float(m.group(2))
    # DMS: 43°44'18"N 7°25'25"E  /  43 44 18 N, 7 25 25 E  /  N43.738 E7.424
    dms = re.findall(
        r"([NSEW])?\s*(-?\d+(?:\.\d+)?)\s*[°º d]\s*(?:(\d+(?:\.\d+)?)\s*['′m ]\s*)?(?:(\d+(?:\.\d+)?)\s*[\"″s]?\s*)?([NSEW])?",
        s.upper(),
    )
    dms = [d for d in dms if d[1] and (d[0] or d[4] or "°" in s or "º" in s)]
    if len(dms) == 2:
        vals = []
        for pre, deg, mi, se, post in dms:
            vals.append((_dms_to_deg(deg, mi, se, pre or post), (pre or post)))
        (a, ha), (b, hb) = vals
        if ha in ("E", "W") or hb in ("N", "S"):
            a, b = b, a
        if abs(a) <= 90 and abs(b) <= 180:
            return a, b
    # decimal pair
    m = re.fullmatch(r"\(?\s*(" + _NUM + r")\s*[,;\s]\s*(" + _NUM + r")\s*\)?", s.replace(", ", ","))
    if m:
        a, b = (float(x.replace(",", ".")) if x.count(",") == 1 and "." not in x else float(x) for x in m.groups())
        if abs(a) > 90 and abs(b) <= 90:  # looks like lon, lat
            a, b = b, a
        if abs(a) <= 90 and abs(b) <= 180:
            return a, b
    return None


# ------------------------------------------------------------------ providers

def _photon(q: str, lat, lon, limit: int, osm_tag: str | None = None) -> list[Result]:
    params = {"q": q, "limit": limit}
    if osm_tag:
        params["osm_tag"] = osm_tag
    if lat is not None and lon is not None:
        params.update({"lat": round(lat, 3), "lon": round(lon, 3), "location_bias_scale": 0.3})
    r = session.get(PHOTON_URL, params=params, timeout=(2.5, 5))
    r.raise_for_status()
    out = []
    for f in r.json().get("features", []):
        p = f.get("properties", {})
        lon_, lat_ = f["geometry"]["coordinates"][:2]
        name = p.get("name") or " ".join(x for x in (p.get("street"), p.get("housenumber")) if x) or p.get("city") or ""
        if not name:
            continue
        kind = "track" if osm_tag else _kind_osm(p.get("osm_key", ""), p.get("osm_value", ""))
        if p.get("osm_value") == "raceway":
            kind = "track"
        if p.get("housenumber"):
            kind = "address"
        parts = [p.get("street") if p.get("street") != name else None, p.get("city") or p.get("county"),
                 p.get("state"), p.get("country")]
        ext = p.get("extent")  # [minLon, maxLat, maxLon, minLat]
        bbox = [ext[0], ext[3], ext[2], ext[1]] if ext and len(ext) == 4 else None
        out.append(Result(name, ", ".join(x for x in parts if x and x != name), lat_, lon_, kind, "photon", bbox))
    return out


def _photon_raceway(q: str, lat, lon, limit: int) -> list[Result]:
    out = _photon(q, lat, lon, limit, osm_tag="highway:raceway")
    for r in out:
        r.source = "photon-raceway"
    return out


MAPBOX_KIND = {"street": "road", "place": "place", "locality": "place", "neighborhood": "place", "district": "region",
               "region": "region", "country": "region", "postcode": "region", "address": "address", "poi": "poi"}


def _mapbox(q: str, lat, lon, limit: int) -> list[Result]:
    tk = mapbox_token()
    if not tk:
        return []
    params = {"q": q, "limit": min(limit, 10), "autocomplete": "true", "access_token": tk}
    if lat is not None and lon is not None:
        params["proximity"] = f"{lon:.4f},{lat:.4f}"
    r = session.get(MAPBOX_URL, params=params, timeout=(2.5, 5))
    if r.status_code in (401, 403, 429):
        return []
    r.raise_for_status()
    out = []
    for f in r.json().get("features", []):
        p = f.get("properties", {})
        lon_, lat_ = f["geometry"]["coordinates"][:2]
        ft = p.get("feature_type", "")
        ctx = p.get("context", {})
        parts = [ctx.get(k, {}).get("name") for k in ("place", "region", "country")]
        name = p.get("name") or p.get("full_address") or ""
        bbox = p.get("bbox")
        out.append(Result(name, ", ".join(x for x in parts if x and x != name), lat_, lon_,
                          MAPBOX_KIND.get(ft, "poi"), "mapbox", list(bbox) if bbox else None))
    return out


def _nominatim(q: str, lat, lon, limit: int) -> list[Result]:
    with _nom_lock:  # usage policy: <= 1 request/s
        wait = 1.0 - (time.monotonic() - _nom_last[0])
        if wait > 0:
            time.sleep(wait)
        _nom_last[0] = time.monotonic()
        params = {"q": q, "format": "jsonv2", "limit": limit, "addressdetails": 1}
        if lat is not None and lon is not None:
            params["viewbox"] = f"{lon - 1},{lat + 1},{lon + 1},{lat - 1}"  # bias, not bounded
        r = session.get(NOMINATIM_URL, params=params, timeout=8)
    r.raise_for_status()
    out = []
    for it in r.json():
        a = it.get("address", {})
        name = it.get("name") or it.get("display_name", "").split(",")[0]
        bb = it.get("boundingbox")
        kind = _kind_osm(it.get("category", ""), it.get("type", ""))
        label = ", ".join(x for x in it.get("display_name", "").split(", ")[1:4])
        out.append(Result(name, label, float(it["lat"]), float(it["lon"]), kind, "nominatim",
                          [float(bb[2]), float(bb[0]), float(bb[3]), float(bb[1])] if bb else None))
        _ = a
    return out


def _variants(q: str) -> list[str]:
    """Extra spellings tried when the raw query finds little (abbreviations expanded etc.)."""
    n = norm(q)
    out = []
    if n and n != q.lower().strip():
        out.append(n)
    return out


# ------------------------------------------------------------------ main entry

def search(q: str, lat: float | None = None, lon: float | None = None, limit: int = 8, deep: bool = False) -> list[dict]:
    q = q.strip()
    if not q:
        return []
    c = parse_coords(q)
    if c:
        return [Result(f"{c[0]:.6f}, {c[1]:.6f}", "Coordinates", c[0], c[1], "coords", "input", score=1.0).to_json()]

    key = (norm(q), None if lat is None else round(lat, 1), None if lon is None else round(lon, 1), deep, limit)
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_TTL:
            return hit[1]

    n = max(limit, 8)
    jobs = [_pool.submit(_guarded, "photon", _photon, q, lat, lon, n),
            _pool.submit(_guarded, "mapbox", _mapbox, q, lat, lon, n),
            # race circuits are what TrackForge users look for most: ask for them explicitly
            _pool.submit(_guarded, "photon", _photon_raceway, q, lat, lon, 4)]
    if deep:
        jobs.append(_pool.submit(_guarded, "nominatim", _nominatim, q, lat, lon, n))
    results: list[Result] = []
    for f in jobs:
        try:
            results.extend(f.result(timeout=9))
        except Exception:
            continue  # one provider failing never breaks search
    if len(results) < 3:
        for v in _variants(q):  # e.g. "mt washington rd" -> "mount washington road"
            results.extend(_guarded("photon", _photon, v, lat, lon, n))
    if not results and not deep:
        # nothing at all: try Nominatim once even for suggestions
        results = _guarded("nominatim", _nominatim, q, lat, lon, limit)

    ranked = rank(q, results, lat, lon)[:limit]
    out = [r.to_json() for r in ranked]
    with _cache_lock:
        if len(_cache) > 500:
            _cache.clear()
        _cache[key] = (now, out)
    return out


def rank(q: str, results: list[Result], lat=None, lon=None) -> list[Result]:
    merged: list[Result] = []
    for r in results:
        r.sources = [r.source]
        twin = None
        for m in merged:
            radius = {"place": 1.5, "region": 5.0, "road": 20.0, "track": 3.0}.get(r.kind, 0.4)
            close = _haversine_km(r.lat, r.lon, m.lat, m.lon) < radius
            if close and (norm(r.name) == norm(m.name) or similarity(r.name, m.name) > 0.85):
                twin = m
                break
        if twin:
            twin.sources.append(r.source)
            twin.bbox = twin.bbox or r.bbox
            twin.label = twin.label or r.label
        else:
            merged.append(r)
    kept = []
    for r in merged:
        sim = max(similarity(q, r.name), 0.9 * similarity(q, f"{r.name} {r.label}"))
        raceway_only = r.kind == "track" and set(r.sources) == {"photon-raceway"}
        if sim < (0.7 if raceway_only else 0.45):
            continue  # loose matches from a provider's fallback, drop them
        prox = 0.0
        if lat is not None and lon is not None:
            d = _haversine_km(lat, lon, r.lat, r.lon)
            prox = max(0.0, 1.0 - math.log10(1 + d) / 4)  # 1 at 0 km, ~0.25 at 1000 km
        agree = min(1.0, (len(set(r.sources)) - 1) * 0.5)
        r.score = 0.58 * sim + 0.17 * KIND_WEIGHT.get(r.kind, 0.5) + 0.15 * prox + 0.10 * agree
        if r.kind == "track" and sim >= 0.75:
            r.score += 0.12  # circuits are what TrackForge users usually want
        kept.append(r)
    kept.sort(key=lambda r: -r.score)
    return kept or sorted(merged, key=lambda r: -r.score)[:3]
