"""Which country a point is in, and which side of the road it drives on.

One reverse-geocoding request to Photon (komoot, the same service as the search box),
cached on disk per ~10 km cell. If Photon does not answer, rough boxes around the largest
left-hand-traffic countries stand in, so the common cases still come out right.
"""
from __future__ import annotations

import json
import math

from ..config import CACHE_DIR

CACHE = CACHE_DIR / "country"
CACHE.mkdir(parents=True, exist_ok=True)

# ISO 3166-1 alpha-2 codes of the countries and territories that drive on the left
LEFT_HAND = {
    "AG", "AI", "AU", "BB", "BD", "BM", "BN", "BS", "BT", "BW", "CC", "CK", "CX", "CY", "DM", "FJ", "FK", "GB",
    "GD", "GG", "GY", "HK", "ID", "IE", "IM", "IN", "JE", "JM", "JP", "KE", "KI", "KN", "KY", "LC", "LK", "LS",
    "MO", "MS", "MT", "MU", "MV", "MW", "MY", "MZ", "NA", "NF", "NP", "NR", "NU", "NZ", "PG", "PK", "PN", "SB",
    "SC", "SG", "SH", "SR", "SZ", "TC", "TH", "TK", "TL", "TO", "TT", "TV", "TZ", "UG", "VC", "VG", "VI", "WS",
    "ZA", "ZM", "ZW",
}
# offline fallback (approximate, only used when the lookup fails): (w, s, e, n, code) around
# the biggest left-hand-traffic countries
_BOXES = [
    (-8.7, 49.8, 1.8, 60.9, "GB"), (-10.7, 51.4, -5.9, 55.4, "IE"),
    (129.5, 30.9, 142.1, 41.6, "JP"), (139.3, 41.3, 145.9, 45.6, "JP"), (122.9, 24.0, 131.4, 28.8, "JP"),
    (112.9, -43.7, 153.7, -10.6, "AU"), (166.3, -47.4, 178.6, -34.3, "NZ"), (68.1, 6.7, 97.4, 35.5, "IN"),
    (16.4, -34.9, 32.9, -22.1, "ZA"), (95.0, -11.0, 141.0, 6.1, "ID"), (99.6, 0.8, 119.3, 7.4, "MY"),
    (97.3, 5.6, 105.6, 20.5, "TH"), (60.9, 23.7, 77.8, 37.1, "PK"), (88.0, 20.6, 92.7, 26.6, "BD"),
    (79.6, 5.9, 81.9, 9.9, "LK"), (33.9, -4.7, 41.9, 5.0, "KE"),
]


def _from_photon(lon, lat):
    """Country of a point from Photon's reverse geocoder (komoot; also behind the search box)."""
    from .http import session

    r = session.get("https://photon.komoot.io/reverse", params={"lon": lon, "lat": lat, "limit": 1}, timeout=12)
    r.raise_for_status()
    feats = r.json().get("features") or []
    props = feats[0].get("properties", {}) if feats else {}
    iso = props.get("countrycode")
    return {"iso": iso.upper(), "name": props.get("country", ""), "driving_side": None} if iso else None


def country_at(lon: float, lat: float, online: bool = True) -> dict:
    """{"iso": "GB", "name": ..., "left_hand": bool, "source": "photon" | "fallback"}."""
    key = f"{math.floor(lon * 10)}_{math.floor(lat * 10)}"
    path = CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text("utf-8"))
    info = None
    if online:
        try:
            info = _from_photon(lon, lat)
        except Exception:
            info = None
    if info:
        side = info.get("driving_side")
        out = {"iso": info["iso"], "name": info["name"], "source": "photon",
               "left_hand": side == "left" if side in ("left", "right") else info["iso"] in LEFT_HAND}
        path.write_text(json.dumps(out), "utf-8")
        return out
    for w, s, e, n, code in _BOXES:  # not cached: try OSM again next time
        if w <= lon <= e and s <= lat <= n:
            return {"iso": code, "name": "", "left_hand": True, "source": "fallback"}
    return {"iso": "", "name": "", "left_hand": False, "source": "fallback"}
