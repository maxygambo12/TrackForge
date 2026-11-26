"""Nominatim geocoding with a small in-memory cache and 1 req/s throttle."""
from __future__ import annotations

import threading
import time
from functools import lru_cache

from ..config import NOMINATIM_URL
from .http import session

_lock = threading.Lock()
_last_call = 0.0


def _throttle():
    global _last_call
    wait = 1.0 - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


@lru_cache(maxsize=256)
def reverse(lat: float, lon: float) -> dict:
    """Country / city for ui_track.json. Never raises."""
    try:
        with _lock:
            _throttle()
            r = session.get(
                NOMINATIM_URL.replace("/search", "/reverse"),
                params={"lat": round(lat, 4), "lon": round(lon, 4), "format": "jsonv2", "zoom": 12},
                timeout=15,
            )
        r.raise_for_status()
        a = r.json().get("address", {})
        return {"country": a.get("country", ""),
                "city": a.get("city") or a.get("town") or a.get("village") or a.get("county", "")}
    except Exception:
        return {"country": "", "city": ""}


@lru_cache(maxsize=256)
def search(query: str, limit: int = 6) -> list[dict]:
    with _lock:  # Nominatim usage policy: max 1 request per second
        _throttle()
        r = session.get(
            NOMINATIM_URL,
            params={"q": query, "format": "jsonv2", "limit": limit, "addressdetails": 1},
            timeout=15,
        )
    r.raise_for_status()
    out = []
    for item in r.json():
        bbox = item.get("boundingbox")  # [south, north, west, east] as strings
        out.append(
            {
                "name": item.get("display_name", ""),
                "lat": float(item["lat"]),
                "lon": float(item["lon"]),
                "type": item.get("type"),
                "bbox": [float(bbox[2]), float(bbox[0]), float(bbox[3]), float(bbox[1])] if bbox else None,
                "country": (item.get("address") or {}).get("country"),
                "city": (item.get("address") or {}).get("city")
                or (item.get("address") or {}).get("town")
                or (item.get("address") or {}).get("village"),
            }
        )
    return out
