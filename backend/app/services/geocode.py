"""Nominatim geocoding with a small in-memory cache and 1 req/s throttle."""
from __future__ import annotations

import threading
import time
from functools import lru_cache

from ..config import NOMINATIM_URL
from .http import session

_lock = threading.Lock()
_last_call = 0.0


@lru_cache(maxsize=256)
def search(query: str, limit: int = 6) -> list[dict]:
    global _last_call
    with _lock:  # Nominatim usage policy: max 1 request per second
        wait = 1.0 - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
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
