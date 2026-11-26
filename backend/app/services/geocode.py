"""Nominatim reverse geocoding (country/city for ui_track.json), cached and throttled to 1 req/s.

Forward search lives in search.py."""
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
