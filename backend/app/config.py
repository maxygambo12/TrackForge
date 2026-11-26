"""Runtime configuration, loaded from the repo-root .env file."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = Path(os.getenv("TRACKFORGE_DATA_DIR", ROOT_DIR / "data"))
CACHE_DIR = DATA_DIR / "cache"
BUILDS_DIR = DATA_DIR / "builds"

AC_INSTALL_PATH = Path(
    os.getenv(
        "AC_INSTALL_PATH",
        r"C:\Program Files (x86)\Steam\steamapps\common\assettocorsa",
    )
)

# Public endpoints (free, no key). Both have fair-use policies: we cache aggressively.
OVERPASS_URL = os.getenv("OVERPASS_URL", "https://overpass-api.de/api/interpreter")
NOMINATIM_URL = os.getenv("NOMINATIM_URL", "https://nominatim.openstreetmap.org/search")
USER_AGENT = "TrackForge/0.1 (local track generator)"

for d in (CACHE_DIR, BUILDS_DIR):
    d.mkdir(parents=True, exist_ok=True)
