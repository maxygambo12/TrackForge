"""Build the Phase 3 validation track: a flat 500 m straight, no downloads.

    python -m app.tools.make_test_track [--install]

Output: data/builds/trackforge_test_straight/track/trackforge_test_straight
"""
from __future__ import annotations

import argparse
import math
import sys

from ..config import AC_INSTALL_PATH, BUILDS_DIR
from ..pipeline.build import BuildOptions, BuildRequest, Builder
from ..pipeline.build import request_json
from ..services.installer import install_track

TRACK_ID = "trackforge_test_straight"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--install", action="store_true", help="copy into the Assetto Corsa content/tracks folder")
    ap.add_argument("--walls", action="store_true")
    a = ap.parse_args(argv)

    lat0, lon0 = 45.0, 9.0
    dlon = 500.0 / (111_320 * math.cos(math.radians(lat0)))
    req = BuildRequest(
        name="TrackForge Test Straight",
        track_id=TRACK_ID,
        mode="road",
        path=[[lon0 - dlon / 2, lat0], [lon0 + dlon / 2, lat0]],
        width_m=60,
        options=BuildOptions(buildings=False, trees=False, satellite=False, walls=a.walls),
    )

    def progress(step, frac, msg):
        print(f"[{step:9s}] {frac * 100:5.1f}%  {msg}", flush=True)

    out = BUILDS_DIR / TRACK_ID
    res = Builder(req, out, progress, offline=True).run()
    # register in "My maps" without importing the job worker
    import json, time
    (out / "build.json").write_text(json.dumps({
        "id": TRACK_ID, "name": req.name, "request": request_json(req), "status": "built",
        "stats": res["stats"], "warnings": [], "created": time.time(), "updated": time.time(),
    }, indent=2, default=str))
    print("stats:", res["stats"])
    print("track folder:", res["track_dir"])
    if a.install:
        dest = install_track(out / "track" / TRACK_ID, TRACK_ID, AC_INSTALL_PATH)
        print("installed to", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
