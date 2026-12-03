"""Download everything a track needs ahead of time (e.g. overnight), so the real build is fast.

    python -m app.tools.prefetch <track_id>        (run from backend/)

Runs the build in preview mode, which fetches roads, map features, elevation, LiDAR ground
and point clouds, height grids, the canopy map and satellite imagery into the caches. Every
download is cached as it arrives, so if it is interrupted just run it again: it carries on
where it stopped. Safe to leave running unattended.
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.config import BUILDS_DIR  # noqa: E402
from app.pipeline.build import BuildRequest, Builder  # noqa: E402
from app.services.jobs import load_meta  # noqa: E402


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    tid = argv[0]
    req = BuildRequest.from_dict(load_meta(tid)["request"])
    t0 = time.time()
    last = {"msg": None, "t": 0.0}

    def progress(step, frac, msg=""):
        now = time.time()
        if msg != last["msg"] or now - last["t"] > 30:  # each new message, else every 30 s
            print(f"[{(now - t0) / 60:6.1f} min] {step:10s} {frac * 100:5.1f}%  {msg}", flush=True)
            last["msg"], last["t"] = msg, now

    scratch = BUILDS_DIR / f"_prefetch_{tid}"
    for attempt in range(1, 6):
        try:
            res = Builder(req, scratch, progress).run(preview_only=True)
            break
        except KeyboardInterrupt:
            raise
        except Exception as ex:  # a flaky server: everything so far is cached, go again
            print(f"attempt {attempt} stopped: {ex}; retrying in 60 s", flush=True)
            time.sleep(60)
    else:
        print("gave up after 5 attempts; run again later to continue")
        return 1
    shutil.rmtree(scratch, ignore_errors=True)
    st = res.get("stats", {})
    print(f"done in {(time.time() - t0) / 60:.1f} min.",
          "Terrain:", st.get("terrain_source", "worldwide elevation"), "| LiDAR:", st.get("lidar", "none"),
          "| trees:", st.get("trees_source", "-"))
    for w in res.get("warnings", []):
        print("warning:", w)
    print("Now build the track in TrackForge as usual; it will use the downloaded data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
