"""Background build jobs: one worker thread, progress events for SSE, build.json persistence."""
from __future__ import annotations

import json
import queue
import re
import threading
import time
import traceback
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ..config import AC_INSTALL_PATH, BUILDS_DIR
from ..pipeline.build import STEPS, BuildCancelled, Builder, BuildRequest, request_json
from .installer import MARKER, is_installed


def _fnv1a(s: str) -> str:
    h = 0x811C9DC5
    for byte in s.encode("utf-8"):
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def slugify(s: str) -> str:
    """Folder id from a track name. Names in non-Latin scripts (東京, Москва, ...) have no
    ASCII letters, so they get track_<hash of the name> instead of all sharing "track" (where
    each build would overwrite the last). Matches the frontend's slugify."""
    slug = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")[:48]
    if slug:
        return slug
    return f"track_{_fnv1a(s.strip())}" if s.strip() else "track"


def build_dir(track_id: str) -> Path:
    if not re.fullmatch(r"[a-z0-9_]{1,48}", track_id):
        raise ValueError("invalid track id")
    return BUILDS_DIR / track_id


@dataclass
class Job:
    id: str
    track_id: str
    request: BuildRequest
    preview_only: bool
    status: str = "queued"  # queued | running | done | error | cancelled
    steps: dict = field(default_factory=lambda: {k: {"label": l, "state": "pending", "progress": 0.0, "message": ""}
                                                    for k, l in STEPS})
    events: list = field(default_factory=list)
    created: float = field(default_factory=time.time)
    result: dict | None = None
    error: str | None = None
    cancel_flag: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def emit(self, ev: dict):
        with self.lock:
            ev["seq"] = len(self.events)
            ev["t"] = round(time.time() - self.created, 2)
            self.events.append(ev)

    def snapshot(self) -> dict:
        return {"id": self.id, "track_id": self.track_id, "status": self.status, "preview_only": self.preview_only,
                "steps": self.steps, "result": self.result, "error": self.error}


class JobManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.q: queue.Queue[Job] = queue.Queue()
        self.worker = threading.Thread(target=self._run, daemon=True, name="trackforge-builder")
        self.worker.start()

    def active_for(self, track_id: str) -> Job | None:
        for j in self.jobs.values():
            if j.track_id == track_id and j.status in ("queued", "running"):
                return j
        return None

    def submit(self, req: BuildRequest, preview_only: bool) -> Job:
        if self.active_for(req.track_id):
            raise RuntimeError(f"A build for '{req.track_id}' is already running.")
        job = Job(uuid.uuid4().hex[:12], req.track_id, req, preview_only)
        self.jobs[job.id] = job
        job.emit({"type": "status", "status": "queued"})
        self.q.put(job)
        return job

    def cancel(self, job_id: str) -> bool:
        j = self.jobs.get(job_id)
        if j and j.status in ("queued", "running"):
            j.cancel_flag = True
            return True
        return False

    # ------------------------------------------------------------------
    def _run(self):
        while True:
            job = self.q.get()
            if job.cancel_flag:
                job.status = "cancelled"
                job.emit({"type": "status", "status": "cancelled"})
                continue
            self._execute(job)

    def _execute(self, job: Job):
        out = build_dir(job.track_id)
        out.mkdir(parents=True, exist_ok=True)
        job.status = "running"
        job.emit({"type": "status", "status": "running"})
        meta = load_meta(job.track_id) or {}
        meta.update({"id": job.track_id, "name": job.request.name, "request": request_json(job.request),
                     "status": "building", "updated": time.time()})
        meta.setdefault("created", time.time())
        save_meta(job.track_id, meta)
        current = {"step": None}

        def progress(step, frac, msg):
            st = job.steps[step]
            if current["step"] != step:
                if current["step"]:
                    prev = job.steps[current["step"]]
                    prev["state"], prev["progress"] = "done", 1.0
                    job.emit({"type": "step", "step": current["step"], **prev})
                current["step"] = step
            st["state"] = "running"
            st["progress"] = frac
            if msg:
                st["message"] = msg
            job.emit({"type": "step", "step": step, **st})

        try:
            res = Builder(job.request, out, progress, cancelled=lambda: job.cancel_flag).run(job.preview_only)
            for k, st in job.steps.items():
                if job.preview_only and k in ("kn5", "package"):
                    st["state"] = "skipped"
                elif st["state"] in ("running", "pending"):
                    st["state"], st["progress"] = "done", 1.0
            job.result = res
            job.status = "done"
            meta.update({"status": "preview" if job.preview_only and meta.get("status") != "built" else "built",
                         "stats": res["stats"], "warnings": res.get("warnings", []), "error": None,
                         "updated": time.time()})
            if job.preview_only and (out / "track" / job.track_id / MARKER).exists():
                meta["status"] = "built"  # an older full build is still there
            save_meta(job.track_id, meta)
            job.emit({"type": "done", "result": res, "steps": job.steps})
        except BuildCancelled:
            job.status = "cancelled"
            meta.update({"status": "cancelled", "updated": time.time()})
            save_meta(job.track_id, meta)
            job.emit({"type": "status", "status": "cancelled"})
        except Exception as ex:
            traceback.print_exc()
            job.status = "error"
            job.error = str(ex) or type(ex).__name__
            if current["step"]:
                job.steps[current["step"]]["state"] = "error"
            meta.update({"status": "error", "error": job.error, "updated": time.time()})
            save_meta(job.track_id, meta)
            job.emit({"type": "error", "error": job.error, "steps": job.steps})


def load_meta(track_id: str) -> dict | None:
    p = build_dir(track_id) / "build.json"
    if p.exists():
        try:
            return json.loads(p.read_text("utf-8"))
        except json.JSONDecodeError:
            return None
    return None


def save_meta(track_id: str, meta: dict):
    p = build_dir(track_id) / "build.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, default=str), "utf-8")
    tmp.replace(p)


def list_maps() -> list[dict]:
    out = []
    for d in BUILDS_DIR.iterdir() if BUILDS_DIR.exists() else []:
        if not d.is_dir():
            continue
        meta = load_meta(d.name)
        if not meta:
            continue
        track = d / "track" / d.name
        meta = dict(meta)
        meta["has_track"] = (track / MARKER).exists()
        meta["has_preview3d"] = (d / "preview.glb").exists()
        meta["has_thumb"] = (track / "ui" / "preview.png").exists()
        meta["installed"] = is_installed(d.name, AC_INSTALL_PATH)
        meta["track_dir"] = str(track)
        if meta.get("status") == "building" and manager.active_for(d.name) is None:
            # nothing is building it: the server stopped or restarted mid-build (e.g. the PC
            # slept or was shut down). Don't leave it "building" forever (that also blocks Rebuild).
            note = ("The last build was interrupted (the app stopped or restarted). "
                    "Rebuild it: everything downloaded so far is kept.")
            if meta["has_track"]:
                meta["status"], meta["error"] = "built", note + " The previous build is still here."
            else:
                meta["status"], meta["error"] = "error", note
        out.append(meta)
    out.sort(key=lambda m: m.get("updated", 0), reverse=True)
    return out


manager = JobManager()
