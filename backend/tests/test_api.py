"""API-level tests that don't touch the network (offline build + validation errors)."""
import time

import pytest
from fastapi.testclient import TestClient

from app import config
from app.services import jobs


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BUILDS_DIR", tmp_path)
    monkeypatch.setattr(jobs, "BUILDS_DIR", tmp_path)
    from app.main import app
    return TestClient(app)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["ok"] is True


def test_build_validation(client):
    r = client.post("/api/builds", json={"name": "x", "mode": "road", "path": [[9, 45]]})
    assert r.status_code == 400
    r = client.post("/api/builds", json={"name": "x", "mode": "boat"})
    assert r.status_code == 422
    r = client.post("/api/builds", json={"name": "x", "mode": "road", "width_m": 5, "path": [[9, 45], [9.1, 45]]})
    assert r.status_code == 422


def test_unknown_map_404(client):
    assert client.get("/api/maps/nope_nope").status_code in (404, 405)
    assert client.post("/api/maps/nope_nope/install").status_code == 404
    assert client.get("/api/maps/..%2F..%2Fetc/thumb.png").status_code in (400, 404)


def test_slugify():
    assert jobs.slugify("Col de Turini!") == "col_de_turini"
    assert jobs.slugify("Nürburg-Ring 2") == "nurburg_ring_2"
    assert jobs.slugify("") == "track"
    tokyo, moscow = jobs.slugify("東京サーキット"), jobs.slugify("Москва")
    assert tokyo.startswith("track_") and moscow.startswith("track_") and tokyo != moscow  # no collisions
    assert jobs.slugify("東京サーキット") == tokyo  # stable
    assert tokyo == "track_" + jobs._fnv1a("東京サーキット")
    with pytest.raises(ValueError):
        jobs.build_dir("../evil")


def test_offline_job_runs_end_to_end(tmp_path, monkeypatch):
    """Drive the job manager with an offline builder (no downloads)."""
    monkeypatch.setattr(jobs, "BUILDS_DIR", tmp_path)
    from app.pipeline import build as B

    orig = B.Builder.__init__

    def offline_init(self, *a, **kw):
        kw["offline"] = True
        orig(self, *a, **kw)

    monkeypatch.setattr(B.Builder, "__init__", offline_init)
    monkeypatch.setattr(jobs, "Builder", B.Builder)
    req = B.BuildRequest(name="Unit Track", track_id="unit_track", mode="road",
                         path=[[9.0, 45.0], [9.006, 45.0]], width_m=60,
                         options=B.BuildOptions(buildings=False, trees=False, satellite=False, walls=True))
    job = jobs.manager.submit(req, preview_only=False)
    deadline = time.time() + 60  # generous: the worker may be busy on a loaded machine
    while job.status not in ("done", "error") and time.time() < deadline:
        time.sleep(0.1)
    assert job.status == "done", job.error
    assert (tmp_path / "unit_track" / "track" / "unit_track" / "unit_track.kn5").exists()
    assert (tmp_path / "unit_track" / "build.json").exists()
    assert any(e["type"] == "done" for e in job.events)
    assert all(job.steps[k]["state"] == "done" for k in job.steps)


def test_a_build_interrupted_by_a_restart_is_not_stuck_building(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "BUILDS_DIR", tmp_path)
    for tid, has_track in (("fresh", False), ("rebuilt", True)):
        jobs.save_meta(tid, {"id": tid, "name": tid, "status": "building", "updated": time.time()}) \
            if (tmp_path / tid).mkdir() is None else None
        if has_track:
            t = tmp_path / tid / "track" / tid
            t.mkdir(parents=True)
            (t / jobs.MARKER).write_text("{}")
    maps = {m["id"]: m for m in jobs.list_maps()}
    assert maps["fresh"]["status"] == "error" and "interrupted" in maps["fresh"]["error"]
    assert maps["rebuilt"]["status"] == "built" and "previous build" in maps["rebuilt"]["error"]
