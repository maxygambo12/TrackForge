"""Offline tests for street routing (providers are mocked)."""
import pytest

from app.services import directions as D


def _fake(provider):
    def fn(pts, avoid):
        return {
            "path": [list(p) for p in pts],
            "snapped": [list(p) for p in pts],
            "names": [f"st{i}" for i in range(len(pts))],
            "legs": [100.0] * (len(pts) - 1),
            "provider": provider,
        }
    return fn


def _boom(pts, avoid):
    raise D.RouteError("down")


@pytest.fixture(autouse=True)
def reset():
    D._down_until.clear()


def test_falls_back_to_osrm(monkeypatch):
    monkeypatch.setattr(D, "_mapbox", _boom)
    monkeypatch.setattr(D, "_osrm", _fake("osrm"))
    r = D.route([(7.0, 43.0), (7.1, 43.1)])
    assert r["provider"] == "osrm" and r["legs"] == [100.0]


def test_all_providers_fail(monkeypatch):
    for name in ("_mapbox", "_osrm", "_local"):
        monkeypatch.setattr(D, name, _boom)
    with pytest.raises(D.RouteError, match="No route found"):
        D.route([(7.0, 43.0), (7.1, 43.1)])


def test_network_error_trips_breaker(monkeypatch):
    def net(pts, avoid):
        raise ConnectionError("offline")

    monkeypatch.setattr(D, "_mapbox", net)
    monkeypatch.setattr(D, "_osrm", _fake("osrm"))
    assert D.route([(7.0, 43.0), (7.1, 43.1)])["provider"] == "osrm"
    assert D._down_until.get("mapbox", 0) > 0


def test_many_points_are_batched_and_stitched(monkeypatch):
    calls = []

    def fake(pts, avoid):
        calls.append(len(pts))
        return _fake("mapbox")(pts, avoid)

    monkeypatch.setattr(D, "_mapbox", fake)
    pts = [(7.0 + i * 0.001, 43.0) for i in range(60)]
    r = D.route(pts)
    assert all(c <= D.MAX_POINTS_PER_REQUEST for c in calls)
    assert len(r["snapped"]) == 60 and len(r["names"]) == 60
    assert len(r["legs"]) == 59


def test_single_point():
    r = D.route([(7.0, 43.0)])
    assert r["legs"] == [] and r["snapped"] == [[7.0, 43.0]]


def test_local_router_refuses_far_points():
    with pytest.raises(D.RouteError, match="too far"):
        D._local([(7.0, 43.0), (7.5, 43.5)], False)
