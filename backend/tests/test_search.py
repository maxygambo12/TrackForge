"""Offline tests for search parsing and ranking (providers are not called)."""
import pytest

from app.services import search as S


@pytest.mark.parametrize("q,expected", [
    ("43.7384, 7.4246", (43.7384, 7.4246)),
    ("43.7384 7.4246", (43.7384, 7.4246)),
    ("(-33.86, 151.21)", (-33.86, 151.21)),
    ("151.21, -33.86", (-33.86, 151.21)),  # lon,lat detected when lon > 90
    ("43°44'18\"N 7°25'25\"E", (43.738333, 7.423611)),
    ("33°51′S 151°12′E", (-33.85, 151.2)),
    ("https://www.google.com/maps/@43.7384,7.4246,15z", (43.7384, 7.4246)),
    ("https://www.google.com/maps/place/X/@50.33,6.94,14z/data=!3d50.3356!4d6.9475", (50.33, 6.94)),
    ("https://www.openstreetmap.org/#map=15/43.7384/7.4246", (43.7384, 7.4246)),
    ("https://maps.apple.com/?ll=37.33,-122.03&q=Cupertino", (37.33, -122.03)),
])
def test_parse_coords(q, expected):
    got = S.parse_coords(q)
    assert got is not None
    assert abs(got[0] - expected[0]) < 1e-4 and abs(got[1] - expected[1]) < 1e-4


@pytest.mark.parametrize("q", ["monaco", "col de turini", "route 66", "a1", "12 main st"])
def test_text_is_not_coords(q):
    assert S.parse_coords(q) is None


def test_similarity_typos_accents_abbrev():
    assert S.similarity("col de turni", "Col de Turini") > 0.85
    assert S.similarity("nurburgring nordschliefe", "Nürburgring Nordschleife") > 0.9
    assert S.similarity("mulholand dr", "Mulholland Drive") > 0.85
    assert S.similarity("route napolon", "Route Napoléon") > 0.9
    assert S.similarity("nurbur", "Nürburgring") > 0.85  # prefix while typing
    # filler words don't create false matches
    assert S.similarity("col de turni", "Circuit de l'Anneau du Rhin") < 0.6


def _r(name, kind, lat=0.0, lon=0.0, source="photon", label=""):
    return S.Result(name, label, lat, lon, kind, source)


def test_rank_merges_duplicates_and_prefers_best_match():
    res = [
        _r("Col de Turini", "road", 43.977, 7.391, "mapbox"),
        _r("Col De Turini", "road", 43.99, 7.40, "photon"),  # same road, other segment
        _r("Türnicher Straße", "road", 50.9, 6.9, "mapbox"),
    ]
    out = S.rank("col de turni", res, 43.74, 7.42)
    assert out[0].name.lower() == "col de turini"
    assert len([r for r in out if r.name.lower() == "col de turini"]) == 1
    assert set(out[0].sources) == {"mapbox", "photon"}


def test_rank_drops_unrelated_raceways_but_boosts_matching_ones():
    res = [
        _r("Monza", "place", 45.58, 9.27),
        _r("Autodromo Nazionale di Monza", "track", 45.62, 9.28, "photon-raceway"),
        _r("Circuit de l'Anneau du Rhin", "track", 47.9, 7.4, "photon-raceway"),
    ]
    out = S.rank("monza", res)
    names = [r.name for r in out]
    assert "Circuit de l'Anneau du Rhin" not in names
    assert names[0] == "Autodromo Nazionale di Monza"


def test_search_returns_coords_without_network(monkeypatch):
    monkeypatch.setattr(S, "_photon", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network")))
    out = S.search("43.7384, 7.4246")
    assert out[0]["kind"] == "coords"


def test_provider_failure_is_isolated(monkeypatch):
    S._cache.clear()
    S._down_until.clear()

    def boom(*a, **k):
        raise TimeoutError("down")

    monkeypatch.setattr(S, "_photon", boom)
    monkeypatch.setattr(S, "_photon_raceway", boom)
    monkeypatch.setattr(S, "_nominatim", boom)
    monkeypatch.setattr(S, "_mapbox", lambda q, lat, lon, n: [_r("Stelvio Pass", "road", 46.53, 10.45, "mapbox")])
    out = S.search("stelvio pas", limit=5)
    assert out and out[0]["name"] == "Stelvio Pass"
    assert S._down_until.get("photon", 0) > 0  # breaker tripped
