import { useState, type FormEvent } from "react";
import { api, type GeocodeResult } from "../lib/api";
import { parseLatLon } from "../lib/geo";
import { getMap } from "../lib/mapRef";
import { useStore } from "../lib/store";
import { HAS_MAPBOX } from "./MapView";
import { Icon } from "./Icon";

export default function MapControls() {
  const basemap = useStore((s) => s.basemap);
  const mapboxFailed = useStore((s) => s.mapboxFailed);
  const mbOk = HAS_MAPBOX && !mapboxFailed;
  const setBasemap = useStore((s) => s.setBasemap);
  const showToast = useStore((s) => s.showToast);
  const [q, setQ] = useState("");
  const [results, setResults] = useState<GeocodeResult[] | null>(null);
  const [busy, setBusy] = useState(false);

  const go = (r: GeocodeResult) => {
    const map = getMap();
    setResults(null);
    setQ(r.name.split(",")[0]);
    if (!map) return;
    // Use the bbox for small features; huge admin areas just get a sensible zoom.
    if (r.bbox && r.bbox[2] - r.bbox[0] < 0.5) {
      map.fitBounds([[r.bbox[0], r.bbox[1]], [r.bbox[2], r.bbox[3]]], { padding: 80, maxZoom: 17, duration: 1200 });
    } else {
      map.flyTo({ center: [r.lon, r.lat], zoom: 14, duration: 1200 });
    }
  };

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    const text = q.trim();
    if (!text) return;
    const ll = parseLatLon(text);
    if (ll) {
      setResults(null);
      getMap()?.flyTo({ center: ll, zoom: 16, duration: 1200 });
      return;
    }
    setBusy(true);
    try {
      const r = await api.geocode(text);
      if (r.length === 0) showToast(`No results for "${text}"`);
      else if (r.length === 1) go(r[0]);
      else setResults(r);
    } catch (err) {
      showToast((err as Error).message, "error");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="map-controls">
      <form className="search" onSubmit={submit}>
        <Icon name="search" />
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Search a place, road, or lat, lon"
          spellCheck={false}
        />
        {busy && <span className="spinner" />}
        {q && !busy && (
          <button type="button" className="icon-btn ghost" onClick={() => { setQ(""); setResults(null); }} aria-label="Clear search">
            <Icon name="x" />
          </button>
        )}
      </form>
      {results && (
        <ul className="search-results">
          {results.map((r, i) => (
            <li key={i}>
              <button onClick={() => go(r)}>
                <span className="r-main">{r.name.split(",")[0]}</span>
                <span className="r-sub">{r.name.split(",").slice(1).join(",").trim()}</span>
              </button>
            </li>
          ))}
        </ul>
      )}

      <div className="map-tools">
        <div className="seg small" role="tablist" aria-label="Basemap">
          <button
            className={mbOk && basemap === "satellite" ? "on" : ""}
            onClick={() => setBasemap("satellite")}
            disabled={!mbOk}
            title={mbOk ? "Satellite imagery" : HAS_MAPBOX ? "Mapbox refused tiles for this token" : "Add MAPBOX_TOKEN to .env to enable satellite imagery"}
          >
            Satellite
          </button>
          <button className={basemap === "streets" || !mbOk ? "on" : ""} onClick={() => setBasemap("streets")}>
            Streets
          </button>
        </div>
        <div className="zoom">
          <button className="icon-btn" onClick={() => getMap()?.zoomIn()} aria-label="Zoom in"><Icon name="plus" /></button>
          <button className="icon-btn" onClick={() => getMap()?.zoomOut()} aria-label="Zoom out"><Icon name="minus" /></button>
        </div>
      </div>
    </div>
  );
}
