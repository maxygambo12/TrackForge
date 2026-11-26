import { getMap } from "../lib/mapRef";
import { useStore } from "../lib/store";
import { HAS_MAPBOX } from "./MapView";
import { Icon } from "./Icon";
import SearchBox from "./SearchBox";

export default function MapControls() {
  const basemap = useStore((s) => s.basemap);
  const mapboxFailed = useStore((s) => s.mapboxFailed);
  const satFailed = useStore((s) => s.satFailed);
  const mbOk = HAS_MAPBOX && !mapboxFailed;
  const satOk = mbOk && !satFailed;
  const setBasemap = useStore((s) => s.setBasemap);
  return (
    <div className="map-controls">
      <SearchBox />

      <div className="map-tools">
        <div className="seg small" role="tablist" aria-label="Basemap">
          <button
            className={satOk && basemap === "satellite" ? "on" : ""}
            onClick={() => setBasemap("satellite")}
            disabled={!satOk}
            title={satOk ? "Satellite imagery" : HAS_MAPBOX ? "Mapbox refused satellite tiles for this token" : "Add MAPBOX_TOKEN to .env to enable satellite imagery"}
          >
            Satellite
          </button>
          <button className={basemap === "streets" || !satOk ? "on" : ""} onClick={() => setBasemap("streets")}>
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
