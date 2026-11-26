import { getMap } from "../lib/mapRef";
import { useStore } from "../lib/store";
import { Icon } from "./Icon";
import { wpLabel } from "./MapView";

function fmtDist(m: number) {
  return m >= 1000 ? `${(m / 1000).toFixed(m >= 10000 ? 0 : 1)} km` : `${Math.round(m)} m`;
}

const PROVIDER: Record<string, string> = {
  mapbox: "Routed with Mapbox (OSM roads)",
  osrm: "Routed with OSRM (OSM roads)",
  local: "Routed offline on OSM roads",
  straight: "Straight lines (routing unavailable)",
};

/** The route points, in driving order, with street names and leg distances. */
export default function WaypointList() {
  const wps = useStore((s) => s.waypoints);
  const names = useStore((s) => s.wpNames);
  const legs = useStore((s) => s.legs);
  const hover = useStore((s) => s.hoverWp);
  const provider = useStore((s) => s.routeProvider);
  const snapping = useStore((s) => s.snapping);
  const avoid = useStore((s) => s.avoidMotorways);
  const { setHoverWp, removeWaypoint, reorderWaypoint, setAvoidMotorways } = useStore.getState();

  if (wps.length === 0) return null;
  const n = wps.length;
  const total = legs.reduce((a, b) => a + b, 0);

  return (
    <div className="wplist">
      <ol>
        {wps.map((p, i) => {
          const role = n === 1 || i === 0 ? "start" : i === n - 1 ? "end" : "via";
          const title = role === "start" ? "Start" : role === "end" ? "Finish" : `Via point ${i}`;
          return (
            <li
              key={i}
              className={`wprow ${hover === i ? "hl" : ""}`}
              onMouseEnter={() => setHoverWp(i)}
              onMouseLeave={() => setHoverWp(null)}
            >
              {i > 0 && legs[i - 1] !== undefined && (
                <div className="wpleg"><span>{fmtDist(legs[i - 1])}</span></div>
              )}
              <div className="wpmain">
                <button
                  className={`wpbadge ${role}`}
                  title="Zoom to this point"
                  onClick={() => getMap()?.flyTo({ center: p, zoom: Math.max(getMap()?.getZoom() ?? 15, 15), duration: 800 })}
                >
                  {wpLabel(i, n)}
                </button>
                <div className="wptext" onClick={() => getMap()?.flyTo({ center: p, duration: 800 })}>
                  <span className="wpname">{names[i] || title}</span>
                  <span className="wpsub mono">
                    {names[i] ? `${title} · ` : ""}
                    {p[1].toFixed(5)}, {p[0].toFixed(5)}
                  </span>
                </div>
                <div className="wpactions">
                  <button className="icon-btn ghost sm" disabled={i === 0} onClick={() => reorderWaypoint(i, i - 1)} title="Move earlier">
                    <Icon name="up" size={14} />
                  </button>
                  <button className="icon-btn ghost sm" disabled={i === n - 1} onClick={() => reorderWaypoint(i, i + 1)} title="Move later">
                    <Icon name="down" size={14} />
                  </button>
                  <button className="icon-btn ghost sm danger" onClick={() => removeWaypoint(i)} title="Remove point">
                    <Icon name="x" size={14} />
                  </button>
                </div>
              </div>
            </li>
          );
        })}
      </ol>
      <div className="wpfoot">
        <span className="hint">
          {snapping ? <span className="spinner inline" /> : null}
          {n > 1 ? `${fmtDist(total)} · ${PROVIDER[provider] ?? ""}` : "Click the map to set the finish."}
        </span>
        <label className="check inline">
          <input type="checkbox" checked={avoid} onChange={(e) => setAvoidMotorways(e.target.checked)} />
          <span className="box"><Icon name="check" size={12} /></span>
          <span>Avoid motorways</span>
        </label>
      </div>
    </div>
  );
}
