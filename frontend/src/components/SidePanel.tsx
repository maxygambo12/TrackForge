import { useMemo, type ReactNode } from "react";
import { useStore, type Options } from "../lib/store";
import { areaKm2, closedPolygon, corridor, pathLengthKm, roadsLengthKm, slugify } from "../lib/geo";
import { Icon } from "./Icon";
import { useBuild } from "../lib/builds";
import WaypointList from "./WaypointList";
import { areaParts, fmtWidth, lengthParts, useUnits } from "../lib/units";

const OPTION_LABELS: { key: keyof Options; label: string; hint: string }[] = [
  { key: "side_roads", label: "All roads in the corridor", hint: "Side streets inside the width, joined to your road" },
  { key: "buildings", label: "Buildings", hint: "Real footprints, heights and roof shapes" },
  { key: "fill_buildings", label: "Fill in missing buildings", hint: "Satellite-detected footprints where OSM has none" },
  { key: "bridges", label: "Bridges & tunnels", hint: "Decks, pillars and parapets; tunnels through hills" },
  { key: "street_furniture", label: "Traffic lights & signs", hint: "Signals, stop signs, lamps, zebra crossings" },
  { key: "auto_guardrails", label: "Guardrails at drop-offs", hint: "Where the ground falls away steeply beside a through road and the map has no barrier" },
  { key: "water", label: "Water", hint: "Lakes, ponds and rivers from OpenStreetMap as water surfaces" },
  { key: "lidar_terrain", label: "LiDAR ground", hint: "1 m laser-measured terrain and road heights where a country publishes it (US, NL, England, France, ...)" },
  { key: "real_3d", label: "Real 3D (LiDAR / canopy map)", hint: "Measured buildings and trees: LiDAR where published, global canopy heights elsewhere" },
  { key: "trees", label: "Trees", hint: "Real treetops where measured; forests and parks otherwise" },
  { key: "satellite", label: "Satellite ground texture", hint: "Draped over the terrain" },
  { key: "walls", label: "Guardrails / walls", hint: "Where OpenStreetMap maps barriers" },
];

function Step({ n, title, children }: { n: string; title: string; children: ReactNode }) {
  return (
    <section className="step">
      <header>
        <span className="step-n">{n}</span>
        <h3>{title}</h3>
      </header>
      <div className="step-body">{children}</div>
    </section>
  );
}

export default function SidePanel() {
  const units = useUnits((u) => u.units);
  const toggleUnits = useUnits((u) => u.toggle);
  const s = useStore();
  const startBuild = useBuild((b) => b.start);
  const road = s.mode === "road";

  const stats = useMemo(() => {
    if (road) {
      const c = corridor(s.path, s.widthM);
      return { lengthKm: pathLengthKm(s.path), areaKm2: areaKm2(c) };
    }
    const poly = s.areaClosed ? closedPolygon(s.areaPoints) : null;
    return { lengthKm: roadsLengthKm(s.areaRoads), areaKm2: areaKm2(poly) };
  }, [road, s.path, s.widthM, s.areaClosed, s.areaPoints, s.areaRoads]);

  const hasSelection = road ? s.path.length >= 2 : s.areaClosed && (s.areaRoads?.features.length ?? 0) > 0;
  const slug = slugify(s.name);
  const canBuild = hasSelection && slug.length > 0 && !s.snapping && !s.areaLoading;
  const tooBig = stats.areaKm2 > 60;

  const hint = road
    ? s.waypoints.length === 0
      ? "Click the map to set a start point, then click again for the finish. The route follows streets automatically."
      : s.waypoints.length === 1
        ? "Now click where the road should end."
        : "Click to add a stop between start and finish (or click right on the route). Drag points to adjust, right-click to remove. Drag E to move the finish."
    : s.areaClosed
      ? s.areaLoading
        ? "Loading roads inside the area…"
        : `${s.areaRoads?.features.length ?? 0} road segments included.`
      : s.areaPoints.length < 3
        ? "Click to place polygon corners."
        : "Click the first point or double-click to close the area.";

  return (
    <aside className="panel">
      <div className="panel-scroll">
        <Step n="01" title="Draw it">
          <div className="seg" role="tablist">
            <button className={road ? "on" : ""} onClick={() => s.setMode("road")}>
              <Icon name="road" /> Road
            </button>
            <button className={!road ? "on" : ""} onClick={() => s.setMode("area")}>
              <Icon name="area" /> Area
            </button>
          </div>
          <p className="hint">
            {(s.snapping || s.areaLoading) && <span className="spinner inline" />}
            {hint}
          </p>
          <div className="btn-row">
            <button className="btn" onClick={s.undo} disabled={road ? !s.canUndo : s.areaPoints.length === 0}>
              <Icon name="undo" /> Undo
            </button>
            {road && (
              <button className="btn" onClick={s.reverse} disabled={s.waypoints.length < 2}>
                <Icon name="swap" /> Reverse
              </button>
            )}
            <button className="btn" onClick={s.clear} disabled={road ? s.waypoints.length === 0 : s.areaPoints.length === 0}>
              <Icon name="trash" /> Clear
            </button>
          </div>
          {road && <WaypointList />}
          {road && (
            <div className="slider">
              <div className="slider-head">
                <label htmlFor="width">Width each side of the road</label>
                <span className="value">{fmtWidth(s.widthM, units)}</span>
              </div>
              <input
                id="width"
                type="range"
                min={50}
                max={1000}
                step={10}
                value={s.widthM}
                onChange={(e) => s.setWidth(Number(e.target.value))}
              />
              <div className="slider-scale"><span>50 m</span><span>1000 m</span></div>
            </div>
          )}
        </Step>

        <Step n="02" title="Name it">
          <input
            className="text"
            value={s.name}
            onChange={(e) => s.setName(e.target.value)}
            placeholder="e.g. Col de Turini"
            maxLength={60}
          />
          <p className="hint mono">{slug ? `content/tracks/${slug}` : "Folder id is generated from the name"}</p>
        </Step>

        <Step n="03" title="Options">
          <div className="checks">
            {OPTION_LABELS.map((o) => (
              <label key={o.key} className="check">
                <input type="checkbox" checked={s.options[o.key]} onChange={(e) => s.setOption(o.key, e.target.checked)} />
                <span className="box"><Icon name="check" size={12} /></span>
                <span className="check-text">
                  <span>{o.label}</span>
                  <small>{o.hint}</small>
                </span>
              </label>
            ))}
          </div>
        </Step>

        <Step n="04" title="Play it in">
          <div className="games">
            <button className="game on" aria-pressed="true">
              <span className="game-badge">AC</span>
              <span className="game-name">Assetto Corsa</span>
              <span className="game-tick"><Icon name="check" size={12} /></span>
            </button>
            <button className="game" disabled>
              <span className="game-badge muted">BNG</span>
              <span className="game-name">BeamNG.drive</span>
              <span className="tag">coming later</span>
            </button>
          </div>
          <p className="hint">
            <Icon name="info" size={13} />
            <span>
              Requires <strong>Custom Shaders Patch (CSP)</strong> for grass, lighting and extended track features.
            </span>
          </p>
        </Step>
      </div>

      <footer className="panel-foot">
        <div className="stats" onClick={toggleUnits} title="Click to switch between kilometres and miles" role="button">
          <div>
            <span className="stat-v">{stats.areaKm2 ? areaParts(stats.areaKm2, units)[0] : "–"}</span>
            <span className="stat-l">{areaParts(0, units)[1]} area</span>
          </div>
          <div>
            <span className="stat-v">{stats.lengthKm ? lengthParts(stats.lengthKm * 1000, units)[0] : "–"}</span>
            <span className="stat-l">{lengthParts(0, units)[1]} of road</span>
          </div>
        </div>
        <button
          className="btn"
          disabled={!canBuild}
          title={!hasSelection ? "Draw a road or area first" : !slug ? "Give your track a name" : "Generate the mesh and inspect it in 3D"}
          onClick={() => void startBuild({ previewOnly: true })}
        >
          Preview
        </button>
        <button
          className="btn primary build"
          disabled={!canBuild}
          title={!hasSelection ? "Draw a road or area first" : !slug ? "Give your track a name" : ""}
          onClick={() => void startBuild({ previewOnly: false })}
        >
          Build it
        </button>
      </footer>
      {tooBig && <div className="warn">Large selection: builds may be slow and the KN5 will be heavy.</div>}
    </aside>
  );
}
