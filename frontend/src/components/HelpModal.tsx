import { useStore } from "../lib/store";
import { Icon } from "./Icon";

export default function HelpModal() {
  const setHelp = useStore((s) => s.setHelp);
  return (
    <div className="modal-backdrop" onClick={() => setHelp(false)}>
      <div className="modal" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Help">
        <header>
          <h2>How TrackForge works</h2>
          <button className="icon-btn ghost" onClick={() => setHelp(false)} aria-label="Close"><Icon name="x" /></button>
        </header>
        <ol className="help-list">
          <li><strong>Find a place.</strong> Search a town, a road name, or paste coordinates like <code>43.7384, 7.4246</code>.</li>
          <li><strong>Draw it.</strong> In <em>Road</em> mode, click along a road. Points snap to OpenStreetMap centerlines and are joined along the road network. The width slider sets how much terrain is kept on each side. In <em>Area</em> mode, click polygon corners and close the shape to include every drivable road inside it.</li>
          <li><strong>Name it</strong> and choose options.</li>
          <li><strong>Build it.</strong> TrackForge fetches roads and elevation, builds the terrain and road meshes, writes a KN5, and packages an Assetto Corsa track folder you can install with one click.</li>
        </ol>
        <p className="hint">
          Data © OpenStreetMap contributors (ODbL). Elevation: AWS Terrain Tiles (Tilezen sources). Imagery © Mapbox, © Maxar
          when a token is configured.
        </p>
      </div>
    </div>
  );
}
