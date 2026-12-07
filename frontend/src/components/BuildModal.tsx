import { useBuild, STEP_ORDER } from "../lib/builds";
import { useStore } from "../lib/store";
import { Icon } from "./Icon";
import { lengthParts, useUnits } from "../lib/units";

function StepRow({ k }: { k: string }) {
  const st = useBuild((s) => s.steps[k]);
  return (
    <li className={`bstep ${st.state}`}>
      <span className="bstep-icon">
        {st.state === "done" && <Icon name="check" size={13} />}
        {st.state === "running" && <span className="spinner" />}
        {st.state === "error" && <Icon name="x" size={13} />}
        {st.state === "skipped" && <span className="dash">–</span>}
      </span>
      <div className="bstep-main">
        <div className="bstep-head">
          <span>{st.label}</span>
          {st.state === "running" && <span className="pct">{Math.round(st.progress * 100)}%</span>}
        </div>
        {st.state === "running" && (
          <div className="bar"><div style={{ width: `${Math.max(3, st.progress * 100)}%` }} /></div>
        )}
        {st.message && st.state !== "pending" && <div className="bstep-msg">{st.message}</div>}
      </div>
    </li>
  );
}

export default function BuildModal() {
  const units = useUnits((u) => u.units);
  const b = useBuild();
  const setTab = useStore((s) => s.setTab);
  if (!b.open) return null;
  const running = b.status === "running" || b.status === "queued";
  const stats = b.result?.stats as Record<string, number> | undefined;

  return (
    <div className="modal-backdrop">
      <div className="modal build-modal" role="dialog" aria-label="Build progress">
        <header>
          <h2>{b.previewOnly ? "Generating 3D preview" : "Building"} · {b.name}</h2>
          <button className="icon-btn ghost" onClick={b.close} disabled={running} aria-label="Close" title={running ? "Build in progress" : "Close"}>
            <Icon name="x" />
          </button>
        </header>
        <ol className="bsteps">
          {STEP_ORDER.map((k) => <StepRow key={k} k={k} />)}
        </ol>

        {b.status === "error" && <div className="banner error"><Icon name="info" /> {b.error}</div>}
        {b.status === "cancelled" && <div className="banner">Build cancelled.</div>}
        {b.status === "done" && (b.result?.warnings?.length ?? 0) > 0 && (
          <div className="banner warn">
            {b.result!.warnings!.map((w, i) => <div key={i}>{w}</div>)}
          </div>
        )}
        {b.status === "done" && stats && (
          <div className="bstats">
            <span><b>{lengthParts(stats.road_length_m ?? 0, units)[0]}</b> {lengthParts(0, units)[1]} road</span>
            <span><b>{(stats.triangles ?? 0).toLocaleString()}</b> triangles</span>
            {stats.buildings ? <span><b>{stats.buildings}</b> buildings</span> : null}
            {stats.trees ? <span><b>{stats.trees}</b> trees</span> : null}
            {stats.kn5_bytes ? <span><b>{(stats.kn5_bytes / 1e6).toFixed(1)}</b> MB KN5</span> : null}
            <span><b>{stats.seconds}</b> s</span>
          </div>
        )}
        {b.installedPath && <div className="banner ok"><Icon name="check" /> Installed to {b.installedPath}</div>}

        <footer className="build-actions">
          {running && <button className="btn" onClick={b.cancel}>Cancel</button>}
          {b.status === "done" && b.trackId && (
            <>
              <button className="btn" onClick={() => b.openViewer(b.trackId!, b.name)}><Icon name="area" /> 3D preview</button>
              {!b.previewOnly && (
                <>
                  <a className="btn" href={`/api/maps/${b.trackId}/zip`} download><Icon name="folder" /> Download .zip</a>
                  <button className="btn primary" disabled={b.installing} onClick={() => b.install(b.trackId!)}>
                    {b.installing ? <span className="spinner" /> : <Icon name="check" />} Install to Assetto Corsa
                  </button>
                </>
              )}
              {b.previewOnly && (
                <button className="btn primary" onClick={() => b.start({ previewOnly: false })}>Build it</button>
              )}
            </>
          )}
          {!running && b.status !== "done" && (
            <button className="btn" onClick={() => { b.close(); setTab("maps"); }}>My maps</button>
          )}
        </footer>
      </div>
    </div>
  );
}
