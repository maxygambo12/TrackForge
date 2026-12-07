import { useCallback, useEffect, useState } from "react";
import { mapsApi, useBuild, type MapEntry } from "../lib/builds";
import { useStore } from "../lib/store";
import { Icon } from "./Icon";
import { fmtLength, useUnits } from "../lib/units";

const STATUS_LABEL: Record<string, string> = {
  built: "Ready",
  preview: "Preview only",
  building: "Building",
  error: "Failed",
  cancelled: "Cancelled",
};

function fmtDate(t?: number) {
  return t ? new Date(t * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "";
}

export default function MyMaps() {
  const units = useUnits((u) => u.units);
  const setTab = useStore((s) => s.setTab);
  const showToast = useStore((s) => s.showToast);
  const build = useBuild();
  const [items, setItems] = useState<MapEntry[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [nonce, setNonce] = useState(Date.now());

  const refresh = useCallback(() => {
    mapsApi
      .list()
      .then((m) => {
        setItems(m);
        setErr(null);
        setNonce(Date.now());
      })
      .catch((e: Error) => setErr(e.message));
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh, build.status, build.installedPath]);

  const act = async (id: string, fn: () => Promise<unknown>, ok?: string) => {
    setBusy(id);
    try {
      await fn();
      if (ok) showToast(ok);
    } catch (e) {
      showToast((e as Error).message, "error");
    } finally {
      setBusy(null);
      refresh();
    }
  };

  const del = (m: MapEntry) => {
    const alsoUninstall = m.installed
      ? window.confirm(`Delete "${m.name}"?\n\nOK = delete the build AND remove it from Assetto Corsa.\nCancel = keep everything.`)
      : window.confirm(`Delete "${m.name}"? This removes the build files.`);
    if (!alsoUninstall) return;
    void act(m.id, () => mapsApi.remove(m.id, m.installed), "Deleted");
  };

  const rebuild = (m: MapEntry) =>
    act(m.id, async () => {
      const r = await mapsApi.rebuild(m.id);
      build.watch(r.job_id, r.track_id, m.name, false);
    });

  return (
    <div className="mymaps">
      <div className="mymaps-card">
        <div className="mymaps-head">
          <h2>My maps</h2>
          <button className="btn" onClick={refresh}><Icon name="refresh" /> Refresh</button>
        </div>
        {err && <p className="error">Couldn't reach the backend: {err}</p>}
        {!err && items === null && <p className="hint"><span className="spinner inline" /> Loading…</p>}
        {items && items.length === 0 && (
          <div className="empty">
            <Icon name="folder" size={28} />
            <p>No tracks built yet.</p>
            <button className="btn primary" onClick={() => setTab("build")}>Build your first track</button>
          </div>
        )}
        {items && items.length > 0 && (
          <ul className="maplist">
            {items.map((m) => {
              const s = m.stats ?? {};
              return (
                <li key={m.id} className="mapitem">
                  <div className="thumb">
                    {m.has_thumb ? <img src={`/api/maps/${m.id}/thumb.png?t=${nonce}`} alt="" /> : <Icon name="road" size={28} />}
                  </div>
                  <div className="mapinfo">
                    <div className="mapname">
                      <strong>{m.name}</strong>
                      <span className={`pill ${m.status}`}>{STATUS_LABEL[m.status] ?? m.status}</span>
                      {m.installed && <span className="pill installed"><Icon name="check" size={11} /> Installed</span>}
                    </div>
                    <div className="mapmeta mono">content/tracks/{m.id}</div>
                    <div className="mapmeta">
                      {s.road_length_m ? `${fmtLength(Number(s.road_length_m), units)} · ` : ""}
                      {s.kn5_bytes ? `${(Number(s.kn5_bytes) / 1e6).toFixed(1)} MB · ` : ""}
                      {fmtDate(m.updated)}
                    </div>
                    {m.error && <div className="mapmeta error">{m.error}</div>}
                  </div>
                  <div className="mapactions">
                    {busy === m.id && <span className="spinner" />}
                    <button className="btn" disabled={!m.has_preview3d} onClick={() => build.openViewer(m.id, m.name)} title="3D preview">
                      <Icon name="area" /> 3D
                    </button>
                    <button className="btn" disabled={!m.has_track} onClick={() => act(m.id, () => mapsApi.open(m.id))} title="Open folder">
                      <Icon name="folder" />
                    </button>
                    <a className={`btn ${m.has_track ? "" : "disabled"}`} href={m.has_track ? `/api/maps/${m.id}/zip` : undefined} download title="Download .zip">
                      .zip
                    </a>
                    <button className="btn" disabled={busy === m.id || m.status === "building"} onClick={() => rebuild(m)} title="Rebuild">
                      <Icon name="refresh" />
                    </button>
                    <button
                      className="btn primary"
                      disabled={!m.has_track || busy === m.id}
                      onClick={() => act(m.id, () => build.install(m.id))}
                    >
                      {m.installed ? "Reinstall" : "Install"}
                    </button>
                    <button className="btn danger" onClick={() => del(m)} title="Delete"><Icon name="trash" /></button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );
}
