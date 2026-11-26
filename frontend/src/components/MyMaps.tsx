import { useEffect, useState } from "react";
import { api } from "../lib/api";
import { useStore } from "../lib/store";
import { Icon } from "./Icon";

export default function MyMaps() {
  const setTab = useStore((s) => s.setTab);
  const [items, setItems] = useState<unknown[] | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.maps().then(setItems).catch((e: Error) => setErr(e.message));
  }, []);

  return (
    <div className="mymaps">
      <div className="mymaps-card">
        <h2>My maps</h2>
        {err && <p className="error">Couldn't reach the backend: {err}</p>}
        {!err && items === null && <p className="hint"><span className="spinner inline" /> Loading…</p>}
        {items && items.length === 0 && (
          <div className="empty">
            <Icon name="folder" size={28} />
            <p>No tracks built yet.</p>
            <button className="btn primary" onClick={() => setTab("build")}>Build your first track</button>
          </div>
        )}
      </div>
    </div>
  );
}
