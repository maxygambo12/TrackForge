import { useEffect } from "react";
import TopBar from "./components/TopBar";
import MapView from "./components/MapView";
import MapControls from "./components/MapControls";
import SidePanel from "./components/SidePanel";
import MyMaps from "./components/MyMaps";
import HelpModal from "./components/HelpModal";
import BuildModal from "./components/BuildModal";
import Preview3D from "./components/Preview3D";
import { useStore } from "./lib/store";
import { api } from "./lib/api";
import { useBuild } from "./lib/builds";

export default function App() {
  const tab = useStore((s) => s.tab);
  const helpOpen = useStore((s) => s.helpOpen);
  const toast = useStore((s) => s.toast);
  const showToast = useStore((s) => s.showToast);

  useEffect(() => {
    api.health().catch(() => showToast("Backend not reachable on port 8000. Is it running?", "error"));
  }, [showToast]);

  // Deep links: #maps opens My maps, #preview=<track_id> opens the 3D viewer.
  useEffect(() => {
    const apply = () => {
      const h = decodeURIComponent(window.location.hash.slice(1));
      if (h === "maps") useStore.getState().setTab("maps");
      const m = h.match(/^preview=([a-z0-9_]+)$/);
      if (m) useBuild.getState().openViewer(m[1], m[1]);
    };
    apply();
    window.addEventListener("hashchange", apply);
    return () => window.removeEventListener("hashchange", apply);
  }, []);

  return (
    <div className="app">
      <TopBar />
      <main className="stage">
        <MapView />
        {tab === "build" ? (
          <>
            <MapControls />
            <SidePanel />
          </>
        ) : (
          <MyMaps />
        )}
        {toast && <div className={`toast ${toast.kind}`}>{toast.msg}</div>}
      </main>
      {helpOpen && <HelpModal />}
      <BuildModal />
      <Preview3D />
    </div>
  );
}
