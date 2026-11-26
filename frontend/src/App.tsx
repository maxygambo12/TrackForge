import { useEffect } from "react";
import TopBar from "./components/TopBar";
import MapView from "./components/MapView";
import MapControls from "./components/MapControls";
import SidePanel from "./components/SidePanel";
import MyMaps from "./components/MyMaps";
import HelpModal from "./components/HelpModal";
import { useStore } from "./lib/store";
import { api } from "./lib/api";

export default function App() {
  const tab = useStore((s) => s.tab);
  const helpOpen = useStore((s) => s.helpOpen);
  const toast = useStore((s) => s.toast);
  const showToast = useStore((s) => s.showToast);

  useEffect(() => {
    api.health().catch(() => showToast("Backend not reachable on port 8000. Is it running?", "error"));
  }, [showToast]);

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
    </div>
  );
}
