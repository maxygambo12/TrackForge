import { useStore } from "../lib/store";
import { Icon } from "./Icon";

export default function TopBar() {
  const tab = useStore((s) => s.tab);
  const setTab = useStore((s) => s.setTab);
  const setHelp = useStore((s) => s.setHelp);
  return (
    <header className="topbar">
      <div className="brand">
        <img src="/logo.svg" alt="" width={26} height={26} />
        <span>TrackForge</span>
      </div>
      <nav className="tabs">
        <button className={tab === "build" ? "on" : ""} onClick={() => setTab("build")}>Build</button>
        <button className={tab === "maps" ? "on" : ""} onClick={() => setTab("maps")}>My maps</button>
      </nav>
      <button className="icon-btn ghost" onClick={() => setHelp(true)} aria-label="Help">
        <Icon name="help" size={18} />
      </button>
    </header>
  );
}
