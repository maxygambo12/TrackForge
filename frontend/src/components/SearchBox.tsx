import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { api, type GeocodeResult, type PlaceKind } from "../lib/api";
import { getMap } from "../lib/mapRef";
import { useStore } from "../lib/store";
import { Icon } from "./Icon";

const RECENT_KEY = "trackforge.recentSearches";
const KIND_LABEL: Record<PlaceKind, string> = {
  track: "Circuit",
  road: "Road",
  place: "Place",
  poi: "Point of interest",
  address: "Address",
  region: "Area",
  coords: "Coordinates",
};
const KIND_ICON: Record<PlaceKind, string> = {
  track: "flag",
  road: "road",
  place: "pin",
  poi: "pin",
  address: "pin",
  region: "area",
  coords: "target",
};

function loadRecent(): GeocodeResult[] {
  try {
    return JSON.parse(localStorage.getItem(RECENT_KEY) ?? "[]");
  } catch {
    return [];
  }
}

function saveRecent(r: GeocodeResult) {
  try {
    const list = [r, ...loadRecent().filter((x) => !(x.name === r.name && Math.abs(x.lat - r.lat) < 1e-4))].slice(0, 6);
    localStorage.setItem(RECENT_KEY, JSON.stringify(list));
  } catch {
    /* storage unavailable: recents are a convenience only */
  }
}

const fold = (s: string) => s.normalize("NFKD").replace(/[̀-ͯ]/g, "").toLowerCase();

/** Bold the parts of `text` that match words of the query (accent/case-insensitive). */
function highlight(text: string, query: string): ReactNode {
  const words = fold(query).split(/[^a-z0-9]+/).filter((w) => w.length >= 2);
  if (!words.length) return text;
  const f = fold(text);
  const marks = new Array(text.length).fill(false);
  for (const w of words) {
    let i = f.indexOf(w);
    while (i >= 0) {
      for (let k = i; k < i + w.length && k < marks.length; k++) marks[k] = true;
      i = f.indexOf(w, i + w.length);
    }
  }
  const out: ReactNode[] = [];
  let start = 0;
  for (let i = 1; i <= text.length; i++) {
    if (i === text.length || marks[i] !== marks[start]) {
      const chunk = text.slice(start, i);
      out.push(marks[start] ? <mark key={start}>{chunk}</mark> : chunk);
      start = i;
    }
  }
  return out;
}

export default function SearchBox() {
  const showToast = useStore((s) => s.showToast);
  const [q, setQ] = useState("");
  const [results, setResults] = useState<GeocodeResult[]>([]);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const [loading, setLoading] = useState(false);
  const [searched, setSearched] = useState(""); // query the current results belong to
  const [recent, setRecent] = useState<GeocodeResult[]>(loadRecent);
  const abortRef = useRef<AbortController | null>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const skipNext = useRef(false);

  const center = (): [number, number] | undefined => {
    const c = getMap()?.getCenter();
    return c ? [c.lng, c.lat] : undefined;
  };

  const run = async (text: string, deep: boolean) => {
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;
    setLoading(true);
    try {
      const r = await api.geocode(text, { center: center(), deep, signal: ac.signal });
      if (ac.signal.aborted) return r;
      setResults(r);
      setSearched(text);
      setActive(r.length ? 0 : -1);
      setOpen(true);
      return r;
    } catch (e) {
      if ((e as Error).name !== "AbortError") showToast(`Search failed: ${(e as Error).message}`, "error");
      return null;
    } finally {
      if (abortRef.current === ac) setLoading(false);
    }
  };

  // Suggestions while typing (debounced; stale requests are cancelled).
  useEffect(() => {
    if (skipNext.current) {
      skipNext.current = false;
      return;
    }
    const text = q.trim();
    if (text.length < 3) {
      abortRef.current?.abort();
      setResults([]);
      setSearched("");
      setLoading(false);
      return;
    }
    const t = setTimeout(() => void run(text, false), 320);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q]);

  // Close when clicking elsewhere.
  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, []);

  const go = (r: GeocodeResult) => {
    const map = getMap();
    skipNext.current = true;
    setQ(r.name);
    setOpen(false);
    saveRecent(r);
    setRecent(loadRecent());
    if (!map) return;
    const b = r.bbox;
    const small = b && b[2] - b[0] < 0.6 && b[3] - b[1] < 0.6;
    if (b && small && (r.kind === "track" || r.kind === "road" || r.kind === "place" || r.kind === "region")) {
      map.fitBounds([[b[0], b[1]], [b[2], b[3]]], { padding: 90, maxZoom: 17, duration: 1200 });
    } else {
      const zoom = { coords: 16, address: 17, poi: 16, road: 15, track: 15, place: 14, region: 10 }[r.kind] ?? 14;
      map.flyTo({ center: [r.lon, r.lat], zoom, duration: 1200 });
    }
  };

  const showing = q.trim().length >= 3 ? results : recent;
  const isRecent = q.trim().length < 3;

  const onKey = async (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!open) setOpen(true);
      const n = showing.length;
      if (!n) return;
      setActive((a) => (e.key === "ArrowDown" ? (a + 1) % n : (a - 1 + n) % n));
    } else if (e.key === "Escape") {
      setOpen(false);
    } else if (e.key === "Enter") {
      e.preventDefault();
      const text = q.trim();
      if (open && active >= 0 && showing[active] && (isRecent || searched === text)) {
        go(showing[active]);
        return;
      }
      if (!text) return;
      // Enter = deep search (adds Nominatim) and jumps straight to a single clear winner.
      const r = await run(text, true);
      if (r && r.length === 0) showToast(`Nothing found for "${text}". Try fewer words or a nearby town.`);
      else if (r && (r.length === 1 || r[0].kind === "coords" || r[0].score - (r[1]?.score ?? 0) > 0.15)) go(r[0]);
    }
  };

  return (
    <div className="searchbox" ref={boxRef}>
      <div className={`search ${open && showing.length ? "open" : ""}`}>
        <Icon name="search" />
        <input
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            setOpen(true);
          }}
          onFocus={() => setOpen(true)}
          onKeyDown={onKey}
          placeholder="Search a circuit, road, place, or paste coordinates / a map link"
          spellCheck={false}
          role="combobox"
          aria-expanded={open}
          aria-controls="search-listbox"
          aria-autocomplete="list"
        />
        {loading && <span className="spinner" />}
        {q && !loading && (
          <button
            type="button"
            className="icon-btn ghost"
            onClick={() => {
              setQ("");
              setResults([]);
              setOpen(true);
            }}
            aria-label="Clear search"
          >
            <Icon name="x" />
          </button>
        )}
      </div>
      {open && (showing.length > 0 || (!isRecent && !loading && searched === q.trim())) && (
        <ul className="search-results" id="search-listbox" role="listbox">
          {isRecent && showing.length > 0 && <li className="search-head">Recent</li>}
          {showing.map((r, i) => (
            <li key={`${r.name}-${r.lat}-${i}`} role="option" aria-selected={i === active}>
              <button className={i === active ? "active" : ""} onMouseEnter={() => setActive(i)} onClick={() => go(r)}>
                <span className={`r-icon k-${r.kind}`}><Icon name={isRecent ? "clock" : KIND_ICON[r.kind]} size={15} /></span>
                <span className="r-text">
                  <span className="r-main">{isRecent ? r.name : highlight(r.name, q)}</span>
                  {r.label && <span className="r-sub">{r.label}</span>}
                </span>
                <span className="r-kind">{KIND_LABEL[r.kind]}</span>
              </button>
            </li>
          ))}
          {!isRecent && showing.length === 0 && (
            <li className="search-empty">No matches. Press <kbd>Enter</kbd> for a deeper search.</li>
          )}
          {!isRecent && showing.length > 0 && (
            <li className="search-foot">↑↓ to choose · Enter to go · Enter on new text searches deeper</li>
          )}
        </ul>
      )}
    </div>
  );
}
