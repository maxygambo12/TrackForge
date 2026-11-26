import { create } from "zustand";
import { useStore } from "./store";

export type StepState = "pending" | "running" | "done" | "error" | "skipped";
export interface StepInfo {
  label: string;
  state: StepState;
  progress: number;
  message: string;
}
export type JobStatus = "queued" | "running" | "done" | "error" | "cancelled";

export interface BuildResult {
  stats: Record<string, unknown>;
  preview: string;
  track_dir?: string;
  warnings?: string[];
}

export interface MapEntry {
  id: string;
  name: string;
  status: "building" | "built" | "preview" | "error" | "cancelled";
  created?: number;
  updated?: number;
  stats?: Record<string, number | string | string[]>;
  warnings?: string[];
  error?: string | null;
  has_track: boolean;
  has_preview3d: boolean;
  has_thumb: boolean;
  installed: boolean;
  track_dir: string;
}

export const STEP_ORDER = ["osm", "elevation", "terrain", "roads", "objects", "kn5", "package"] as const;
const LABELS: Record<string, string> = {
  osm: "Fetching OSM data",
  elevation: "Elevation",
  terrain: "Terrain mesh",
  roads: "Roads",
  objects: "Objects",
  kn5: "Writing KN5",
  package: "Packaging",
};

function freshSteps(): Record<string, StepInfo> {
  return Object.fromEntries(STEP_ORDER.map((k) => [k, { label: LABELS[k], state: "pending", progress: 0, message: "" }]));
}

interface BuildState {
  open: boolean;
  jobId: string | null;
  trackId: string | null;
  name: string;
  previewOnly: boolean;
  status: JobStatus | null;
  steps: Record<string, StepInfo>;
  log: string[];
  result: BuildResult | null;
  error: string | null;
  viewer: { trackId: string; name: string; nonce: number } | null;
  installing: boolean;
  installedPath: string | null;

  start: (opts: { previewOnly: boolean }) => Promise<void>;
  watch: (jobId: string, trackId: string, name: string, previewOnly: boolean) => void;
  cancel: () => Promise<void>;
  close: () => void;
  openViewer: (trackId: string, name: string) => void;
  closeViewer: () => void;
  install: (trackId: string) => Promise<string | null>;
}

let es: EventSource | null = null;

async function post<T>(url: string, body?: unknown): Promise<T> {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error((j as { detail?: string }).detail ?? `${r.status} ${r.statusText}`);
  return j as T;
}

export const useBuild = create<BuildState>((set, get) => ({
  open: false,
  jobId: null,
  trackId: null,
  name: "",
  previewOnly: false,
  status: null,
  steps: freshSteps(),
  log: [],
  result: null,
  error: null,
  viewer: null,
  installing: false,
  installedPath: null,

  start: async ({ previewOnly }) => {
    const s = useStore.getState();
    const body = {
      name: s.name.trim(),
      mode: s.mode,
      path: s.mode === "road" ? s.path : [],
      polygon: s.mode === "area" ? s.areaPoints : [],
      width_m: s.widthM,
      options: s.options,
      preview_only: previewOnly,
    };
    set({ open: true, status: "queued", steps: freshSteps(), log: [], result: null, error: null, previewOnly, installedPath: null, name: body.name });
    try {
      const r = await post<{ job_id: string; track_id: string }>("/api/builds", body);
      get().watch(r.job_id, r.track_id, body.name, previewOnly);
    } catch (e) {
      set({ status: "error", error: (e as Error).message });
    }
  },

  watch: (jobId, trackId, name, previewOnly) => {
    es?.close();
    set({ open: true, jobId, trackId, name, previewOnly, status: "queued", steps: freshSteps(), log: [], result: null, error: null, installedPath: null });
    es = new EventSource(`/api/builds/${jobId}/events`);
    const finish = () => {
      es?.close();
      es = null;
    };
    es.addEventListener("snapshot", (ev) => {
      const snap = JSON.parse((ev as MessageEvent).data);
      set({ status: snap.status, steps: { ...freshSteps(), ...snap.steps } });
    });
    es.onmessage = (ev) => {
      const e = JSON.parse(ev.data);
      if (e.type === "status") {
        set({ status: e.status });
        if (e.status === "cancelled") finish();
      } else if (e.type === "step") {
        const steps = { ...get().steps, [e.step]: { label: e.label, state: e.state, progress: e.progress, message: e.message } };
        const line = e.message ? `${LABELS[e.step] ?? e.step}: ${e.message}` : null;
        const log = line && get().log[get().log.length - 1] !== line ? [...get().log.slice(-200), line] : get().log;
        set({ steps, log, status: "running" });
      } else if (e.type === "done") {
        set({ status: "done", result: e.result, steps: { ...freshSteps(), ...e.steps } });
        finish();
        if (get().previewOnly) get().openViewer(trackId, name);
      } else if (e.type === "error") {
        set({ status: "error", error: e.error, steps: { ...freshSteps(), ...e.steps } });
        finish();
      }
    };
    es.onerror = () => {
      // The stream closes normally after done/error; only report unexpected drops.
      const st = get().status;
      if (st === "running" || st === "queued") {
        set({ status: "error", error: "Lost connection to the build server." });
      }
      finish();
    };
  },

  cancel: async () => {
    const id = get().jobId;
    if (id) await post(`/api/builds/${id}/cancel`).catch(() => undefined);
  },

  close: () => {
    const st = get().status;
    if (st === "running" || st === "queued") return; // keep running in background via My maps
    es?.close();
    set({ open: false });
  },

  openViewer: (trackId, name) => set({ viewer: { trackId, name, nonce: Date.now() } }),
  closeViewer: () => set({ viewer: null }),

  install: async (trackId) => {
    set({ installing: true });
    try {
      const r = await post<{ path: string }>(`/api/maps/${trackId}/install`);
      set({ installing: false, installedPath: r.path });
      useStore.getState().showToast(`Installed to ${r.path}`);
      return r.path;
    } catch (e) {
      set({ installing: false });
      useStore.getState().showToast((e as Error).message, "error");
      return null;
    }
  },
}));

export const mapsApi = {
  list: async (): Promise<MapEntry[]> => {
    const r = await fetch("/api/maps");
    if (!r.ok) throw new Error(`${r.status}`);
    return r.json();
  },
  open: (id: string) => post(`/api/maps/${id}/open`),
  rebuild: (id: string) => post<{ job_id: string; track_id: string }>(`/api/maps/${id}/rebuild`),
  uninstall: (id: string) => post(`/api/maps/${id}/uninstall`),
  remove: async (id: string, uninstall: boolean) => {
    const r = await fetch(`/api/maps/${id}?uninstall=${uninstall}`, { method: "DELETE" });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((j as { detail?: string }).detail ?? `${r.status}`);
    return j;
  },
};
