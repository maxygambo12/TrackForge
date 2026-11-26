import { create } from "zustand";
import type { FeatureCollection } from "geojson";
import { api, type LonLat } from "./api";

export type Tab = "build" | "maps";
export type DrawMode = "road" | "area";
export type Basemap = "satellite" | "streets";

export interface Options {
  buildings: boolean;
  trees: boolean;
  satellite: boolean;
  walls: boolean;
}

interface State {
  tab: Tab;
  mode: DrawMode;
  basemap: Basemap;
  helpOpen: boolean;
  mapboxFailed: boolean;
  satFailed: boolean;

  // Road mode
  waypoints: LonLat[]; // raw clicks (after snapping, these are the snapped positions)
  path: LonLat[]; // road-following polyline
  snapping: boolean;
  widthM: number;

  // Area mode
  areaPoints: LonLat[];
  areaClosed: boolean;
  areaRoads: FeatureCollection | null;
  areaLoading: boolean;

  name: string;
  options: Options;
  toast: { msg: string; kind: "info" | "error" } | null;

  setTab: (t: Tab) => void;
  setMode: (m: DrawMode) => void;
  setBasemap: (b: Basemap) => void;
  setHelp: (o: boolean) => void;
  setMapboxFailed: (v: boolean) => void;
  setSatFailed: (v: boolean) => void;
  setWidth: (w: number) => void;
  setName: (n: string) => void;
  setOption: (k: keyof Options, v: boolean) => void;
  showToast: (msg: string, kind?: "info" | "error") => void;

  addWaypoint: (p: LonLat) => void;
  undo: () => void;
  reverse: () => void;
  clear: () => void;

  addAreaPoint: (p: LonLat) => void;
  closeArea: () => void;
}

let snapSeq = 0;
let toastTimer: ReturnType<typeof setTimeout> | undefined;

export const useStore = create<State>((set, get) => {
  /** Re-snap the whole waypoint list. Stale responses are ignored. */
  async function resnap(waypoints: LonLat[]) {
    const seq = ++snapSeq;
    if (waypoints.length === 0) {
      set({ path: [], snapping: false });
      return;
    }
    set({ snapping: true });
    try {
      const r = await api.snap(waypoints);
      if (seq !== snapSeq) return;
      set({ path: r.path, waypoints: r.snapped, snapping: false });
      if (r.unsnapped.length && r.unsnapped.includes(waypoints.length - 1)) {
        get().showToast("No road within 150 m of that point. It was joined with a straight line.");
      }
    } catch (e) {
      if (seq !== snapSeq) return;
      // Fall back to straight segments so the user can keep drawing offline.
      set({ path: waypoints, snapping: false });
      get().showToast(`Road snapping unavailable: ${(e as Error).message}`, "error");
    }
  }

  async function loadAreaRoads(pts: LonLat[]) {
    set({ areaLoading: true, areaRoads: null });
    try {
      const fc = await api.roadsInArea(pts);
      set({ areaRoads: fc, areaLoading: false });
      if (fc.features.length === 0) get().showToast("No drivable roads found inside this area.");
    } catch (e) {
      set({ areaLoading: false });
      get().showToast(`Couldn't load roads: ${(e as Error).message}`, "error");
    }
  }

  return {
    tab: "build",
    mode: "road",
    basemap: "satellite",
    helpOpen: false,
    mapboxFailed: false,
    satFailed: false,
    waypoints: [],
    path: [],
    snapping: false,
    widthM: 300,
    areaPoints: [],
    areaClosed: false,
    areaRoads: null,
    areaLoading: false,
    name: "",
    options: { buildings: true, trees: true, satellite: true, walls: false },
    toast: null,

    setTab: (tab) => set({ tab }),
    setMode: (mode) => set({ mode }),
    setBasemap: (basemap) => set({ basemap }),
    setHelp: (helpOpen) => set({ helpOpen }),
    setMapboxFailed: (mapboxFailed) => set({ mapboxFailed }),
    setSatFailed: (satFailed) => set({ satFailed }),
    setWidth: (widthM) => set({ widthM }),
    setName: (name) => set({ name }),
    setOption: (k, v) => set({ options: { ...get().options, [k]: v } }),
    showToast: (msg, kind = "info") => {
      clearTimeout(toastTimer);
      set({ toast: { msg, kind } });
      toastTimer = setTimeout(() => set({ toast: null }), 5000);
    },

    addWaypoint: (p) => {
      const wps = [...get().waypoints, p];
      set({ waypoints: wps, path: get().path.length ? [...get().path, p] : [p] });
      void resnap(wps);
    },
    undo: () => {
      if (get().mode === "area") {
        const pts = get().areaPoints.slice(0, -1);
        set({ areaPoints: pts, areaClosed: false, areaRoads: null });
        return;
      }
      const wps = get().waypoints.slice(0, -1);
      set({ waypoints: wps });
      void resnap(wps);
    },
    reverse: () => {
      if (get().mode === "area") return;
      snapSeq++; // cancel in-flight snaps
      set({
        waypoints: [...get().waypoints].reverse(),
        path: [...get().path].reverse(),
        snapping: false,
      });
    },
    clear: () => {
      snapSeq++;
      if (get().mode === "area") set({ areaPoints: [], areaClosed: false, areaRoads: null });
      else set({ waypoints: [], path: [], snapping: false });
    },

    addAreaPoint: (p) => {
      if (get().areaClosed) return;
      set({ areaPoints: [...get().areaPoints, p] });
    },
    closeArea: () => {
      const pts = get().areaPoints;
      if (pts.length < 3 || get().areaClosed) return;
      set({ areaClosed: true });
      void loadAreaRoads(pts);
    },
  };
});
