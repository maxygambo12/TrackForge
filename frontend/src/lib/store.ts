import { create } from "zustand";
import { fmtLength, useUnits } from "./units";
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
  side_roads: boolean;
  fill_buildings: boolean;
  real_3d: boolean;
  lidar_terrain: boolean;
  auto_guardrails: boolean;
  water: boolean;
  bridges: boolean;
  street_furniture: boolean;
}

interface State {
  tab: Tab;
  mode: DrawMode;
  basemap: Basemap;
  satRoads: boolean; // streets and names drawn over the satellite photo
  helpOpen: boolean;
  mapboxFailed: boolean;
  satFailed: boolean;

  // Road mode
  waypoints: LonLat[]; // user points, in driving order (snapped onto streets after routing)
  wpNames: string[]; // street name at each point
  legs: number[]; // route distance (m) between consecutive points
  path: LonLat[]; // street-following polyline through all points
  snapping: boolean; // a route request is in flight
  routeProvider: string;
  avoidMotorways: boolean;
  hoverWp: number | null; // highlighted point (list <-> map)
  canUndo: boolean;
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
  setSatRoads: (on: boolean) => void;
  setHelp: (o: boolean) => void;
  setMapboxFailed: (v: boolean) => void;
  setSatFailed: (v: boolean) => void;
  setWidth: (w: number) => void;
  setName: (n: string) => void;
  setOption: (k: keyof Options, v: boolean) => void;
  showToast: (msg: string, kind?: "info" | "error") => void;

  addWaypoint: (p: LonLat) => void;
  insertWaypoint: (index: number, p: LonLat) => void;
  moveWaypoint: (index: number, p: LonLat) => void;
  removeWaypoint: (index: number) => void;
  reorderWaypoint: (from: number, to: number) => void;
  setAvoidMotorways: (v: boolean) => void;
  setHoverWp: (i: number | null) => void;
  undo: () => void;
  reverse: () => void;
  clear: () => void;

  addAreaPoint: (p: LonLat) => void;
  closeArea: () => void;
}

/** Index to insert p at (1..n-1) that minimises the added straight-line detour. */
export function bestLeg(w: LonLat[], p: LonLat): number {
  const k = Math.cos((p[1] * Math.PI) / 180);
  const d = (a: LonLat, b: LonLat) => Math.hypot((a[0] - b[0]) * k, a[1] - b[1]);
  let best = 1;
  let bestCost = Infinity;
  for (let i = 1; i < w.length; i++) {
    const cost = d(w[i - 1], p) + d(p, w[i]) - d(w[i - 1], w[i]);
    if (cost < bestCost) {
      bestCost = cost;
      best = i;
    }
  }
  return best;
}

let snapSeq = 0;
let toastTimer: ReturnType<typeof setTimeout> | undefined;
const history: LonLat[][] = []; // previous waypoint lists, for undo

export const useStore = create<State>((set, get) => {
  /** Route along streets through all points. Stale responses are ignored. */
  async function reroute(waypoints: LonLat[]) {
    const seq = ++snapSeq;
    if (waypoints.length === 0) {
      set({ path: [], wpNames: [], legs: [], snapping: false, routeProvider: "" });
      return;
    }
    set({ snapping: true });
    try {
      const r = await api.route(waypoints, get().avoidMotorways);
      if (seq !== snapSeq) return;
      set({ path: r.path, waypoints: r.snapped, wpNames: r.names, legs: r.legs, routeProvider: r.provider, snapping: false });
      const total = r.legs.reduce((a, b) => a + b, 0);
      if (total > 40000) get().showToast(`Route is ${fmtLength(total, useUnits.getState().units, 0)}. Long roads make large, slow builds.`);
    } catch (e) {
      if (seq !== snapSeq) return;
      // Fall back to straight segments so the user can keep drawing offline.
      set({ path: waypoints, snapping: false, routeProvider: "straight" });
      get().showToast(`Couldn't route along streets: ${(e as Error).message}`, "error");
    }
  }

  /** Apply a new waypoint list (recording undo history) and re-route. */
  function commit(next: LonLat[]) {
    history.push(get().waypoints);
    if (history.length > 100) history.shift();
    // optimistic: straight lines until the route arrives
    const names = next.map((p) => get().wpNames[get().waypoints.indexOf(p)] ?? "");
    set({ waypoints: next, wpNames: names, path: next, canUndo: true, hoverWp: null });
    void reroute(next);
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
    satRoads: true,
    helpOpen: false,
    mapboxFailed: false,
    satFailed: false,
    waypoints: [],
    wpNames: [],
    legs: [],
    path: [],
    snapping: false,
    routeProvider: "",
    avoidMotorways: false,
    hoverWp: null,
    canUndo: false,
    widthM: 300,
    areaPoints: [],
    areaClosed: false,
    areaRoads: null,
    areaLoading: false,
    name: "",
    options: {
      buildings: true, trees: true, satellite: true, walls: false, side_roads: true,
      fill_buildings: true, real_3d: true, lidar_terrain: true, water: true, auto_guardrails: true, bridges: true, street_furniture: true,
    },
    toast: null,

    setTab: (tab) => set({ tab }),
    setMode: (mode) => set({ mode }),
    setBasemap: (basemap) => set({ basemap }),
    setSatRoads: (satRoads) => set({ satRoads }),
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
      const w = get().waypoints;
      if (w.length < 2) {
        commit([...w, p]); // first click = start, second = finish
        return;
      }
      // Start and finish are set: new points become stops between them, on the leg
      // where they add the least detour (so the finish stays the finish).
      const i = bestLeg(w, p);
      commit([...w.slice(0, i), p, ...w.slice(i)]);
    },
    insertWaypoint: (i, p) => {
      const w = [...get().waypoints];
      w.splice(i, 0, p);
      commit(w);
    },
    moveWaypoint: (i, p) => {
      const w = [...get().waypoints];
      w[i] = p;
      commit(w);
    },
    removeWaypoint: (i) => commit(get().waypoints.filter((_, k) => k !== i)),
    reorderWaypoint: (from, to) => {
      const w = [...get().waypoints];
      if (to < 0 || to >= w.length) return;
      const [p] = w.splice(from, 1);
      w.splice(to, 0, p);
      commit(w);
    },
    setAvoidMotorways: (avoidMotorways) => {
      set({ avoidMotorways });
      if (get().waypoints.length > 1) void reroute(get().waypoints);
    },
    setHoverWp: (hoverWp) => set({ hoverWp }),
    undo: () => {
      if (get().mode === "area") {
        const pts = get().areaPoints.slice(0, -1);
        set({ areaPoints: pts, areaClosed: false, areaRoads: null });
        return;
      }
      const prev = history.pop();
      if (prev === undefined) return;
      set({ waypoints: prev, path: prev, canUndo: history.length > 0, hoverWp: null });
      void reroute(prev);
    },
    reverse: () => {
      if (get().mode === "area") return;
      commit([...get().waypoints].reverse()); // re-route: one-way streets differ by direction
    },
    clear: () => {
      snapSeq++;
      if (get().mode === "area") set({ areaPoints: [], areaClosed: false, areaRoads: null });
      else if (get().waypoints.length) commit([]);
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
