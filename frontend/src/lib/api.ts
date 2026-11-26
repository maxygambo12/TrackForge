import type { FeatureCollection } from "geojson";

export type LonLat = [number, number];

export type PlaceKind = "track" | "road" | "place" | "poi" | "address" | "region" | "coords";

export interface GeocodeResult {
  name: string;
  label: string;
  lat: number;
  lon: number;
  kind: PlaceKind;
  source: string;
  sources: string[];
  bbox: [number, number, number, number] | null; // w, s, e, n
  score: number;
}

export interface RouteResult {
  path: LonLat[];
  snapped: LonLat[];
  names: string[];
  legs: number[]; // metres between consecutive points
  provider: "mapbox" | "osrm" | "local" | "none";
}

export interface SnapResult {
  path: LonLat[];
  snapped: LonLat[];
  unsnapped: number[];
}

export interface Health {
  ok: boolean;
  ac_install_path: string;
  ac_found: boolean;
  mapbox_token: boolean;
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      if (j?.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

export const api = {
  health: () => req<Health>("/api/health"),
  geocode: (q: string, opts: { center?: LonLat; deep?: boolean; signal?: AbortSignal } = {}) => {
    const p = new URLSearchParams({ q, limit: "8" });
    if (opts.center) {
      p.set("lon", opts.center[0].toFixed(4));
      p.set("lat", opts.center[1].toFixed(4));
    }
    if (opts.deep) p.set("deep", "true");
    return req<GeocodeResult[]>(`/api/geocode?${p}`, { signal: opts.signal });
  },
  route: (waypoints: LonLat[], avoidMotorways: boolean) =>
    req<RouteResult>("/api/route", {
      method: "POST",
      body: JSON.stringify({ waypoints, avoid_motorways: avoidMotorways }),
    }),
  snap: (waypoints: LonLat[]) =>
    req<SnapResult>("/api/snap", { method: "POST", body: JSON.stringify({ waypoints }) }),
  roadsInArea: (polygon: LonLat[]) =>
    req<FeatureCollection>("/api/roads-in-area", {
      method: "POST",
      body: JSON.stringify({ polygon }),
    }),
  maps: () => req<unknown[]>("/api/maps"),
};
