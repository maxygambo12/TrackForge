import type { FeatureCollection } from "geojson";

export type LonLat = [number, number];

export interface GeocodeResult {
  name: string;
  lat: number;
  lon: number;
  type?: string;
  bbox: [number, number, number, number] | null; // w, s, e, n
  country?: string | null;
  city?: string | null;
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
  geocode: (q: string) => req<GeocodeResult[]>(`/api/geocode?q=${encodeURIComponent(q)}`),
  snap: (waypoints: LonLat[]) =>
    req<SnapResult>("/api/snap", { method: "POST", body: JSON.stringify({ waypoints }) }),
  roadsInArea: (polygon: LonLat[]) =>
    req<FeatureCollection>("/api/roads-in-area", {
      method: "POST",
      body: JSON.stringify({ polygon }),
    }),
  maps: () => req<unknown[]>("/api/maps"),
};
