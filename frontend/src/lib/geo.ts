import buffer from "@turf/buffer";
import turfArea from "@turf/area";
import turfLength from "@turf/length";
import { lineString, point, polygon } from "@turf/helpers";
import type { Feature, FeatureCollection, MultiPolygon, Polygon } from "geojson";
import type { LonLat } from "./api";

/** Parse "lat, lon" (also accepts "lat lon"). Returns [lon, lat] or null. */
export function parseLatLon(s: string): LonLat | null {
  const m = s.trim().match(/^(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)$/);
  if (!m) return null;
  const lat = parseFloat(m[1]);
  const lon = parseFloat(m[2]);
  if (Math.abs(lat) > 90 || Math.abs(lon) > 180) return null;
  return [lon, lat];
}

export type AreaFeature = Feature<Polygon | MultiPolygon>;

/** Corridor polygon around the road path, `widthM` metres each side. */
export function corridor(path: LonLat[], widthM: number): AreaFeature | null {
  if (path.length === 0) return null;
  const geom = path.length === 1 ? point(path[0]) : lineString(path);
  const b = buffer(geom, widthM, { units: "meters", steps: 12 });
  return (b as AreaFeature) ?? null;
}

export function closedPolygon(pts: LonLat[]): AreaFeature | null {
  if (pts.length < 3) return null;
  return polygon([[...pts, pts[0]]]) as AreaFeature;
}

export function pathLengthKm(path: LonLat[]): number {
  return path.length < 2 ? 0 : turfLength(lineString(path), { units: "kilometers" });
}

export function roadsLengthKm(fc: FeatureCollection | null): number {
  if (!fc) return 0;
  return fc.features.reduce((s, f) => s + turfLength(f, { units: "kilometers" }), 0);
}

export function areaKm2(f: AreaFeature | null): number {
  return f ? turfArea(f) / 1e6 : 0;
}

export function slugify(s: string): string {
  return s
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 48);
}
