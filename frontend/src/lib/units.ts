import { create } from "zustand";

/** Distance units for the UI: miles where people think in miles, kilometres elsewhere. */
export type Units = "metric" | "imperial";

const KEY = "trackforge.units";
const MI = 1609.344;
const FT = 0.3048;

export function defaultUnits(lang: string = typeof navigator !== "undefined" ? navigator.language : "en"): Units {
  const l = (lang || "").toLowerCase();
  // road distances are in miles in the US, the UK, Liberia and Myanmar
  return /^(en-us|en-gb|en-lr|my)\b/.test(l) || l === "en-us" ? "imperial" : "metric";
}

function load(): Units {
  try {
    const v = localStorage.getItem(KEY);
    if (v === "metric" || v === "imperial") return v;
  } catch {
    /* storage unavailable: fall back to the browser language */
  }
  return defaultUnits();
}

export const useUnits = create<{ units: Units; toggle: () => void }>((set, get) => ({
  units: load(),
  toggle: () => {
    const units: Units = get().units === "metric" ? "imperial" : "metric";
    try {
      localStorage.setItem(KEY, units);
    } catch {
      /* not remembered: fine */
    }
    set({ units });
  },
}));

/** Road length: "12.4 km" / "7.71 mi" (value and unit separately for big-number layouts). */
export function lengthParts(m: number, units: Units, digits = 2): [string, string] {
  return units === "imperial" ? [(m / MI).toFixed(digits), "mi"] : [(m / 1000).toFixed(digits), "km"];
}

export function fmtLength(m: number, units: Units, digits = 2): string {
  const [v, u] = lengthParts(m, units, digits);
  return `${v} ${u}`;
}

/** Short distances (waypoint legs): metres / feet below about a kilometre / half a mile. */
export function fmtShort(m: number, units: Units): string {
  if (units === "imperial") {
    const mi = m / MI;
    return mi >= 0.5 ? `${mi.toFixed(mi >= 10 ? 0 : 1)} mi` : `${Math.round(m / FT / 10) * 10} ft`;
  }
  return m >= 1000 ? `${(m / 1000).toFixed(m >= 10000 ? 0 : 1)} km` : `${Math.round(m)} m`;
}

export function areaParts(km2: number, units: Units): [string, string] {
  return units === "imperial" ? [(km2 / 2.589988).toFixed(2), "mi²"] : [km2.toFixed(2), "km²"];
}

/** Corridor width: metres, with feet alongside in imperial mode. */
export function fmtWidth(m: number, units: Units): string {
  return units === "imperial" ? `${m} m (${Math.round(m / FT).toLocaleString()} ft)` : `${m} m`;
}
