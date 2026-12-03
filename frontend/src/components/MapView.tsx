import { useEffect, useRef } from "react";
import { Map as MLMap, Marker, setWorkerUrl, type GeoJSONSource, type StyleSpecification } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
// MapLibre 6 derives its worker URL from import.meta.url, which Vite's dep
// pre-bundling breaks. Point it at the (self-contained) worker module explicitly.
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?url";
import type { Feature, FeatureCollection } from "geojson";
import { useStore } from "../lib/store";
import { closedPolygon, corridor } from "../lib/geo";
import { setMap } from "../lib/mapRef";

const TOKEN = (import.meta.env.MAPBOX_TOKEN as string | undefined)?.trim() || "";
export const HAS_MAPBOX = TOKEN.length > 0;
setWorkerUrl(workerUrl);

const ORANGE = "#ff7a1a";
const EMPTY: FeatureCollection = { type: "FeatureCollection", features: [] };

function buildStyle(): StyleSpecification {
  const sources: StyleSpecification["sources"] = HAS_MAPBOX
    ? {
        satellite: {
          type: "raster",
          // Static Tiles API: the legacy v4 raster endpoint is refused for newer accounts.
          tiles: [`https://api.mapbox.com/styles/v1/mapbox/satellite-v9/tiles/512/{z}/{x}/{y}?access_token=${TOKEN}`],
          tileSize: 512,
          maxzoom: 22,
          attribution: '© <a href="https://www.mapbox.com/about/maps/">Mapbox</a> © <a href="https://www.maxar.com/">Maxar</a>',
        },
        satellite_streets: {
          type: "raster",
          // the same imagery with roads and street names drawn over it
          tiles: [`https://api.mapbox.com/styles/v1/mapbox/satellite-streets-v12/tiles/512/{z}/{x}/{y}?access_token=${TOKEN}`],
          tileSize: 512,
          maxzoom: 22,
          attribution: '© <a href="https://www.mapbox.com/about/maps/">Mapbox</a> © <a href="https://www.maxar.com/">Maxar</a> © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
        },
        streets: {
          type: "raster",
          tiles: [`https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/512/{z}/{x}/{y}@2x?access_token=${TOKEN}`],
          tileSize: 512,
          maxzoom: 22,
          attribution: '© <a href="https://www.mapbox.com/about/maps/">Mapbox</a> © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
        },
      }
    : {};
  // OSM raster is always available as the fallback basemap.
  sources.osm = {
    type: "raster",
    tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
    tileSize: 256,
    maxzoom: 19,
    attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  };

  const layers: StyleSpecification["layers"] = [
    { id: "bg", type: "background", paint: { "background-color": "#0f1115" } },
  ];
  if (HAS_MAPBOX) {
    layers.push({ id: "satellite", type: "raster", source: "satellite", layout: { visibility: "none" } });
    layers.push({ id: "satellite_streets", type: "raster", source: "satellite_streets" });
    layers.push({ id: "streets", type: "raster", source: "streets", layout: { visibility: "none" } });
  }
  layers.push({ id: "osm", type: "raster", source: "osm", layout: { visibility: HAS_MAPBOX ? "none" : "visible" } });

  return { version: 8, sources, layers };
}

function addOverlays(map: MLMap) {
  for (const id of ["corridor", "path", "area", "area-verts", "area-roads"]) {
    map.addSource(id, { type: "geojson", data: EMPTY });
  }
  map.addLayer({ id: "corridor-fill", type: "fill", source: "corridor", paint: { "fill-color": ORANGE, "fill-opacity": 0.14 } });
  map.addLayer({ id: "corridor-line", type: "line", source: "corridor", paint: { "line-color": ORANGE, "line-opacity": 0.55, "line-width": 1.2, "line-dasharray": [3, 2] } });
  map.addLayer({ id: "area-fill", type: "fill", source: "area", paint: { "fill-color": ORANGE, "fill-opacity": 0.14 } });
  map.addLayer({ id: "area-line", type: "line", source: "area", paint: { "line-color": ORANGE, "line-width": 2, "line-dasharray": [2, 1.5] } });
  map.addLayer({ id: "area-roads-casing", type: "line", source: "area-roads", layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": "#111", "line-width": 5, "line-opacity": 0.6 } });
  map.addLayer({ id: "area-roads", type: "line", source: "area-roads", layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": ORANGE, "line-width": 3 } });
  map.addLayer({ id: "path-casing", type: "line", source: "path", layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": "#111", "line-width": 7, "line-opacity": 0.6 } });
  map.addLayer({ id: "path", type: "line", source: "path", layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": ORANGE, "line-width": 4 } });
  // wide invisible line: makes the route easy to click (to insert a via point)
  map.addLayer({ id: "path-hit", type: "line", source: "path", paint: { "line-color": "#000", "line-opacity": 0, "line-width": 16 } });
  const vertexPaint = { "circle-radius": 5, "circle-color": "#fff", "circle-stroke-color": ORANGE, "circle-stroke-width": 2.5 };
  map.addLayer({ id: "area-verts", type: "circle", source: "area-verts", paint: vertexPaint });
}

/** Label for point i of n: S(tart), 1..k for via points, E(nd). */
export function wpLabel(i: number, n: number): string {
  if (i === 0) return "S";
  if (i === n - 1) return "E";
  return String(i);
}

/** Index at which a point clicked on the route should be inserted. */
function insertIndex(path: [number, number][], wps: [number, number][], p: [number, number]): number {
  const d2 = (a: [number, number], b: [number, number]) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
  const nearest = (q: [number, number], from: number) => {
    let best = from;
    for (let k = from; k < path.length; k++) if (d2(path[k], q) < d2(path[best], q)) best = k;
    return best;
  };
  const clicked = nearest(p, 0);
  let idx = 0;
  let from = 0;
  for (let i = 0; i < wps.length; i++) {
    const k = nearest(wps[i], from); // waypoints appear along the path in order
    from = k;
    if (k <= clicked) idx = i + 1;
  }
  return Math.min(Math.max(idx, 1), wps.length - 1);
}

function fc(features: Feature[]): FeatureCollection {
  return { type: "FeatureCollection", features };
}

export default function MapView() {
  const el = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const map = new MLMap({
      container: el.current!,
      style: buildStyle(),
      center: [7.4246, 43.7384],
      zoom: 14,
      attributionControl: { compact: true },
      doubleClickZoom: false,
    });
    setMap(map);
    map.getCanvas().style.cursor = "crosshair";

    const sync = () => {
      if (!map.isStyleLoaded() || !map.getSource("path")) return;
      const s = useStore.getState();
      const src = (id: string) => map.getSource(id) as GeoJSONSource;

      const road = s.mode === "road";
      const corr = road ? corridor(s.path, s.widthM) : null;
      src("corridor").setData(fc(corr ? [corr] : []));
      src("path").setData(
        fc(road && s.path.length > 1 ? [{ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: s.path } }] : []),
      );
      syncMarkers(road ? s.waypoints : [], s.hoverWp);

      const area = !road;
      const poly = area && s.areaClosed ? closedPolygon(s.areaPoints) : null;
      const openLine: Feature[] =
        area && !s.areaClosed && s.areaPoints.length > 1
          ? [{ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: s.areaPoints } }]
          : [];
      src("area").setData(fc(poly ? [poly] : openLine));
      src("area-verts").setData(
        fc(area && !s.areaClosed ? s.areaPoints.map((c) => ({ type: "Feature", properties: {}, geometry: { type: "Point", coordinates: c } })) : []),
      );
      src("area-roads").setData(area && s.areaRoads ? s.areaRoads : EMPTY);

      const mb = HAS_MAPBOX && !s.mapboxFailed;
      if (HAS_MAPBOX) {
        const sat = mb && !s.satFailed && s.basemap === "satellite";
        map.setLayoutProperty("satellite", "visibility", sat && !s.satRoads ? "visible" : "none");
        map.setLayoutProperty("satellite_streets", "visibility", sat && s.satRoads ? "visible" : "none");
        map.setLayoutProperty("streets", "visibility", mb && !sat ? "visible" : "none");
      }
      map.setLayoutProperty("osm", "visibility", mb ? "none" : "visible");
    };

    // ---- interactive route points (HTML markers: draggable, right-click to delete) ----
    const markers: Marker[] = [];
    let dragging = -1;
    const makeMarker = () => {
      const el = document.createElement("div");
      el.className = "wp";
      el.title = "Drag to move · Right-click to remove";
      el.addEventListener("contextmenu", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        useStore.getState().removeWaypoint(Number(el.dataset.i));
      });
      el.addEventListener("mouseenter", () => useStore.getState().setHoverWp(Number(el.dataset.i)));
      el.addEventListener("mouseleave", () => useStore.getState().setHoverWp(null));
      const m = new Marker({ element: el, draggable: true });
      m.on("dragstart", () => {
        dragging = Number(el.dataset.i);
      });
      m.on("dragend", () => {
        const i = dragging;
        dragging = -1;
        const ll = m.getLngLat();
        useStore.getState().moveWaypoint(i, [ll.lng, ll.lat]);
      });
      return m;
    };
    const syncMarkers = (pts: [number, number][], hover: number | null) => {
      while (markers.length > pts.length) markers.pop()!.remove();
      while (markers.length < pts.length) markers.push(makeMarker().setLngLat(pts[markers.length]).addTo(map));
      pts.forEach((p, i) => {
        const m = markers[i];
        const el = m.getElement();
        el.dataset.i = String(i);
        const role = pts.length === 1 || i === 0 ? "start" : i === pts.length - 1 ? "end" : "via";
        // toggle classes: overwriting className would drop MapLibre's own marker positioning classes
        el.classList.toggle("start", role === "start");
        el.classList.toggle("via", role === "via");
        el.classList.toggle("end", role === "end");
        el.classList.toggle("hl", hover === i);
        el.textContent = wpLabel(i, pts.length);
        if (dragging !== i) m.setLngLat(p);
      });
    };

    map.on("load", () => {
      addOverlays(map);
      sync();
      map.on("mouseenter", "path-hit", () => {
        if (useStore.getState().mode === "road") map.getCanvas().style.cursor = "copy";
      });
      map.on("mouseleave", "path-hit", () => {
        map.getCanvas().style.cursor = "crosshair";
      });
    });
    const unsub = useStore.subscribe(sync);

    // If Mapbox refuses tiles (bad token, rate limit, account not activated), fall back to OSM.
    map.on("error", (e) => {
      const ev = e as unknown as { sourceId?: string; error?: { status?: number } };
      const status = ev.error?.status;
      const isSat = ev.sourceId === "satellite" || ev.sourceId === "satellite_streets";
      if ((isSat || ev.sourceId === "streets") && status && [401, 403, 429].includes(status)) {
        const st = useStore.getState();
        if (isSat && !st.satFailed) {
          st.setSatFailed(true);
          st.showToast(`Mapbox refused satellite tiles (HTTP ${status}). Showing streets instead.`, "error");
        } else if (ev.sourceId === "streets" && !st.mapboxFailed) {
          st.setMapboxFailed(true);
          st.showToast(`Mapbox refused map tiles (HTTP ${status}). Showing OpenStreetMap instead; check your Mapbox token.`, "error");
        }
      }
    });

    map.on("click", (e) => {
      const s = useStore.getState();
      if (s.tab !== "build") return;
      if ((e.originalEvent.target as HTMLElement | null)?.closest?.(".wp")) return; // clicks on markers
      const p: [number, number] = [e.lngLat.lng, e.lngLat.lat];
      if (s.mode === "road") {
        // Clicking on the route inserts a via point there; elsewhere extends the route.
        const hit = s.waypoints.length >= 2 && map.getLayer("path-hit")
          ? map.queryRenderedFeatures([[e.point.x - 6, e.point.y - 6], [e.point.x + 6, e.point.y + 6]], { layers: ["path-hit"] })
          : [];
        if (hit.length) s.insertWaypoint(insertIndex(s.path, s.waypoints, p), p);
        else s.addWaypoint(p);
        return;
      }
      if (s.areaClosed) return;
      // Second click of a double-click lands on the last vertex: ignore it.
      const last = s.areaPoints[s.areaPoints.length - 1];
      if (last) {
        const lp = map.project(last as [number, number]);
        if (Math.hypot(lp.x - e.point.x, lp.y - e.point.y) < 6) return;
      }
      // Clicking near the first vertex closes the polygon.
      if (s.areaPoints.length >= 3) {
        const first = map.project(s.areaPoints[0] as [number, number]);
        if (Math.hypot(first.x - e.point.x, first.y - e.point.y) < 12) {
          s.closeArea();
          return;
        }
      }
      s.addAreaPoint(p);
    });
    map.on("dblclick", () => {
      const s = useStore.getState();
      if (s.mode === "area" && !s.areaClosed) s.closeArea();
    });

    return () => {
      unsub();
      markers.forEach((m) => m.remove());
      setMap(null);
      map.remove();
    };
  }, []);

  return <div ref={el} className="map" />;
}
