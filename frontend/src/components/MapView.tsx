import { useEffect, useRef } from "react";
import { Map as MLMap, type GeoJSONSource, type StyleSpecification } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import type { Feature, FeatureCollection } from "geojson";
import { useStore } from "../lib/store";
import { closedPolygon, corridor } from "../lib/geo";
import { setMap } from "../lib/mapRef";

const TOKEN = (import.meta.env.MAPBOX_TOKEN as string | undefined)?.trim() || "";
export const HAS_MAPBOX = TOKEN.length > 0;

const ORANGE = "#ff7a1a";
const EMPTY: FeatureCollection = { type: "FeatureCollection", features: [] };

function buildStyle(): StyleSpecification {
  const sources: StyleSpecification["sources"] = HAS_MAPBOX
    ? {
        satellite: {
          type: "raster",
          tiles: [`https://api.mapbox.com/v4/mapbox.satellite/{z}/{x}/{y}@2x.jpg90?access_token=${TOKEN}`],
          tileSize: 512,
          maxzoom: 22,
          attribution: '© <a href="https://www.mapbox.com/about/maps/">Mapbox</a> © <a href="https://www.maxar.com/">Maxar</a>',
        },
        streets: {
          type: "raster",
          tiles: [`https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/512/{z}/{x}/{y}@2x?access_token=${TOKEN}`],
          tileSize: 512,
          maxzoom: 22,
          attribution: '© <a href="https://www.mapbox.com/about/maps/">Mapbox</a> © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
        },
      }
    : {
        // No token: both layers fall back to the standard OSM raster tiles.
        streets: {
          type: "raster",
          tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
          tileSize: 256,
          maxzoom: 19,
          attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
        },
      };

  const layers: StyleSpecification["layers"] = [
    { id: "bg", type: "background", paint: { "background-color": "#0f1115" } },
  ];
  if (HAS_MAPBOX) layers.push({ id: "satellite", type: "raster", source: "satellite" });
  layers.push({
    id: "streets",
    type: "raster",
    source: "streets",
    layout: { visibility: HAS_MAPBOX ? "none" : "visible" },
  });

  return { version: 8, sources, layers };
}

function addOverlays(map: MLMap) {
  for (const id of ["corridor", "path", "waypoints", "area", "area-verts", "area-roads"]) {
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
  const vertexPaint = { "circle-radius": 5, "circle-color": "#fff", "circle-stroke-color": ORANGE, "circle-stroke-width": 2.5 };
  map.addLayer({ id: "waypoints", type: "circle", source: "waypoints", paint: { ...vertexPaint, "circle-color": ["case", ["==", ["get", "role"], "start"], "#3ddc84", ["==", ["get", "role"], "end"], "#ff4d4d", "#ffffff"] } });
  map.addLayer({ id: "area-verts", type: "circle", source: "area-verts", paint: vertexPaint });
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
      src("waypoints").setData(
        fc(
          road
            ? s.waypoints.map((c, i, a) => ({
                type: "Feature",
                properties: { role: i === 0 ? "start" : i === a.length - 1 ? "end" : "mid" },
                geometry: { type: "Point", coordinates: c },
              }))
            : [],
        ),
      );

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

      if (HAS_MAPBOX) {
        map.setLayoutProperty("satellite", "visibility", s.basemap === "satellite" ? "visible" : "none");
        map.setLayoutProperty("streets", "visibility", s.basemap === "streets" ? "visible" : "none");
      }
    };

    map.on("load", () => {
      addOverlays(map);
      sync();
    });
    const unsub = useStore.subscribe(sync);

    map.on("click", (e) => {
      const s = useStore.getState();
      if (s.tab !== "build") return;
      const p: [number, number] = [e.lngLat.lng, e.lngLat.lat];
      if (s.mode === "road") {
        s.addWaypoint(p);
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
      setMap(null);
      map.remove();
    };
  }, []);

  return <div ref={el} className="map" />;
}
