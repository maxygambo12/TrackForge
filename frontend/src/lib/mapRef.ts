import type { Map as MLMap } from "maplibre-gl";

/** The single MapLibre instance, shared with controls outside MapView. */
let current: MLMap | null = null;

export const setMap = (m: MLMap | null) => {
  current = m;
};
export const getMap = () => current;
