import type { Map as MLMap } from "maplibre-gl";

/** The single MapLibre instance, shared with controls outside MapView. */
let current: MLMap | null = null;

export const setMap = (m: MLMap | null) => {
  current = m;
  // dev-only hook for automated UI tests
  if (import.meta.env.DEV) (window as unknown as { __tfMap?: MLMap | null }).__tfMap = m;
};
export const getMap = () => current;
