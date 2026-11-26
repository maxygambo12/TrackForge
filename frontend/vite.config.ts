import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  // .env lives at the repo root; expose MAPBOX_TOKEN to the client (it's a public pk.* token).
  envDir: "..",
  envPrefix: ["VITE_", "MAPBOX_"],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": { target: "http://127.0.0.1:8000", changeOrigin: true, ws: true },
    },
  },
});
