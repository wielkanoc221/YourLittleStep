import { defineConfig } from "vite";

// Build trafia do pakietu Pythona; ścieżki względne → działa z custom scheme i z web exportu.
export default defineConfig({
  base: "./",
  build: { outDir: "../src/yourlittlestep/viewer_dist", emptyOutDir: true },
});
