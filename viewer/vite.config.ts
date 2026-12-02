import { readFileSync } from "node:fs";
import { defineConfig } from "vite";

// numer wersji z jedynego źródła (src/yourlittlestep/__init__.py)
const APP_VERSION = /__version__ = "([^"]+)"/.exec(readFileSync(new URL("../src/yourlittlestep/__init__.py", import.meta.url), "utf8"))![1];

// Build trafia do pakietu Pythona; ścieżki względne → działa z custom scheme i z web exportu.
export default defineConfig({
  base: "./",
  define: { __APP_VERSION__: JSON.stringify(APP_VERSION) },
  build: { outDir: "../src/yourlittlestep/viewer_dist", emptyOutDir: true },
});
