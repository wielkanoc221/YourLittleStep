import { PanoViewer, type ViewerState } from "./panoViewer";

const statusEl = document.getElementById("status")!;
const show = (s: ViewerState) => {
  statusEl.textContent = s.status === "error" ? `Błąd: ${s.error}` : s.status === "loading" ? "Wczytywanie…" : "";
};

let viewer: PanoViewer | null = null;
const fallback: ViewerState = { status: "error", error: "WebGL niedostępny (sterownik GPU?)" };
try {
  viewer = new PanoViewer(document.getElementById("app")!, show);
} catch {
  show(fallback);
}

// API dla hosta (Qt runJavaScript) i testów.
declare global { interface Window { ylsViewer: { load(url: string): Promise<void>; setView(y: number, p: number, f?: number): void; centerPixel(): number[] | null; getView(): { yaw: number; pitch: number; fov: number } | null; state: ViewerState } } }
window.ylsViewer = {
  load: async (url) => { await viewer?.load(url); },
  setView: (y, p, f) => viewer?.setView(y, p, f),
  centerPixel: () => viewer?.centerPixel() ?? null,
  getView: () => viewer?.getView() ?? null,
  state: viewer?.state ?? fallback,
};

// Standalone/web: ?pano=URL
const pano = new URLSearchParams(location.search).get("pano");
if (pano) viewer?.load(pano);
