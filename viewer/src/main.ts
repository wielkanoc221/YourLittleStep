import { PanoViewer, type Mode, type Tour, type ViewerState } from "./panoViewer";

const statusEl = document.getElementById("status")!;
const show = (s: ViewerState) => {
  statusEl.textContent = s.status === "error" ? `Błąd: ${s.error}` : s.status === "loading" ? "Wczytywanie…" : "";
};

let viewer: PanoViewer | null = null;
const fallback: ViewerState = { status: "error", error: "WebGL niedostępny (sterownik GPU?)" };
try {
  viewer = new PanoViewer(document.getElementById("app")!, show);
  // Zdarzenia do hosta (Qt czyta console z prefiksem YLS:; web może podpiąć window.ylsOnEvent).
  viewer.onEvent = (e) => {
    console.log("YLS:" + JSON.stringify(e));
    (window as any).ylsOnEvent?.(e);
  };
} catch {
  show(fallback);
}

// Przełącznik trybów (pojawia się, gdy jest rzut)
const modeBar = document.getElementById("modes")!;
const btns = modeBar.querySelectorAll<HTMLButtonElement>("button");
const paint = (m: Mode) => btns.forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
btns.forEach((b) => b.addEventListener("click", () => void viewer?.setMode(b.dataset.mode as Mode)));
if (viewer) viewer.onMode = paint;
setInterval(() => { modeBar.style.display = viewer?.hasDollhouse() ? "flex" : "none"; }, 300);
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { viewer?.setTool("none"); return; }
  if (e.key === "d" || e.key === "D") void viewer?.setMode(viewer.mode === "pano" ? "dollhouse" : "pano");
});

declare const __APP_VERSION__: string;
declare global {
  interface Window {
    ylsViewer: {
      version: string;
      load(url: string): Promise<void>;
      setTour(t: Tour): void;
      setSceneUrl(id: string, url: string): void;
      setSceneDhUrl(id: string, url: string): void;
      setFurniture(f: { rooms: Record<string, { mesh: string }>; depth: Record<string, string>; depth_size: number[] }): void;
      setMode(m: Mode, sceneId?: string): Promise<void>;
      walkTo(x: number, y: number): Promise<string | null>;
      furnitureStatus(): { meshes: number; depth: number; errors: string[]; expected: number } | null;
      setAnnotations(a: unknown): void;
      setTool(t: "none" | "pick" | "measure"): void;
      pickAt(x: number, y: number): number[] | null;
      showScene(id: string, opts?: { yaw?: number; pitch?: number; keepView?: boolean; fadeMs?: number }): Promise<void>;
      goToLink(to: string): Promise<void>;
      setView(y: number, p: number, f?: number): void;
      getView(): { yaw: number; pitch: number; fov: number; scene: string | null; mode: Mode } | null;
      hotspots(): { to: string; x: number; y: number; visible: boolean }[];
      centerPixel(): number[] | null;
      debugMotion(): { t: number } | null;
      motionLog(): number[];
      state: ViewerState;
    };
  }
}
window.ylsViewer = {
  version: __APP_VERSION__,
  load: async (url) => { await viewer?.load(url); },
  setTour: (t) => viewer?.setTour(t),
  setSceneUrl: (id, url) => viewer?.setSceneUrl(id, url),
  setSceneDhUrl: (id, url) => viewer?.setSceneDhUrl(id, url),
  setFurniture: (f) => viewer?.setFurniture(f),
  setMode: async (m, id) => { await viewer?.setMode(m, id); },
  walkTo: async (x, y) => (await viewer?.walkTo(x, y)) ?? null,
  furnitureStatus: () => viewer?.furnitureStatus() ?? null,
  setAnnotations: (a) => viewer?.setAnnotations(a as never),
  setTool: (t) => viewer?.setTool(t),
  pickAt: (x, y) => viewer?.pickAt(x, y) ?? null,
  showScene: async (id, o) => { await viewer?.showScene(id, o); },
  goToLink: async (to) => {
    const v = viewer as any;
    const s = v?.tour?.scenes?.[v.sceneId];
    const l = s?.links.find((x: { to: string }) => x.to === to) ?? v?.visibleLinks?.().find((x: { to: string }) => x.to === to);
    if (l) await viewer!.goTo(l);
  },
  setView: (y, p, f) => viewer?.setView(y, p, f),
  getView: () => viewer?.getView() ?? null,
  hotspots: () => viewer?.hotspotScreen() ?? [],
  centerPixel: () => viewer?.centerPixel() ?? null,
  debugMotion: () => viewer?.motion ?? null,
  motionLog: () => viewer?.motionLog ?? [],
  state: viewer?.state ?? fallback,
};

const pano = new URLSearchParams(location.search).get("pano");
if (pano) viewer?.load(pano);
