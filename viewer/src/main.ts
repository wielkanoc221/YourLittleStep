import { PanoViewer, type Tour, type ViewerState } from "./panoViewer";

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

declare global {
  interface Window {
    ylsViewer: {
      load(url: string): Promise<void>;
      setTour(t: Tour): void;
      setSceneUrl(id: string, url: string): void;
      showScene(id: string, opts?: { yaw?: number; pitch?: number; keepView?: boolean; fadeMs?: number }): Promise<void>;
      goToLink(to: string): Promise<void>;
      setView(y: number, p: number, f?: number): void;
      getView(): { yaw: number; pitch: number; fov: number; scene: string | null } | null;
      hotspots(): { to: string; x: number; y: number; visible: boolean }[];
      centerPixel(): number[] | null;
      debugMotion(): { t: number } | null;
      state: ViewerState;
    };
  }
}
window.ylsViewer = {
  load: async (url) => { await viewer?.load(url); },
  setTour: (t) => viewer?.setTour(t),
  setSceneUrl: (id, url) => viewer?.setSceneUrl(id, url),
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
  state: viewer?.state ?? fallback,
};

const pano = new URLSearchParams(location.search).get("pano");
if (pano) viewer?.load(pano);
