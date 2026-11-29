import * as THREE from "three";

export type ViewerState = { status: "idle" | "loading" | "loaded" | "error"; error?: string; url?: string; scene?: string };

export type TourLink = { to: string; yaw: number; pitch: number; distance: number; vec: [number, number, number] };
export type TourScene = { name?: string; heading_deg: number; links: TourLink[]; url?: string };
export type Tour = { start: string | null; scenes: Record<string, TourScene> };

const BASE_ROT = -Math.PI / 2; // u=0.5 → -Z (konwencja: geometry.py)
const SPHERE_R = 10;
const TRANSITION_MS = 700;

const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const rad = THREE.MathUtils.degToRad;
const deg = THREE.MathUtils.radToDeg;

/** Panorama w ramce sceny → współrzędne three: pano (x prawo, y przód, z góra) → three (x, z, -y). */
const panoToThree = (v: [number, number, number]) => new THREE.Vector3(v[0], v[2], -v[1]);

function makeSphere() {
  const geo = new THREE.SphereGeometry(SPHERE_R, 128, 64);
  geo.scale(-1, 1, 1);
  const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0x222222, transparent: true, depthWrite: false }));
  m.rotation.y = BASE_ROT;
  return m;
}

function makeHotspotTexture(): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const g = c.getContext("2d")!;
  g.clearRect(0, 0, 256, 256);
  const grad = g.createRadialGradient(128, 128, 0, 128, 128, 128);
  grad.addColorStop(0, "rgba(255,255,255,0.16)");
  grad.addColorStop(0.78, "rgba(255,255,255,0.16)");
  grad.addColorStop(0.8, "rgba(255,255,255,0.95)");
  grad.addColorStop(0.9, "rgba(255,255,255,0.95)");
  grad.addColorStop(0.93, "rgba(0,0,0,0.18)");
  grad.addColorStop(1, "rgba(0,0,0,0)");
  g.fillStyle = grad;
  g.beginPath();
  g.arc(128, 128, 128, 0, Math.PI * 2);
  g.fill();
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** Viewer panoramy + spacer: hotspoty na podłodze, przejścia z ciągłością kierunku. */
export class PanoViewer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;
  readonly state: ViewerState = { status: "idle" };
  yaw = 0; // rad, w ramce bieżącej panoramy
  pitch = 0;
  onEvent?: (e: Record<string, unknown>) => void;

  private cur = makeSphere();
  private next = makeSphere();
  private hotspots = new THREE.Group();
  private hsTex = makeHotspotTexture();
  private tour: Tour = { start: null, scenes: {} };
  private sceneId: string | null = null;
  private textures = new Map<string, { url: string; tex: THREE.Texture }>();
  private loading = new Map<string, Promise<THREE.Texture>>();
  private anim: { t0: number; from: { yaw: number; pitch: number; fov: number }; to: { yaw: number; pitch: number; fov: number }; done: () => void } | null = null;
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private hover: THREE.Object3D | null = null;
  private label: HTMLDivElement;
  private baseFov = 75;
  private busy = false;

  constructor(private el: HTMLElement, private onState?: (s: ViewerState) => void) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    el.appendChild(this.renderer.domElement);
    this.camera = new THREE.PerspectiveCamera(this.baseFov, 1, 0.05, 100);
    this.next.visible = false;
    this.next.renderOrder = 1;
    this.hotspots.renderOrder = 2;
    this.scene.add(this.cur, this.next, this.hotspots);
    this.label = document.createElement("div");
    this.label.className = "yls-label";
    el.appendChild(this.label);
    this.bindInput();
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    this.renderer.setAnimationLoop((t) => this.frame(t));
  }

  // ---------- API ----------
  setTour(tour: Tour) {
    this.tour = tour;
    for (const [id, s] of Object.entries(tour.scenes)) if (s.url) this.setSceneUrl(id, s.url);
    if (this.sceneId && tour.scenes[this.sceneId]) this.buildHotspots();
    else this.clearHotspots();
  }

  setSceneUrl(id: string, url: string) {
    const s = this.tour.scenes[id] ?? (this.tour.scenes[id] = { heading_deg: 0, links: [] });
    const changed = s.url !== url;
    s.url = url;
    if (changed && this.textures.get(id)?.url !== url && id === this.sceneId && !this.busy) {
      if (this.state.status === "loaded") void this.upgrade(id, url);
      else void this.showScene(id, { keepView: true, fadeMs: 150 });
    }
  }

  /** Pokazuje scenę bez przelotu (wybór z listy). */
  async showScene(id: string, opts: { yaw?: number; pitch?: number; keepView?: boolean; fadeMs?: number } = {}) {
    const s = this.tour.scenes[id];
    if (!s) return;
    if (!s.url) {
      this.sceneId = id;
      this.setState({ status: "loading", scene: id });
      this.emit({ type: "need", id });
      return;
    }
    this.setState({ status: "loading", url: s.url, scene: id });
    let tex: THREE.Texture;
    try {
      tex = await this.texture(id);
    } catch (e) {
      this.setState({ status: "error", url: s.url, scene: id, error: String((e as Event)?.type ?? e) });
      return;
    }
    const prev = this.sceneId;
    this.sceneId = id;
    if (!opts.keepView || prev !== id) {
      this.yaw = rad(opts.yaw ?? 0);
      this.pitch = rad(opts.pitch ?? 0);
    }
    await this.crossfade(tex, 0, opts.fadeMs ?? 250);
    this.buildHotspots();
    this.setState({ status: "loaded", url: s.url, scene: id });
    if (prev !== id) this.emit({ type: "scene", id });
    this.preloadNeighbors();
  }

  /** Podmiana tekstury bieżącej sceny (np. 4096 → 8192 lub nowe operacje) bez komunikatu „Wczytywanie”. */
  private async upgrade(id: string, url: string) {
    try {
      const tex = await this.texture(id);
      if (this.sceneId !== id || this.tour.scenes[id]?.url !== url || this.busy) return;
      await this.crossfade(tex, this.cur.rotation.y - BASE_ROT, 180);
      this.setState({ status: "loaded", url, scene: id });
    } catch {
      /* zostaje dotychczasowa tekstura */
    }
  }

  /** Przejście hotspotem: obrót w stronę celu + zoom + przenikanie, kierunek świata zachowany. */
  async goTo(link: TourLink) {
    if (this.busy || !this.sceneId) return;
    const from = this.tour.scenes[this.sceneId], to = this.tour.scenes[link.to];
    if (!to) return;
    if (!to.url) {
      this.emit({ type: "need", id: link.to });
      return;
    }
    this.busy = true;
    this.clearHotspots();
    try {
      const texP = this.texture(link.to);
      // 1) obrót w stronę hotspotu (zachowując część obecnego widoku) + zoom
      const targetYaw = this.nearestAngle(this.yaw, rad(link.yaw));
      const look = { yaw: this.yaw + (targetYaw - this.yaw) * 0.85, pitch: THREE.MathUtils.lerp(this.pitch, Math.max(rad(link.pitch) * 0.35, -0.35), 0.8) };
      const zoomFov = Math.max(30, this.camera.fov - 22);
      const [tex] = await Promise.all([texP, this.animate({ yaw: look.yaw, pitch: look.pitch, fov: (this.camera.fov + zoomFov) / 2 }, TRANSITION_MS * 0.45)]);
      // 2) przenikanie do nowej sceny w tym samym kierunku świata
      const dHead = from.heading_deg - to.heading_deg; // stopnie: yaw_B = yaw_A + head_A − head_B
      const fade = this.crossfade(tex, rad(dHead), TRANSITION_MS * 0.55);
      const zoom = this.animate({ yaw: look.yaw, pitch: look.pitch, fov: zoomFov }, TRANSITION_MS * 0.55);
      await Promise.all([fade, zoom]);
      // 3) nowa scena jako bieżąca: yaw w jej ramce, powrót FOV
      this.yaw = look.yaw + rad(dHead);
      this.sceneId = link.to;
      this.cur.rotation.y = BASE_ROT;
      await this.animate({ yaw: this.yaw, pitch: this.pitch, fov: this.baseFov }, 260);
      this.buildHotspots();
      this.setState({ status: "loaded", url: to.url, scene: link.to });
      this.emit({ type: "scene", id: link.to });
      this.preloadNeighbors();
    } catch (e) {
      this.setState({ status: "error", scene: link.to, error: String(e) });
    } finally {
      this.busy = false;
    }
  }

  setView(yawDeg: number, pitchDeg: number, fovDeg?: number) {
    this.yaw = rad(yawDeg);
    this.pitch = THREE.MathUtils.clamp(rad(pitchDeg), -1.55, 1.55);
    if (fovDeg) this.camera.fov = this.baseFov = THREE.MathUtils.clamp(fovDeg, 20, 110);
    this.camera.updateProjectionMatrix();
  }

  getView() {
    return { yaw: deg(this.yaw), pitch: deg(this.pitch), fov: this.camera.fov, scene: this.sceneId };
  }

  /** Lista hotspotów bieżącej sceny z pozycją na ekranie (testy, automatyzacja). */
  hotspotScreen() {
    this.camera.updateMatrixWorld();
    return this.hotspots.children.map((h) => {
      const p = h.position.clone().project(this.camera);
      const visible = p.z < 1 && Math.abs(p.x) <= 1 && Math.abs(p.y) <= 1;
      return { to: (h.userData.link as TourLink).to, x: (p.x + 1) / 2 * this.el.clientWidth, y: (1 - p.y) / 2 * this.el.clientHeight, visible };
    });
  }

  /** Pojedyncza panorama bez spaceru (zgodność wstecz). */
  async load(url: string) {
    this.setTour({ start: "_single", scenes: { _single: { heading_deg: 0, links: [], url } } });
    await this.showScene("_single", { keepView: true, fadeMs: 0 });
  }

  centerPixel(): [number, number, number] {
    this.render();
    const gl = this.renderer.getContext();
    const px = new Uint8Array(4);
    gl.readPixels(gl.drawingBufferWidth >> 1, gl.drawingBufferHeight >> 1, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return [px[0], px[1], px[2]];
  }

  // ---------- wewnętrzne ----------
  private emit(e: Record<string, unknown>) {
    this.onEvent?.(e);
  }

  private setState(s: ViewerState) {
    Object.assign(this.state, { error: undefined }, s);
    this.onState?.(this.state);
  }

  private texture(id: string): Promise<THREE.Texture> {
    const s = this.tour.scenes[id];
    const cached = this.textures.get(id);
    if (cached && cached.url === s.url) return Promise.resolve(cached.tex);
    const key = `${id}|${s.url}`;
    const pending = this.loading.get(key);
    if (pending) return pending;
    const p = new THREE.TextureLoader().loadAsync(s.url!).then((tex) => {
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
      this.renderer.initTexture(tex); // upload do GPU przed przejściem → brak „mrugnięcia”
      this.textures.get(id)?.tex.dispose();
      this.textures.set(id, { url: s.url!, tex });
      this.loading.delete(key);
      this.evict();
      return tex;
    }, (e) => {
      this.loading.delete(key);
      throw e;
    });
    this.loading.set(key, p);
    return p;
  }

  private evict() {
    // trzymamy bieżącą + sąsiadów; reszta zwalniana (pamięć GPU)
    const keep = new Set<string>(this.sceneId ? [this.sceneId, ...this.tour.scenes[this.sceneId]?.links.map((l) => l.to) ?? []] : []);
    if (this.textures.size <= 10) return;
    for (const [id, v] of this.textures) {
      if (!keep.has(id) && v.tex !== this.cur.material.map && v.tex !== this.next.material.map) {
        v.tex.dispose();
        this.textures.delete(id);
      }
    }
  }

  private preloadNeighbors() {
    const s = this.sceneId && this.tour.scenes[this.sceneId];
    if (!s) return;
    for (const l of s.links) {
      if (this.tour.scenes[l.to]?.url) this.texture(l.to).catch(() => undefined);
      else this.emit({ type: "need", id: l.to });
    }
  }

  private crossfade(tex: THREE.Texture, rotOffset: number, ms: number): Promise<void> {
    return new Promise((resolve) => {
      const n = this.next.material;
      n.map = tex;
      n.color.set(0xffffff);
      n.opacity = 0;
      n.needsUpdate = true;
      this.next.rotation.y = BASE_ROT + rotOffset;
      this.next.visible = true;
      const t0 = performance.now();
      const step = () => {
        const t = ms <= 0 ? 1 : Math.min(1, (performance.now() - t0) / ms);
        n.opacity = easeInOut(t);
        if (t < 1) return requestAnimationFrame(step);
        // zamiana: next → cur
        const c = this.cur.material;
        c.map = tex;
        c.color.set(0xffffff);
        c.opacity = 1;
        c.needsUpdate = true;
        this.cur.rotation.y = this.next.rotation.y;
        this.next.visible = false;
        resolve();
      };
      step();
    });
  }

  private animate(to: { yaw: number; pitch: number; fov: number }, ms: number): Promise<void> {
    return new Promise((done) => {
      this.anim = { t0: performance.now(), from: { yaw: this.yaw, pitch: this.pitch, fov: this.camera.fov }, to, done };
      (this.anim as any).ms = ms;
    });
  }

  private nearestAngle(from: number, to: number) {
    let d = (to - from) % (2 * Math.PI);
    if (d > Math.PI) d -= 2 * Math.PI;
    if (d < -Math.PI) d += 2 * Math.PI;
    return from + d;
  }

  private clearHotspots() {
    for (const h of [...this.hotspots.children]) {
      this.hotspots.remove(h);
      ((h as THREE.Mesh).material as THREE.Material).dispose();
      (h as THREE.Mesh).geometry.dispose();
    }
    this.hover = null;
    this.label.style.opacity = "0";
  }

  private buildHotspots() {
    this.clearHotspots();
    const s = this.sceneId && this.tour.scenes[this.sceneId];
    if (!s) return;
    for (const l of s.links) {
      const r = THREE.MathUtils.clamp(0.10 + l.distance * 0.02, 0.11, 0.17); // dalsze nieco większe → czytelność
      const m = new THREE.Mesh(
        new THREE.CircleGeometry(r, 48),
        new THREE.MeshBasicMaterial({ map: this.hsTex, transparent: true, depthTest: false, depthWrite: false, opacity: 0.85 }),
      );
      const p = panoToThree(l.vec);
      const d = p.length();
      if (d > SPHERE_R * 0.9) p.multiplyScalar((SPHERE_R * 0.9) / d);
      m.position.copy(p);
      m.rotation.x = -Math.PI / 2; // leży na podłodze
      m.userData.link = l;
      m.renderOrder = 3;
      this.hotspots.add(m);
    }
  }

  private resize() {
    const w = this.el.clientWidth || 1, h = this.el.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private frame(now: number) {
    if (this.anim) {
      const a = this.anim, ms = (a as any).ms as number;
      const t = Math.min(1, (now - a.t0) / ms);
      const e = easeInOut(t);
      this.yaw = a.from.yaw + (a.to.yaw - a.from.yaw) * e;
      this.pitch = a.from.pitch + (a.to.pitch - a.from.pitch) * e;
      this.camera.fov = a.from.fov + (a.to.fov - a.from.fov) * e;
      this.camera.updateProjectionMatrix();
      if (t >= 1) {
        this.anim = null;
        a.done();
      }
    }
    // pulsowanie hotspotu pod kursorem
    for (const h of this.hotspots.children) {
      const mat = (h as THREE.Mesh).material as THREE.MeshBasicMaterial;
      const target = h === this.hover ? 1.0 : 0.8;
      mat.opacity += (target - mat.opacity) * 0.2;
      const sc = h === this.hover ? 1.15 + 0.04 * Math.sin(now / 180) : 1;
      h.scale.setScalar(h.scale.x + (sc - h.scale.x) * 0.2);
    }
    this.render();
  }

  private render() {
    const dir = new THREE.Vector3(Math.sin(this.yaw) * Math.cos(this.pitch), Math.sin(this.pitch), -Math.cos(this.yaw) * Math.cos(this.pitch));
    this.camera.lookAt(dir);
    this.renderer.render(this.scene, this.camera);
  }

  private pick(e: PointerEvent): THREE.Object3D | null {
    const r = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    return this.raycaster.intersectObjects(this.hotspots.children, false)[0]?.object ?? null;
  }

  private bindInput() {
    const c = this.renderer.domElement;
    let drag: { x: number; y: number; moved: number } | null = null;
    c.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, moved: 0 };
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener("pointerup", (e) => {
      if (drag && drag.moved < 6 && !this.busy) {
        const h = this.pick(e);
        if (h) void this.goTo(h.userData.link as TourLink);
      }
      drag = null;
    });
    c.addEventListener("pointermove", (e) => {
      if (drag && !this.busy) {
        const k = rad(this.camera.fov) / this.el.clientHeight;
        this.yaw -= (e.clientX - drag.x) * k;
        this.pitch = THREE.MathUtils.clamp(this.pitch + (e.clientY - drag.y) * k, -1.55, 1.55);
        drag.moved += Math.abs(e.clientX - drag.x) + Math.abs(e.clientY - drag.y);
        drag.x = e.clientX;
        drag.y = e.clientY;
      }
      const h = drag ? null : this.pick(e);
      if (h !== this.hover) {
        this.hover = h;
        c.style.cursor = h ? "pointer" : "grab";
        if (h) {
          const l = h.userData.link as TourLink;
          const name = this.tour.scenes[l.to]?.name ?? l.to;
          this.label.textContent = `${name} · ${l.distance.toFixed(1).replace(".", ",")} m`;
          this.label.style.opacity = "1";
        } else this.label.style.opacity = "0";
      }
      if (h) {
        const r = this.renderer.domElement.getBoundingClientRect();
        this.label.style.transform = `translate(${e.clientX - r.left + 14}px, ${e.clientY - r.top - 30}px)`;
      }
    });
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      if (this.busy) return;
      this.camera.fov = this.baseFov = THREE.MathUtils.clamp(this.camera.fov + e.deltaY * 0.05, 20, 110);
      this.camera.updateProjectionMatrix();
    }, { passive: false });
  }
}
