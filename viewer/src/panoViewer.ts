import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Annotations, type AnnotationData } from "./annotations";
import { Dollhouse, type DhRoom } from "./dollhouse";

export type ViewerState = { status: "idle" | "loading" | "loaded" | "error"; error?: string; url?: string; scene?: string };
export type TourLink = { to: string; distance: number; yaw?: number; pitch?: number; vec?: [number, number, number] };
export type TourScene = {
  name?: string;
  heading_deg: number;
  position?: [number, number, number]; // świat [m], z = wysokość obiektywu
  rotation?: number[][]; // świat ← panorama (3×3)
  radius?: number; // promień bryły zastępczej (ściany) [m]
  ceiling?: number; // wysokość sufitu [m]
  links: TourLink[];
  url?: string;
  hidden?: boolean; // duplikat / bez pozy → bez hotspotu
  dh_url?: string; // panorama w niskiej rozdzielczości do tekstur dollhouse
};
export type Tour = {
  start: string | null; scenes: Record<string, TourScene>; walls?: number[][];
  wall_rooms?: string[]; lintels?: number[][]; rooms?: DhRoom[]; annotations?: AnnotationData;
};
export type Tool = "none" | "pick" | "measure";
export type Mode = "pano" | "dollhouse";

const SEG_U = 256, SEG_V = 128;
const DEFAULT_H = 1.3, DEFAULT_R = 2.8, DEFAULT_CEIL = 2.6;
const rad = THREE.MathUtils.degToRad;
const deg = THREE.MathUtils.radToDeg;
const clamp = THREE.MathUtils.clamp;
const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const easeOut = (t: number) => 1 - Math.pow(1 - t, 3);
const smooth = (a: number, b: number, t: number) => { const x = clamp((t - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

/** Świat (x, y, z↑) → three (x, z, −y). Ta sama zamiana dla ramki panoramy. */
const S = new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1);
const toThree = (v: number[]) => new THREE.Vector3(v[0], v[2], -v[1]);

/** Bryła zastępcza: podłoga (z = −h), sufit, walec ścian o promieniu R wokół środka c (xy, ramka panoramy). */
function proxyGeometry(h: number, R: number, ceil: number, c: [number, number] = [0, 0]): THREE.BufferGeometry {
  const cc = c[0] * c[0] + c[1] * c[1];
  R = Math.max(R, Math.sqrt(cc) + 0.3); // kamera zawsze wewnątrz walca
  const pos = new Float32Array((SEG_U + 1) * (SEG_V + 1) * 3);
  const uv = new Float32Array((SEG_U + 1) * (SEG_V + 1) * 2);
  let k = 0;
  for (let j = 0; j <= SEG_V; j++) {
    const pitch = Math.PI / 2 - (Math.PI * j) / SEG_V;
    const sp = Math.sin(pitch), cp = Math.cos(pitch);
    for (let i = 0; i <= SEG_U; i++) {
      const u = i / SEG_U;
      const yaw = (u - 0.5) * 2 * Math.PI;
      const d = [Math.sin(yaw) * cp, Math.cos(yaw) * cp, sp]; // pano: x prawo, y przód, z góra
      // promień z kamery (0) do walca o środku c: |t·d_xy − c| = R
      const dd = d[0] * d[0] + d[1] * d[1];
      let t = 1e6;
      if (dd > 1e-12) {
        const b = d[0] * c[0] + d[1] * c[1];
        t = (b + Math.sqrt(Math.max(0, b * b - dd * (cc - R * R)))) / dd;
      }
      if (sp < -1e-6) t = Math.min(t, h / -sp);
      else if (sp > 1e-6 && ceil > h) t = Math.min(t, (ceil - h) / sp);
      pos[k * 3] = d[0] * t;
      pos[k * 3 + 1] = d[2] * t;
      pos[k * 3 + 2] = -d[1] * t;
      uv[k * 2] = u;
      uv[k * 2 + 1] = 1 - j / SEG_V;
      k++;
    }
  }
  const idx: number[] = [];
  for (let j = 0; j < SEG_V; j++)
    for (let i = 0; i < SEG_U; i++) {
      const a = j * (SEG_U + 1) + i, b = a + 1, c = a + SEG_U + 1, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  g.setIndex(idx);
  return g;
}

/** Bryła z prawdziwych ścian: promień z kamery (świat) → najbliższa ściana / podłoga / sufit. Wynik w ramce panoramy. */
function wallsGeometry(C: number[], R: number[][], ceil: number, walls: number[][]): THREE.BufferGeometry {
  const h = C[2];
  const pos = new Float32Array((SEG_U + 1) * (SEG_V + 1) * 3);
  const uv = new Float32Array((SEG_U + 1) * (SEG_V + 1) * 2);
  // ściany względem kamery (2D)
  const W = walls.map((w) => [w[0] - C[0], w[1] - C[1], w[2] - w[0], w[3] - w[1]]);
  let k = 0;
  for (let j = 0; j <= SEG_V; j++) {
    const pitch = Math.PI / 2 - (Math.PI * j) / SEG_V;
    const sp = Math.sin(pitch), cp = Math.cos(pitch);
    for (let i = 0; i <= SEG_U; i++) {
      const u = i / SEG_U;
      const yaw = (u - 0.5) * 2 * Math.PI;
      const d = [Math.sin(yaw) * cp, Math.cos(yaw) * cp, sp];
      const dw = [R[0][0] * d[0] + R[0][1] * d[1] + R[0][2] * d[2], R[1][0] * d[0] + R[1][1] * d[1] + R[1][2] * d[2], R[2][0] * d[0] + R[2][1] * d[1] + R[2][2] * d[2]];
      let t = 8;
      const hz = Math.hypot(dw[0], dw[1]);
      if (hz > 1e-6) {
        // przecięcie półprostej (0,0)+s·dw_xy z odcinkiem p + q·e, s>0, q∈[0,1]
        for (const [px, py, ex, ey] of W) {
          const den = dw[0] * ey - dw[1] * ex;
          if (Math.abs(den) < 1e-9) continue;
          const sPar = (px * ey - py * ex) / den;
          const q = (px * dw[1] - py * dw[0]) / den;
          if (sPar > 0.05 && q >= -0.001 && q <= 1.001 && sPar < t) t = sPar;
        }
      }
      if (dw[2] < -1e-6) t = Math.min(t, h / -dw[2]);
      else if (dw[2] > 1e-6 && ceil > h) t = Math.min(t, (ceil - h) / dw[2]);
      pos[k * 3] = d[0] * t;
      pos[k * 3 + 1] = d[2] * t;
      pos[k * 3 + 2] = -d[1] * t;
      uv[k * 2] = u;
      uv[k * 2 + 1] = 1 - j / SEG_V;
      k++;
    }
  }
  const idx: number[] = [];
  for (let j = 0; j < SEG_V; j++)
    for (let i = 0; i < SEG_U; i++) {
      const a = j * (SEG_U + 1) + i, b = a + 1, c = a + SEG_U + 1, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  g.setIndex(idx);
  return g;
}

function makeHotspotTexture(): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const g = c.getContext("2d")!;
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

type Node = { id: string; group: THREE.Group; mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>; key: string };

/** Jeden świat 3D: każda panorama to bryła w swojej pozie; kamera porusza się między nimi. */
export class PanoViewer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;
  readonly state: ViewerState = { status: "idle" };
  onEvent?: (e: Record<string, unknown>) => void;

  az = 0; // azymut widoku w świecie (rad, od +Y zgodnie z ruchem wskazówek)
  pitch = 0;
  private eye = new THREE.Vector3(0, DEFAULT_H, 0);
  private tour: Tour = { start: null, scenes: {} };
  private sceneId: string | null = null;
  private nodes = new Map<string, Node>();
  private textures = new Map<string, { url: string; tex: THREE.Texture }>();
  private loading = new Map<string, Promise<THREE.Texture>>();
  private hotspots = new THREE.Group();
  private hsTex = makeHotspotTexture();
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private hover: THREE.Object3D | null = null;
  private label: HTMLDivElement;
  private baseFov = 90;
  private busy = false;
  motion: { t: number } | null = null; // postęp ruchu (testy)
  motionLog: number[] = []; // postęp ruchu z każdej klatki ostatniego przejścia (testy, niezależne od czasu odpytywania)
  mode: Mode = "pano";
  onMode?: (m: Mode) => void;
  private dh: Dollhouse | null = null;
  private dhKey = "";
  private dhTex = new Map<string, THREE.Texture>();
  private controls: OrbitControls;
  private flying = false;
  private furn: { rooms: Record<string, { mesh: string }>; depth: Record<string, string>; depth_size: number[] } | null = null;
  private furnLoaded = new Map<string, { verts: Float32Array; tris: Uint32Array }>();
  private depthTex = new Map<string, THREE.Texture>();
  private furnErrors: string[] = [];
  private cursor: THREE.Mesh;
  private ann: Annotations;
  tool: Tool = "none";
  private measureA: number[] | null = null;
  private aim: TourLink | null = null; // punkt, do którego prowadzi kliknięcie w bieżące miejsce
  private tasks: ((now: number) => boolean)[] = []; // animacje: zwracają true po zakończeniu

  constructor(private el: HTMLElement, private onState?: (s: ViewerState) => void) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor(0xeceef1, 1); // jasne tło dollhouse (panorama i tak zasłania całość)
    el.appendChild(this.renderer.domElement);
    this.camera = new THREE.PerspectiveCamera(this.baseFov, 1, 0.02, 200);
    this.hotspots.renderOrder = 10;
    this.scene.add(this.hotspots);
    // wskaźnik pod kursorem (pierścień na podłodze)
    this.cursor = new THREE.Mesh(new THREE.RingGeometry(0.16, 0.19, 48),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.0, depthTest: false, depthWrite: false }));
    this.cursor.rotation.x = -Math.PI / 2;
    this.cursor.renderOrder = 11;
    this.scene.add(this.cursor);
    this.ann = new Annotations(el);
    this.scene.add(this.ann.group);
    this.label = document.createElement("div");
    this.label.className = "yls-label";
    el.appendChild(this.label);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enabled = false;
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minPolarAngle = THREE.MathUtils.degToRad(8);
    this.controls.maxPolarAngle = THREE.MathUtils.degToRad(80);
    this.controls.enablePan = true;
    this.bindInput();
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    this.renderer.setAnimationLoop((t) => this.frame(t));
  }

  // ---------- API ----------
  setTour(tour: Tour) {
    const old = this.tour.scenes;
    this.tour = tour;
    this.ann.set(tour.annotations);
    for (const [id, s] of Object.entries(tour.scenes)) {
      if (!s.url && old[id]?.url) s.url = old[id].url; // zachowaj znane adresy
      const n = this.nodes.get(id);
      if (n && n.key !== this.nodeKey(id)) this.dropNode(id); // zmiana pozy → przebuduj bryłę
    }
    const key = JSON.stringify([tour.walls?.length ?? 0, tour.rooms?.map((r) => [r.id, r.scenes, r.polygon.length])]);
    if (key !== this.dhKey) {
      this.dh?.dispose();
      if (this.dh) this.scene.remove(this.dh.group);
      this.dh = null;
      this.dhKey = key;
      if (this.mode === "dollhouse") this.mode = "pano";
    }
    if (this.mode === "dollhouse") return;
    if (this.sceneId && tour.scenes[this.sceneId]) {
      this.placeCamera(this.sceneId);
      this.node(this.sceneId);
      this.buildHotspots();
    } else this.clearHotspots();
  }

  setSceneUrl(id: string, url: string) {
    const s = this.tour.scenes[id] ?? (this.tour.scenes[id] = { heading_deg: 0, links: [] });
    if (s.url === url) return;
    s.url = url;
    if (id !== this.sceneId || this.busy) return;
    if (this.state.status === "loaded") void this.upgrade(id, url);
    else void this.showScene(id, { keepView: true, fadeMs: 150 });
  }

  setSceneDhUrl(id: string, url: string) {
    const s = this.tour.scenes[id];
    if (!s || (s.dh_url === url && this.dhTex.has(id))) return;
    s.dh_url = url;
    new THREE.TextureLoader().loadAsync(url).then((tex) => {
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
      this.renderer.initTexture(tex);
      this.dhTex.get(id)?.dispose();
      this.dhTex.set(id, tex);
      this.dh?.setTexture(id, tex);
    }).catch(() => undefined);
  }

  /** Meble 3D: siatki per pokój i mapy głębi kamer (pliki binarne). */
  setFurniture(f: { rooms: Record<string, { mesh: string }>; depth: Record<string, string>; depth_size: number[] }) {
    this.furn = f;
    for (const [rid, r] of Object.entries(f.rooms)) {
      fetch(r.mesh).then((x) => x.arrayBuffer()).then((buf) => {
        const dv = new DataView(buf);
        const nv = dv.getInt32(0, true), ni = dv.getInt32(4, true);
        const verts = new Float32Array(buf, 8, nv * 3);
        const tris = new Uint32Array(buf.slice(8 + nv * 12, 8 + nv * 12 + ni * 4));
        this.furnLoaded.set(rid, { verts, tris });
        this.dh?.setFurniture(rid, verts, tris);
      }).catch((e) => { this.furnErrors.push(`${rid}: ${e}`); console.warn("meble", rid, e); });
    }
    const [w, h] = f.depth_size;
    for (const [sid, url] of Object.entries(f.depth)) {
      fetch(url).then((x) => x.arrayBuffer()).then((buf) => {
        const t = new THREE.DataTexture(new Uint16Array(buf), w, h, THREE.RedFormat, THREE.HalfFloatType);
        t.minFilter = THREE.LinearFilter;
        t.magFilter = THREE.LinearFilter;
        t.wrapS = THREE.RepeatWrapping;
        t.needsUpdate = true;
        this.depthTex.get(sid)?.dispose();
        this.depthTex.set(sid, t);
        this.dh?.setDepth(sid, t);
      }).catch((e) => { this.furnErrors.push(`${sid}: ${e}`); });
    }
  }

  setAnnotations(a: AnnotationData) {
    this.tour.annotations = a;
    this.ann.set(a);
  }

  /** Narzędzie: "pick" (jedno kliknięcie → punkt 3D), "measure" (dwa kliknięcia → pomiar), "none". */
  setTool(t: Tool) {
    this.tool = t;
    this.measureA = null;
    this.ann.endPreview();
    this.renderer.domElement.style.cursor = t === "none" ? "grab" : "crosshair";
    (this.cursor.material as THREE.MeshBasicMaterial).opacity = 0;
  }

  /** Punkt 3D (świat) pod pikselem ekranu: bryła bieżącej panoramy (ściany, podłoga) + meble; w dollhouse — model. */
  pickWorld(clientX: number, clientY: number): number[] | null {
    const r = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    if (this.mode === "pano") this.updateCamera();
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const targets: THREE.Object3D[] = [];
    if (this.mode === "pano") {
      const n = this.sceneId ? this.nodes.get(this.sceneId) : undefined;
      if (n) { n.group.updateMatrixWorld(true); targets.push(n.mesh); }
      if (this.dh) targets.push(...this.dh.furnitureMeshes());
    } else if (this.dh) targets.push(...this.dh.pickables());
    const hit = this.raycaster.intersectObjects(targets, false)[0];
    if (!hit) return null;
    return [hit.point.x, -hit.point.z, hit.point.y];
  }

  /** Testy/automatyzacja: wskazanie po współrzędnych względem kontenera. */
  pickAt(x: number, y: number) {
    const r = this.renderer.domElement.getBoundingClientRect();
    return this.pickWorld(r.left + x, r.top + y);
  }

  /** Stan mebli (diagnostyka/testy): ile siatek i map głębi wczytano, ile błędów. */
  furnitureStatus() {
    return { meshes: this.furnLoaded.size, depth: this.depthTex.size, errors: this.furnErrors, expected: Object.keys(this.furn?.rooms ?? {}).length };
  }

  hasDollhouse() {
    return !!(this.tour.rooms?.length && this.tour.walls?.length && this.tour.wall_rooms?.length);
  }

  private ensureDollhouse(): Dollhouse | null {
    if (this.dh || !this.hasDollhouse()) return this.dh;
    this.dh = new Dollhouse({ rooms: this.tour.rooms!, walls: this.tour.walls!, wall_rooms: this.tour.wall_rooms!,
      lintels: this.tour.lintels ?? [], scenes: this.tour.scenes }, this.hsTex, this.el);
    this.scene.add(this.dh.group);
    for (const [rid, f] of this.furnLoaded) this.dh.setFurniture(rid, f.verts, f.tris);
    for (const [sid, t] of this.depthTex) this.dh.setDepth(sid, t);
    for (const id of this.dh.neededScenes()) {
      const t = this.dhTex.get(id);
      const known = this.tour.scenes[id]?.dh_url;
      if (t) this.dh.setTexture(id, t);
      else if (known) { this.tour.scenes[id].dh_url = undefined; this.setSceneDhUrl(id, known); }
      else this.emit({ type: "need_dh", id });
    }
    return this.dh;
  }

  /** Przełączenie trybu z lotem kamery. */
  async setMode(m: Mode, sceneId?: string) {
    if (this.busy || this.flying) return;
    if (m === "dollhouse" && this.mode === "pano") await this.toDollhouse();
    else if (m === "pano" && this.mode === "dollhouse") await this.toPano(sceneId ?? this.sceneId);
  }

  private orbitPose() {
    const dh = this.dh!;
    const dir = toThree([Math.sin(this.az), Math.cos(this.az), 0]).normalize(); // kierunek patrzenia (poziomo)
    const polar = rad(52), dist = Math.max(dh.radius * 1.9, 4);
    const pos = dh.center.clone().addScaledVector(dir, -dist * Math.sin(polar)).add(new THREE.Vector3(0, dist * Math.cos(polar), 0));
    return { pos, target: dh.center.clone() };
  }

  /** Lot kamery po łuku (krzywa Béziera): ctrl = punkt kontrolny (np. nad punktem startu → „uniesienie”). */
  private fly(from: { pos: THREE.Vector3; target: THREE.Vector3 }, to: { pos: THREE.Vector3; target: THREE.Vector3 },
              ms: number, onT: (t: number) => void, fovTo?: number, ctrl?: THREE.Vector3): Promise<void> {
    this.flying = true;
    const fov0 = this.camera.fov;
    const c = ctrl ?? from.pos.clone().lerp(to.pos, 0.5);
    return new Promise((done) => {
      const t0 = performance.now();
      this.tasks.push((now) => {
        const t = clamp((now - t0) / ms, 0, 1), e = easeInOut(t);
        const p = from.pos.clone().multiplyScalar((1 - e) * (1 - e)).addScaledVector(c, 2 * (1 - e) * e).addScaledVector(to.pos, e * e);
        const tg = from.target.clone().lerp(to.target, e);
        this.camera.position.copy(p);
        this.camera.lookAt(tg);
        if (fovTo) { this.camera.fov = fov0 + (fovTo - fov0) * e; this.camera.updateProjectionMatrix(); }
        onT(t);
        if (t >= 1) { this.flying = false; done(); return true; }
        return false;
      });
    });
  }

  /** Idź do punktu najbliższego miejscu (x, y) w świecie — jak kliknięcie podłogi. */
  async walkTo(x: number, y: number) {
    const l = this.nearestTo([x, y]);
    if (l) await this.goTo(l);
    return l?.to ?? null;
  }

  private async toDollhouse() {
    const dh = this.ensureDollhouse();
    if (!dh) return;
    (this.cursor.material as THREE.MeshBasicMaterial).opacity = 0;
    this.clearHotspots();
    const n = this.sceneId ? this.nodes.get(this.sceneId) : undefined;
    this.updateCamera();
    const from = { pos: this.camera.position.clone(), target: this.camera.position.clone().add(this.camera.getWorldDirection(new THREE.Vector3())) };
    const to = this.orbitPose();
    this.mode = "dollhouse";
    this.onMode?.("dollhouse");
    dh.setOpacity(0);
    const lift = new THREE.Vector3(from.pos.x, to.pos.y, from.pos.z); // najpierw w górę nad punktem
    await this.fly(from, to, 1700, (t) => {
      if (n) n.mesh.material.opacity = 1 - smooth(0.12, 0.5, t);
      dh.setOpacity(smooth(0.08, 0.45, t));
    }, 50, lift);
    if (n) n.group.visible = false;
    this.controls.target.copy(to.target);
    this.controls.enabled = true;
    this.controls.update();
    this.emit({ type: "mode", mode: "dollhouse" });
  }

  private async toPano(id: string | null) {
    if (!id || !this.dh) return;
    const s = this.tour.scenes[id];
    if (!s?.url) { this.emit({ type: "need", id }); }
    this.controls.enabled = false;
    // patrzymy w kierunku, w którym patrzy kamera orbity (poziomo)
    const d = this.camera.getWorldDirection(new THREE.Vector3());
    this.az = Math.atan2(d.x, -d.z);
    this.pitch = 0;
    const eye = this.eyeOf(id);
    const look = eye.clone().add(toThree([Math.sin(this.az), Math.cos(this.az), 0]));
    const from = { pos: this.camera.position.clone(), target: this.controls.target.clone() };
    const tex = s?.url ? await this.texture(id).catch(() => null) : null;
    const n = this.node(id);
    if (tex) { n.mesh.material.map = tex; n.mesh.material.color.set(0xffffff); n.mesh.material.needsUpdate = true; }
    n.mesh.material.opacity = 0;
    n.group.visible = !!tex;
    const prev = this.sceneId;
    this.sceneId = id;
    const above = new THREE.Vector3(eye.x, from.pos.y, eye.z); // zniżenie nad punktem, potem „lądowanie”
    await this.fly(from, { pos: eye, target: look }, 1700, (t) => {
      this.dh!.setOpacity(1 - smooth(0.62, 0.95, t));
      n.mesh.material.opacity = smooth(0.58, 0.9, t);
    }, this.baseFov, above);
    this.showOnly(id);
    this.eye.copy(eye);
    this.mode = "pano";
    this.onMode?.("pano");
    this.buildHotspots();
    this.setState({ status: tex ? "loaded" : "loading", url: s?.url, scene: id });
    if (prev !== id) this.emit({ type: "scene", id });
    this.emit({ type: "mode", mode: "pano" });
    this.preloadNeighbors();
  }

  async showScene(id: string, opts: { yaw?: number; pitch?: number; keepView?: boolean; fadeMs?: number } = {}) {
    const s = this.tour.scenes[id];
    if (!s) return;
    if (this.mode === "dollhouse") { await this.toPano(id); return; }
    const prev = this.sceneId;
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
    if (this.busy) return;
    const yawKeep = this.relYaw();
    this.sceneId = id;
    this.placeCamera(id);
    if (!opts.keepView || prev !== id) {
      this.az = rad(s.heading_deg + (opts.yaw ?? (opts.keepView ? deg(yawKeep) : 0)));
      this.pitch = rad(opts.pitch ?? (opts.keepView ? deg(this.pitch) : 0));
    }
    const n = this.node(id);
    n.mesh.material.map = tex;
    n.mesh.material.color.set(0xffffff);
    n.mesh.material.needsUpdate = true;
    await this.fadeTo(id, opts.fadeMs ?? 250);
    this.buildHotspots();
    this.setState({ status: "loaded", url: s.url, scene: id });
    if (prev !== id) this.emit({ type: "scene", id });
    this.preloadNeighbors();
  }

  /** Przejście: kamera idzie do celu i jednocześnie obraca się w kierunku marszu; obraz przenika w trakcie ruchu. */
  async goTo(link: TourLink) {
    if (this.busy || !this.sceneId) return;
    const A = this.tour.scenes[this.sceneId], B = this.tour.scenes[link.to];
    if (!B) return;
    if (!B.url) {
      this.emit({ type: "need", id: link.to });
      return;
    }
    this.busy = true;
    this.hover = null;
    this.label.style.opacity = "0";
    (this.cursor.material as THREE.MeshBasicMaterial).opacity = 0;
    try {
      const tex = await this.texture(link.to);
      const pa = A.position ?? [0, 0, DEFAULT_H], pb = B.position ?? pa;
      const dist0 = Math.hypot(pb[0] - pa[0], pb[1] - pa[1]);
      const shared = { center: [(pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2], R: Math.max(((A.radius ?? DEFAULT_R) + (B.radius ?? DEFAULT_R)) / 2, dist0 / 2 + 1.0) };
      this.node(this.sceneId, shared);
      const nb = this.node(link.to, shared);
      nb.mesh.material.map = tex;
      nb.mesh.material.color.set(0xffffff);
      nb.mesh.material.needsUpdate = true;
      nb.mesh.material.opacity = 0;
      nb.group.visible = true;
      nb.mesh.renderOrder = 2;
      const na = this.node(this.sceneId);
      na.mesh.renderOrder = 1;

      const p0 = this.eye.clone(), p1 = this.eyeOf(link.to);
      const dist = Math.hypot((B.position?.[0] ?? 0) - (A.position?.[0] ?? 0), (B.position?.[1] ?? 0) - (A.position?.[1] ?? 0));
      // orientacja w świecie bez zmian — sam ruch; czas zależny od odległości
      const T = clamp(600 + dist * 300, 700, 1600);
      this.fadeHotspots(0, 180);
      this.motionLog = [];
      await new Promise<void>((done) => {
        const t0 = performance.now();
        this.tasks.push((now) => {
          const t = clamp((now - t0) / T, 0, 1);
          const m = easeInOut(t);
          this.eye.lerpVectors(p0, p1, m);
          this.motion = { t: m };
          this.motionLog.push(m);
          nb.mesh.material.opacity = smooth(0.38, 0.68, t);
          if (t >= 1) {
            done();
            return true;
          }
          return false;
        });
      });
      this.motion = null;
      // zamiana sceny; z punktu B każda bryła daje ten sam obraz → powrót do własnej bez „przeskoku”
      const prevId = this.sceneId;
      this.sceneId = link.to;
      this.showOnly(link.to);
      this.node(link.to);
      this.node(prevId);
      nb.mesh.material.opacity = 1;
      void prevId;
      this.buildHotspots();
      this.fadeHotspots(1, 250);
      this.setState({ status: "loaded", url: B.url, scene: link.to });
      this.emit({ type: "scene", id: link.to });
      this.preloadNeighbors();
    } catch (e) {
      this.setState({ status: "error", scene: link.to, error: String(e) });
    } finally {
      this.busy = false;
    }
  }

  setView(yawDeg: number, pitchDeg: number, fovDeg?: number) {
    this.az = rad(this.heading() + yawDeg);
    this.pitch = clamp(rad(pitchDeg), -1.55, 1.55);
    if (fovDeg) this.camera.fov = this.baseFov = clamp(fovDeg, 20, 110);
    this.camera.updateProjectionMatrix();
  }

  getView() {
    return { yaw: deg(this.relYaw()), pitch: deg(this.pitch), fov: this.camera.fov, scene: this.sceneId, mode: this.mode };
  }

  hotspotScreen() {
    this.updateCamera();
    return this.hotspots.children.map((h) => {
      const p = h.getWorldPosition(new THREE.Vector3()).project(this.camera);
      const visible = p.z < 1 && Math.abs(p.x) <= 1 && Math.abs(p.y) <= 1;
      return { to: (h.userData.link as TourLink).to, x: ((p.x + 1) / 2) * this.el.clientWidth, y: ((1 - p.y) / 2) * this.el.clientHeight, visible };
    });
  }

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

  // ---------- sceny i bryły ----------
  private heading() {
    return this.sceneId ? this.tour.scenes[this.sceneId]?.heading_deg ?? 0 : 0;
  }

  private relYaw() {
    return wrap(this.az - rad(this.heading()));
  }

  private eyeOf(id: string) {
    const p = this.tour.scenes[id]?.position ?? [0, 0, DEFAULT_H];
    return toThree(p);
  }

  private placeCamera(id: string) {
    this.eye.copy(this.eyeOf(id));
  }

  private hasWalls() {
    return (this.tour.walls?.length ?? 0) > 0;
  }

  private nodeKey(id: string, shared?: { center: number[]; R: number }) {
    const s = this.tour.scenes[id];
    // ze ścianami wszystkie sceny mają tę samą (prawdziwą) geometrię → „wspólna bryła” niepotrzebna
    return JSON.stringify([s.position, s.rotation, s.radius, s.ceiling, this.hasWalls() ? this.tour.walls!.length : shared ?? null]);
  }

  /** shared: wspólna bryła na czas przejścia (środek w świecie + promień) → obie panoramy na tej samej powierzchni. */
  private node(id: string, shared?: { center: number[]; R: number }): Node {
    const key = this.nodeKey(id, shared);
    let n = this.nodes.get(id);
    if (n && n.key === key) return n;
    const s = this.tour.scenes[id];
    const h = s.position?.[2] ?? DEFAULT_H;
    let c: [number, number] = [0, 0];
    let Rr = s.radius ?? DEFAULT_R;
    if (shared && s.position && s.rotation) {
      const R0 = s.rotation;
      const dw = [shared.center[0] - s.position[0], shared.center[1] - s.position[1], 0];
      // świat → ramka panoramy: Rᵀ·dw
      c = [R0[0][0] * dw[0] + R0[1][0] * dw[1], R0[0][1] * dw[0] + R0[1][1] * dw[1]];
      Rr = shared.R;
    }
    const geo = this.hasWalls() && s.position && s.rotation
      ? wallsGeometry(s.position, s.rotation, s.ceiling ?? DEFAULT_CEIL, this.tour.walls!)
      : proxyGeometry(h, Rr, s.ceiling ?? DEFAULT_CEIL, c);
    if (n) {
      // ta sama scena, nowa bryła: podmieniamy geometrię (tekstura i widoczność zostają)
      n.mesh.geometry.dispose();
      n.mesh.geometry = geo;
      n.key = key;
      return n;
    }
    const mat = new THREE.MeshBasicMaterial({ color: 0x222222, transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(geo, mat);
    const group = new THREE.Group();
    group.add(mesh);
    // macierz: S · [R_wp | p] · Sᵀ
    const R = s.rotation ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const p = s.position ?? [0, 0, DEFAULT_H];
    const M = new THREE.Matrix4().set(R[0][0], R[0][1], R[0][2], p[0], R[1][0], R[1][1], R[1][2], p[1], R[2][0], R[2][1], R[2][2], p[2], 0, 0, 0, 1);
    const St = S.clone().transpose();
    group.matrixAutoUpdate = false;
    group.matrix.copy(S.clone().multiply(M).multiply(St));
    group.visible = false;
    this.scene.add(group);
    n = { id, group, mesh, key };
    this.nodes.set(id, n);
    return n;
  }

  private dropNode(id: string) {
    const n = this.nodes.get(id);
    if (!n) return;
    this.scene.remove(n.group);
    n.mesh.geometry.dispose();
    n.mesh.material.dispose();
    this.nodes.delete(id);
  }

  private showOnly(id: string) {
    for (const [nid, n] of this.nodes) {
      n.group.visible = nid === id;
      n.mesh.renderOrder = 1;
    }
  }

  private fadeTo(id: string, ms: number): Promise<void> {
    const n = this.node(id);
    const others = [...this.nodes.values()].filter((o) => o.id !== id && o.group.visible);
    n.group.visible = true;
    n.mesh.renderOrder = 2;
    if (!others.length || ms <= 0) {
      this.showOnly(id);
      n.mesh.material.opacity = 1;
      return Promise.resolve();
    }
    n.mesh.material.opacity = 0;
    return new Promise((done) => {
      const t0 = performance.now();
      this.tasks.push((now) => {
        const t = clamp((now - t0) / ms, 0, 1);
        n.mesh.material.opacity = easeInOut(t);
        if (t >= 1) {
          this.showOnly(id);
          done();
          return true;
        }
        return false;
      });
    });
  }

  private async upgrade(id: string, url: string) {
    try {
      const tex = await this.texture(id);
      if (this.sceneId !== id || this.tour.scenes[id]?.url !== url || this.busy) return;
      const n = this.node(id);
      const old = n.mesh.material.map;
      if (old === tex) return;
      // druga kopia z nową teksturą nad starą → płynna podmiana
      const ghost = new THREE.Mesh(n.mesh.geometry, n.mesh.material.clone());
      ghost.material.map = tex;
      ghost.material.opacity = 0;
      ghost.renderOrder = 3;
      n.group.add(ghost);
      const t0 = performance.now();
      this.tasks.push((now) => {
        const t = clamp((now - t0) / 200, 0, 1);
        ghost.material.opacity = t;
        if (t >= 1) {
          n.mesh.material.map = tex;
          n.mesh.material.needsUpdate = true;
          n.group.remove(ghost);
          ghost.material.dispose();
          return true;
        }
        return false;
      });
      this.setState({ status: "loaded", url, scene: id });
    } catch {
      /* zostaje dotychczasowa tekstura */
    }
  }

  // ---------- tekstury ----------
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
    const p = new THREE.TextureLoader().loadAsync(s.url!).then(
      (tex) => {
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
        this.renderer.initTexture(tex); // upload do GPU zawczasu → brak „mrugnięcia”
        const prev = this.textures.get(id);
        if (prev && !this.inUse(prev.tex)) prev.tex.dispose();
        this.textures.set(id, { url: s.url!, tex });
        this.loading.delete(key);
        this.evict();
        return tex;
      },
      (e) => {
        this.loading.delete(key);
        throw e;
      },
    );
    this.loading.set(key, p);
    return p;
  }

  private inUse(t: THREE.Texture) {
    for (const n of this.nodes.values()) if (n.mesh.material.map === t) return true;
    return false;
  }

  private evict() {
    if (this.textures.size <= 8) return;
    const keep = new Set<string>(this.sceneId ? [this.sceneId, ...(this.tour.scenes[this.sceneId]?.links.map((l) => l.to) ?? [])] : []);
    for (const [id, v] of this.textures) {
      if (keep.has(id) || this.inUse(v.tex)) continue;
      v.tex.dispose();
      this.textures.delete(id);
      const n = this.nodes.get(id);
      if (n && !n.group.visible) this.dropNode(id);
    }
  }

  private preloadNeighbors() {
    const s = this.sceneId && this.tour.scenes[this.sceneId];
    if (!s) return;
    // najbliższe widoczne (maks. 5) — dalsze doczytają się na żądanie
    for (const l of this.visibleLinks().sort((a, b) => a.distance - b.distance).slice(0, 5)) {
      if (this.tour.scenes[l.to]?.url) this.texture(l.to).catch(() => undefined);
      else this.emit({ type: "need", id: l.to });
    }
  }

  // ---------- hotspoty ----------
  private clearHotspots() {
    for (const h of [...this.hotspots.children]) {
      this.hotspots.remove(h);
      ((h as THREE.Mesh).material as THREE.Material).dispose();
      (h as THREE.Mesh).geometry.dispose();
    }
    this.hover = null;
    this.label.style.opacity = "0";
  }

  /** Odcinek A→B (2D) nie przecina żadnej ściany (otwory drzwi są przerwami w ścianach). */
  private lineOfSight(a: number[], b: number[]) {
    for (const w of this.tour.walls ?? []) {
      const r = [b[0] - a[0], b[1] - a[1]], e = [w[2] - w[0], w[3] - w[1]];
      const den = r[0] * e[1] - r[1] * e[0];
      if (Math.abs(den) < 1e-12) continue;
      const q = [w[0] - a[0], w[1] - a[1]];
      const t = (q[0] * e[1] - q[1] * e[0]) / den, u = (q[0] * r[1] - q[1] * r[0]) / den;
      if (t > 0.02 && t < 0.98 && u >= 0 && u <= 1) return false;
    }
    return true;
  }

  /** Hotspoty: ze ścianami — wszystkie sceny widoczne z bieżącego punktu (≤ 9 m); bez — linki spaceru. */
  private visibleLinks(): TourLink[] {
    const s = this.sceneId ? this.tour.scenes[this.sceneId] : null;
    if (!s) return [];
    if (!this.hasWalls() || !s.position) return s.links;
    const out: TourLink[] = [];
    for (const [id, b] of Object.entries(this.tour.scenes)) {
      if (id === this.sceneId || b.hidden || !b.position) continue;
      const d = Math.hypot(b.position[0] - s.position[0], b.position[1] - s.position[1]);
      if (d < 0.15 || d > 9) continue;
      if (this.lineOfSight(s.position, b.position)) out.push({ to: id, distance: d });
    }
    return out;
  }

  private buildHotspots() {
    this.clearHotspots();
    const s = this.sceneId && this.tour.scenes[this.sceneId];
    if (!s) return;
    for (const l of this.visibleLinks()) {
      const b = this.tour.scenes[l.to];
      let p: THREE.Vector3;
      if (b?.position) p = toThree([b.position[0], b.position[1], 0.004]);
      else if (l.vec) p = this.eye.clone().add(toThree(l.vec)); // bez pozy: wektor w ramce (zgodność)
      else continue;
      const r = clamp(0.1 + l.distance * 0.02, 0.11, 0.17);
      const m = new THREE.Mesh(
        new THREE.CircleGeometry(r, 48),
        new THREE.MeshBasicMaterial({ map: this.hsTex, transparent: true, depthTest: false, depthWrite: false, opacity: 0.85 }),
      );
      m.position.copy(p);
      m.rotation.x = -Math.PI / 2;
      m.userData.link = l;
      m.renderOrder = 10;
      this.hotspots.add(m);
    }
  }

  private fadeHotspots(target: number, ms: number) {
    const mats = this.hotspots.children.map((h) => (h as THREE.Mesh).material as THREE.MeshBasicMaterial);
    const from = mats.map((m) => m.opacity);
    const t0 = performance.now();
    this.hotspots.userData.fading = true;
    this.tasks.push((now) => {
      const t = clamp((now - t0) / ms, 0, 1);
      mats.forEach((m, i) => (m.opacity = from[i] + (target * 0.85 - from[i]) * t));
      if (t >= 1) this.hotspots.userData.fading = false;
      return t >= 1;
    });
  }

  // ---------- render ----------
  private resize() {
    const w = this.el.clientWidth || 1, h = this.el.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private updateCamera() {
    const cp = Math.cos(this.pitch);
    const dir = toThree([Math.sin(this.az) * cp, Math.cos(this.az) * cp, Math.sin(this.pitch)]);
    this.camera.position.copy(this.eye);
    this.camera.lookAt(this.eye.clone().add(dir));
    this.camera.updateMatrixWorld();
  }

  private frame(now: number) {
    this.tasks = this.tasks.filter((f) => !f(now));
    if (this.mode === "dollhouse" && !this.flying) this.controls.update();
    if (this.dh) this.dh.updateLabels(this.camera, this.el.clientWidth, this.el.clientHeight);
    const eyeW = [this.eye.x, -this.eye.z];
    this.ann.update(this.camera, this.el.clientWidth, this.el.clientHeight, (w) =>
      this.mode === "dollhouse" || (!this.busy && Math.hypot(w[0] - eyeW[0], w[1] - eyeW[1]) < 9 && this.lineOfSight(eyeW, [w[0], w[1]])));
    if (!this.busy && !this.hotspots.userData.fading)
      for (const h of this.hotspots.children) {
        const mat = (h as THREE.Mesh).material as THREE.MeshBasicMaterial;
        const target = h === this.hover ? 1.0 : 0.85;
        mat.opacity += (target - mat.opacity) * 0.2;
        const sc = h === this.hover ? 1.15 + 0.04 * Math.sin(now / 180) : 1;
        h.scale.setScalar(h.scale.x + (sc - h.scale.x) * 0.2);
      }
    this.render();
  }

  private render() {
    if (this.mode === "pano" && !this.flying) this.updateCamera();
    this.renderer.render(this.scene, this.camera);
  }

  /** Punkt świata (x, y) na podłodze, który wskazuje kursor: przecięcie z bryłą bieżącej panoramy. */
  private floorTarget(e: PointerEvent): number[] | null {
    const n = this.sceneId ? this.nodes.get(this.sceneId) : undefined;
    if (!n) return null;
    const r = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.updateCamera();
    this.raycaster.setFromCamera(this.pointer, this.camera);
    n.group.updateMatrixWorld(true);
    const hit = this.raycaster.intersectObject(n.mesh, false)[0];
    if (!hit) return null;
    const w = [hit.point.x, -hit.point.z, hit.point.y]; // three → świat
    const eye = [this.eye.x, -this.eye.z];
    if (w[2] > 0.1) {
      // ściana / mebel: punkt na podłodze 30 cm przed nim (w stronę kamery)
      const dx = eye[0] - w[0], dy = eye[1] - w[1], d = Math.hypot(dx, dy) || 1;
      return [w[0] + (dx / d) * Math.min(0.3, d), w[1] + (dy / d) * Math.min(0.3, d)];
    }
    return [w[0], w[1]];
  }

  /** Najbliższy widoczny punkt spaceru do wskazanego miejsca (bez bieżącego). */
  private nearestTo(p: number[]): TourLink | null {
    let best: TourLink | null = null, bd = Infinity;
    for (const l of this.visibleLinks()) {
      const b = this.tour.scenes[l.to]?.position;
      if (!b) continue;
      const d = Math.hypot(b[0] - p[0], b[1] - p[1]);
      if (d < bd) { bd = d; best = l; }
    }
    // bliżej własnych stóp niż jakiegokolwiek punktu → zostajemy
    const cur = this.sceneId ? this.tour.scenes[this.sceneId]?.position : null;
    if (cur && Math.hypot(cur[0] - p[0], cur[1] - p[1]) < bd) return null;
    return best;
  }

  private annPick(e: PointerEvent): THREE.Object3D | null {
    const r = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.updateCamera();
    this.raycaster.setFromCamera(this.pointer, this.camera);
    return this.raycaster.intersectObjects(this.ann.pointSprites().filter((o) => o.visible), false)[0]?.object ?? null;
  }

  private pick(e: PointerEvent): THREE.Object3D | null {
    const r = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.updateCamera();
    this.raycaster.setFromCamera(this.pointer, this.camera);
    return this.raycaster.intersectObjects(this.hotspots.children, false)[0]?.object ?? null;
  }

  private bindInput() {
    const c = this.renderer.domElement;
    let drag: { x: number; y: number; moved: number } | null = null;
    let dhDown: { x: number; y: number } | null = null;
    c.addEventListener("pointerdown", (e) => {
      if (this.mode !== "pano") { dhDown = { x: e.clientX, y: e.clientY }; return; }
      drag = { x: e.clientX, y: e.clientY, moved: 0 };
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener("pointerup", (e) => {
      const clickish = (drag && drag.moved < 6) || (dhDown && Math.hypot(e.clientX - dhDown.x, e.clientY - dhDown.y) < 6);
      if (this.tool !== "none" && clickish && !this.flying && !this.busy) {
        const p = this.pickWorld(e.clientX, e.clientY);
        drag = null; dhDown = null;
        if (!p) return;
        if (this.tool === "pick") {
          this.setTool("none");
          this.emit({ type: "pick", p, scene: this.sceneId, mode: this.mode });
        } else if (!this.measureA) {
          this.measureA = p;
          this.ann.startPreview(p);
        } else {
          const a = this.measureA;
          this.setTool("none");
          this.emit({ type: "measure", a, b: p, scene: this.sceneId });
        }
        return;
      }
      if (this.mode === "pano" && drag && drag.moved < 6 && !this.busy) {
        const hp = this.annPick(e);
        if (hp) { this.ann.openCard(hp.userData.point); drag = null; return; }
      }
      if (this.mode !== "pano") {
        if (dhDown && Math.hypot(e.clientX - dhDown.x, e.clientY - dhDown.y) < 6 && this.dh && !this.flying) {
          const r = c.getBoundingClientRect();
          this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
          this.raycaster.setFromCamera(this.pointer, this.camera);
          const hit = this.raycaster.intersectObjects(this.dh.markers.children, false)[0];
          if (hit) void this.toPano(hit.object.userData.scene as string);
        }
        dhDown = null;
        return;
      }
      if (drag && drag.moved < 6 && !this.busy) {
        const h = this.pick(e);
        if (h) void this.goTo(h.userData.link as TourLink);
        else {
          const p = this.floorTarget(e);
          const l = p ? this.nearestTo(p) : null;
          if (l) void this.goTo(l);
        }
      }
      drag = null;
    });
    c.addEventListener("pointermove", (e) => {
      if (this.tool === "measure" && this.measureA && !drag) this.ann.updatePreview(this.pickWorld(e.clientX, e.clientY));
      if (this.tool !== "none" && !drag) return;
      if (this.mode !== "pano") {
        if (!this.dh || this.flying) return;
        const r = c.getBoundingClientRect();
        this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
        this.raycaster.setFromCamera(this.pointer, this.camera);
        const hit = this.raycaster.intersectObjects(this.dh.markers.children, false)[0];
        c.style.cursor = hit ? "pointer" : "grab";
        if (hit) {
          const id = hit.object.userData.scene as string;
          this.label.textContent = this.tour.scenes[id]?.name ?? id;
          this.label.style.opacity = "1";
          this.label.style.transform = `translate(${e.clientX - r.left + 14}px, ${e.clientY - r.top - 30}px)`;
        } else this.label.style.opacity = "0";
        return;
      }
      if (drag && !this.busy) {
        const k = rad(this.camera.fov) / this.el.clientHeight;
        this.az -= (e.clientX - drag.x) * k;
        this.pitch = clamp(this.pitch + (e.clientY - drag.y) * k, -1.55, 1.55);
        drag.moved += Math.abs(e.clientX - drag.x) + Math.abs(e.clientY - drag.y);
        drag.x = e.clientX;
        drag.y = e.clientY;
      }
      let h = drag || this.busy ? null : this.pick(e);
      if (!h && !drag && !this.busy) {
        const p = this.floorTarget(e);
        this.aim = p ? this.nearestTo(p) : null;
        const cm = this.cursor.material as THREE.MeshBasicMaterial;
        if (p) { this.cursor.position.copy(toThree([p[0], p[1], 0.006])); cm.opacity = this.aim ? 0.55 : 0.25; }
        else cm.opacity = 0;
        if (this.aim) h = this.hotspots.children.find((x) => (x.userData.link as TourLink).to === this.aim!.to) ?? null;
      } else (this.cursor.material as THREE.MeshBasicMaterial).opacity = 0;
      if (h !== this.hover) {
        this.hover = h;
        c.style.cursor = h ? "pointer" : "grab";
        if (h) {
          const l = h.userData.link as TourLink;
          void l;
          const name = this.tour.scenes[l.to]?.name ?? l.to;
          this.label.textContent = `${name} · ${l.distance.toFixed(1).replace(".", ",")} m`;
          this.label.style.opacity = "1";
        } else this.label.style.opacity = "0";
      }
      if (h) {
        const r = c.getBoundingClientRect();
        this.label.style.transform = `translate(${e.clientX - r.left + 14}px, ${e.clientY - r.top - 30}px)`;
      }
    });
    c.addEventListener("wheel", (e) => {
      if (this.mode !== "pano") return; // zoom w dollhouse: OrbitControls
      e.preventDefault();
      if (this.busy) return;
      this.camera.fov = this.baseFov = clamp(this.camera.fov + e.deltaY * 0.05, 20, 110);
      this.camera.updateProjectionMatrix();
    }, { passive: false });
  }
}
