import * as THREE from "three";

export type DhRoom = { id: string; name?: string; polygon: number[][]; ceiling: number; area?: number; scenes: string[]; tex_cams?: string[] };
export type DhScene = { position?: number[]; rotation?: number[][]; hidden?: boolean; name?: string };
export type DhInput = {
  rooms: DhRoom[];
  walls: number[][]; // [x1,y1,x2,y2,ceil]
  wall_rooms: string[];
  lintels: number[][]; // [x1,y1,x2,y2,z0,z1,roomId]
  scenes: Record<string, DhScene>;
};

const MAX_CAMS = 4;
/** świat (x, y, z↑) → three (x, z, −y) */
const T = (x: number, y: number, z: number) => new THREE.Vector3(x, z, -y);

const VERT = /* glsl */ `
varying vec3 vW;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vW = vec3(wp.x, -wp.z, wp.y); // three → świat (z↑)
  gl_Position = projectionMatrix * viewMatrix * wp;
}`;

const FRAG = /* glsl */ `
uniform sampler2D uTex0; uniform sampler2D uTex1; uniform sampler2D uTex2; uniform sampler2D uTex3;
uniform sampler2D uDep0; uniform sampler2D uDep1; uniform sampler2D uDep2; uniform sampler2D uDep3;
uniform float uHasDep[${MAX_CAMS}];
uniform vec3 uCam[${MAX_CAMS}];
uniform mat3 uRt[${MAX_CAMS}];   // panorama ← świat
uniform float uOn[${MAX_CAMS}];  // 1 = tekstura wczytana
uniform float uOpacity;
uniform vec3 uFallback;
varying vec3 vW;

vec4 samplePano(sampler2D t, sampler2D dep, float hasDep, vec3 c, mat3 Rt, out float w) {
  vec3 d = Rt * (vW - c);
  float r = max(length(d), 1e-4);
  float yaw = atan(d.x, d.y);
  float pitch = asin(clamp(d.z / r, -1.0, 1.0));
  vec2 uv = vec2(yaw / 6.2831853 + 0.5, 0.5 + pitch / 3.1415926);
  // szew u=0/1: gradient z ciągłej wersji współrzędnej → bez linii od mipmap
  vec2 uv2 = vec2(fract(uv.x + 0.5), uv.y);
  vec2 dx = dFdx(uv), dy = dFdy(uv), dx2 = dFdx(uv2), dy2 = dFdy(uv2);
  if (abs(dx2.x) + abs(dy2.x) < abs(dx.x) + abs(dy.x)) { dx.x = dx2.x; dy.x = dy2.x; }
  // waga: zdecydowanie najbliższa kamera (mniej podwójnych obrazów mebli); okolice nadiru (statyw) wygaszone
  float q = 1.0 / (r + 0.15);
  w = q * q * q * q * q * q * (0.002 + smoothstep(-1.36, -1.05, pitch));
  // test zasłonięcia: kamera widzi ten punkt tylko, jeśli nic nie stoi bliżej na tym promieniu
  if (hasDep > 0.5) {
    float dm = texture(dep, uv).r;
    if (r > dm + 0.06 + 0.03 * r) w *= 0.0005;
  }
  return textureGrad(t, uv, dx, dy);
}

void main() {
  vec3 acc = vec3(0.0); float ws = 0.0; float w;
  vec4 c;
  if (uOn[0] > 0.5) { c = samplePano(uTex0, uDep0, uHasDep[0], uCam[0], uRt[0], w); acc += c.rgb * w; ws += w; }
  if (uOn[1] > 0.5) { c = samplePano(uTex1, uDep1, uHasDep[1], uCam[1], uRt[1], w); acc += c.rgb * w; ws += w; }
  if (uOn[2] > 0.5) { c = samplePano(uTex2, uDep2, uHasDep[2], uCam[2], uRt[2], w); acc += c.rgb * w; ws += w; }
  if (uOn[3] > 0.5) { c = samplePano(uTex3, uDep3, uHasDep[3], uCam[3], uRt[3], w); acc += c.rgb * w; ws += w; }
  vec3 col = ws > 0.0 ? acc / ws : uFallback;
  gl_FragColor = vec4(col, uOpacity);
  #include <colorspace_fragment>
}`;

/** Wybór do 4 kamer pokoju: najdalsze punkty (dobre pokrycie). */
function pickCams(ids: string[], scenes: Record<string, DhScene>): string[] {
  const ok = ids.filter((i) => scenes[i]?.position && scenes[i]?.rotation && !scenes[i]?.hidden);
  if (ok.length <= MAX_CAMS) return ok;
  const c = ok.map((i) => scenes[i].position!);
  const mean = [c.reduce((a, p) => a + p[0], 0) / c.length, c.reduce((a, p) => a + p[1], 0) / c.length];
  let first = 0, best = Infinity;
  c.forEach((p, k) => { const d = Math.hypot(p[0] - mean[0], p[1] - mean[1]); if (d < best) { best = d; first = k; } });
  const pick = [first];
  while (pick.length < MAX_CAMS) {
    let bi = -1, bd = -1;
    c.forEach((p, k) => {
      if (pick.includes(k)) return;
      const d = Math.min(...pick.map((j) => Math.hypot(p[0] - c[j][0], p[1] - c[j][1])));
      if (d > bd) { bd = d; bi = k; }
    });
    pick.push(bi);
  }
  return pick.map((k) => ok[k]);
}

export class Dollhouse {
  readonly group = new THREE.Group();
  readonly markers = new THREE.Group();
  readonly center = new THREE.Vector3();
  readonly radius: number;
  private mats: THREE.ShaderMaterial[] = [];
  private roomCams = new Map<string, string[]>();
  private roomMat = new Map<string, THREE.ShaderMaterial>();
  private furniture = new Map<string, THREE.Mesh>();
  private lines: THREE.LineSegments;
  labels: { el: HTMLDivElement; p: THREE.Vector3 }[] = [];

  constructor(private data: DhInput, markerTex: THREE.Texture, private labelHost: HTMLElement) {
    const blank = new THREE.DataTexture(new Uint8Array([200, 200, 200, 255]), 1, 1);
    blank.needsUpdate = true;
    const byRoom = new Map<string, THREE.ShaderMaterial>();
    const box = new THREE.Box3();
    for (const r of data.rooms) {
      const cams = r.tex_cams?.length ? r.tex_cams.slice(0, MAX_CAMS) : pickCams(r.scenes, data.scenes);
      this.roomCams.set(r.id, cams);
      const uCam: THREE.Vector3[] = [], uRt: THREE.Matrix3[] = [], uOn: number[] = [];
      for (let k = 0; k < MAX_CAMS; k++) {
        const s = data.scenes[cams[k]];
        const p = s?.position ?? [0, 0, 0];
        const R = s?.rotation ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        uCam.push(new THREE.Vector3(p[0], p[1], p[2]));
        // Rᵀ (świat → panorama); Matrix3.set przyjmuje wierszami
        uRt.push(new THREE.Matrix3().set(R[0][0], R[1][0], R[2][0], R[0][1], R[1][1], R[2][1], R[0][2], R[1][2], R[2][2]));
        uOn.push(0);
      }
      const m = new THREE.ShaderMaterial({
        vertexShader: VERT, fragmentShader: FRAG, transparent: true, side: THREE.FrontSide,
        uniforms: {
          uTex0: { value: blank }, uTex1: { value: blank }, uTex2: { value: blank }, uTex3: { value: blank },
          uDep0: { value: blank }, uDep1: { value: blank }, uDep2: { value: blank }, uDep3: { value: blank },
          uHasDep: { value: [0, 0, 0, 0] },
          uCam: { value: uCam }, uRt: { value: uRt }, uOn: { value: uOn }, uOpacity: { value: 1 },
          uFallback: { value: new THREE.Color(0xd9d6d0) },
        },
      });
      byRoom.set(r.id, m);
      this.roomMat.set(r.id, m);
      this.mats.push(m);
      // podłoga (wielokąt CCW w świecie → kształt XY; obrót do płaszczyzny XZ three, normalna w górę)
      const shape = new THREE.Shape(r.polygon.map((v) => new THREE.Vector2(v[0], v[1])));
      const fg = new THREE.ShapeGeometry(shape);
      fg.rotateX(-Math.PI / 2); // (x, y, 0) → (x, 0, −y)
      this.group.add(new THREE.Mesh(fg, m));
      for (const v of r.polygon) box.expandByPoint(T(v[0], v[1], 0)), box.expandByPoint(T(v[0], v[1], r.ceiling));
    }
    // ściany: normalna do wnętrza (lewa strona krawędzi CCW) → przednia ściana widoczna od środka pokoju,
    // ściany zwrócone do kamery z zewnątrz są automatycznie odrzucane (cutaway)
    const quad = (x1: number, y1: number, x2: number, y2: number, z0: number, z1: number, m: THREE.Material) => {
      const g = new THREE.BufferGeometry();
      const a = T(x1, y1, z0), b = T(x2, y2, z0), c = T(x2, y2, z1), d = T(x1, y1, z1);
      g.setAttribute("position", new THREE.Float32BufferAttribute([...a.toArray(), ...b.toArray(), ...c.toArray(), ...d.toArray()], 3));
      g.setIndex([0, 2, 1, 0, 3, 2]); // CCW patrząc od wnętrza (lewa strona a→b)
      this.group.add(new THREE.Mesh(g, m));
    };
    const linePts: number[] = [];
    data.walls.forEach((w, i) => {
      const m = byRoom.get(data.wall_rooms[i]);
      if (!m) return;
      quad(w[0], w[1], w[2], w[3], 0, w[4], m);
      linePts.push(...T(w[0], w[1], w[4]).toArray(), ...T(w[2], w[3], w[4]).toArray());
    });
    for (const l of data.lintels) {
      const m = byRoom.get(String(l[6]));
      if (m) quad(l[0], l[1], l[2], l[3], l[4], l[5], m);
      linePts.push(...T(l[0], l[1], l[5]).toArray(), ...T(l[2], l[3], l[5]).toArray());
    }
    // korona ścian: cienka linia → czytelny, „architektoniczny” wygląd
    const lg = new THREE.BufferGeometry();
    lg.setAttribute("position", new THREE.Float32BufferAttribute(linePts, 3));
    this.lines = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0x2b2f36, transparent: true }));
    this.group.add(this.lines);
    // znaczniki punktów spaceru
    for (const [id, s] of Object.entries(data.scenes)) {
      if (s.hidden || !s.position) continue;
      const mk = new THREE.Mesh(new THREE.CircleGeometry(0.16, 40),
        new THREE.MeshBasicMaterial({ map: markerTex, transparent: true, depthTest: false, depthWrite: false }));
      mk.rotation.x = -Math.PI / 2;
      mk.position.copy(T(s.position[0], s.position[1], 0.02));
      mk.userData.scene = id;
      mk.renderOrder = 20;
      this.markers.add(mk);
    }
    this.group.add(this.markers);
    box.getCenter(this.center);
    this.center.y = 0;
    this.radius = box.getSize(new THREE.Vector3()).length() / 2;
    // etykiety pomieszczeń
    for (const r of data.rooms) {
      const el = document.createElement("div");
      el.className = "yls-room";
      el.innerHTML = `<b>${r.name ?? r.id}</b>${r.area ? `<span>${r.area.toFixed(1).replace(".", ",")} m²</span>` : ""}`;
      labelHost.appendChild(el);
      const c = r.polygon.reduce((a, v) => [a[0] + v[0] / r.polygon.length, a[1] + v[1] / r.polygon.length], [0, 0]);
      this.labels.push({ el, p: T(c[0], c[1], 0.05) });
    }
    this.group.visible = false;
  }

  /** Sceny, których tekstur potrzebuje dollhouse. */
  neededScenes(): string[] {
    return [...new Set([...this.roomCams.values()].flat())];
  }

  setTexture(sceneId: string, tex: THREE.Texture) {
    this.data.rooms.forEach((r, ri) => {
      const cams = this.roomCams.get(r.id) ?? [];
      const k = cams.indexOf(sceneId);
      if (k < 0) return;
      const u = this.mats[ri].uniforms;
      u[`uTex${k}`].value = tex;
      u.uOn.value[k] = 1;
    });
  }

  /** Siatka mebli pokoju (wierzchołki świata, trójkąty CCW z góry) — ten sam materiał co pokój. */
  setFurniture(roomId: string, verts: Float32Array, tris: Uint32Array) {
    const m = this.roomMat.get(roomId);
    if (!m) return;
    this.furniture.get(roomId)?.geometry.dispose();
    const p = new Float32Array(verts.length);
    for (let i = 0; i < verts.length; i += 3) { p[i] = verts[i]; p[i + 1] = verts[i + 2]; p[i + 2] = -verts[i + 1]; }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    g.setIndex(new THREE.BufferAttribute(tris, 1));
    const old = this.furniture.get(roomId);
    if (old) this.group.remove(old);
    const mesh = new THREE.Mesh(g, m);
    this.furniture.set(roomId, mesh);
    this.group.add(mesh);
  }

  furnitureMeshes(): THREE.Object3D[] {
    return [...this.furniture.values()];
  }

  pickables(): THREE.Object3D[] {
    return this.group.children.filter((o) => (o as THREE.Mesh).isMesh && o !== this.lines && !this.markers.children.includes(o));
  }

  setDepth(sceneId: string, tex: THREE.Texture) {
    this.data.rooms.forEach((r, ri) => {
      const k = (this.roomCams.get(r.id) ?? []).indexOf(sceneId);
      if (k < 0) return;
      const u = this.mats[ri].uniforms;
      u[`uDep${k}`].value = tex;
      u.uHasDep.value[k] = 1;
    });
  }

  setOpacity(a: number) {
    for (const m of this.mats) {
      m.uniforms.uOpacity.value = a;
      m.depthWrite = a > 0.98;
    }
    (this.lines.material as THREE.LineBasicMaterial).opacity = a;
    for (const mk of this.markers.children) ((mk as THREE.Mesh).material as THREE.MeshBasicMaterial).opacity = a;
    for (const l of this.labels) l.el.style.opacity = String(a);
    this.group.visible = a > 0.001;
  }

  updateLabels(cam: THREE.Camera, w: number, h: number) {
    for (const l of this.labels) {
      const p = l.p.clone().project(cam);
      const vis = this.group.visible && p.z < 1;
      l.el.style.display = vis ? "block" : "none";
      if (vis) l.el.style.transform = `translate(-50%, -50%) translate(${((p.x + 1) / 2) * w}px, ${((1 - p.y) / 2) * h}px)`;
    }
  }

  dispose() {
    this.group.traverse((o) => {
      const m = o as THREE.Mesh;
      m.geometry?.dispose();
    });
    for (const l of this.labels) l.el.remove();
  }
}
