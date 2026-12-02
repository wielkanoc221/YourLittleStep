import * as THREE from "three";

export type InfoPoint = { id: string; pos: number[]; title: string; text?: string };
export type Measure = { id: string; a: number[]; b: number[]; length_m?: number };
export type AnnotationData = { points: InfoPoint[]; measures: Measure[] };

/** świat (x, y, z↑) → three (x, z, −y) */
export const toThreeW = (v: number[]) => new THREE.Vector3(v[0], v[2], -v[1]);
export const fmtM = (m: number) => `${m.toFixed(2).replace(".", ",")} m`;

function iconTexture(): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d")!;
  g.fillStyle = "rgba(17,19,24,.82)";
  g.beginPath(); g.arc(64, 64, 60, 0, Math.PI * 2); g.fill();
  g.strokeStyle = "rgba(255,255,255,.95)"; g.lineWidth = 6;
  g.beginPath(); g.arc(64, 64, 54, 0, Math.PI * 2); g.stroke();
  g.fillStyle = "#fff"; g.font = "600 70px system-ui, Segoe UI, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText("i", 64, 70);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function dotTexture(): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d")!;
  g.fillStyle = "#fff"; g.beginPath(); g.arc(32, 32, 26, 0, Math.PI * 2); g.fill();
  g.strokeStyle = "rgba(17,19,24,.8)"; g.lineWidth = 8; g.stroke();
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** Punkty informacyjne i pomiary w świecie 3D + etykiety HTML. */
export class Annotations {
  readonly group = new THREE.Group();
  private icon = iconTexture();
  private dot = dotTexture();
  private labels: { el: HTMLDivElement; p: THREE.Vector3; world: number[]; kind: "measure" | "point"; obj?: THREE.Object3D }[] = [];
  private preview: { line: THREE.Line; dotA: THREE.Sprite; dotB: THREE.Sprite; el: HTMLDivElement } | null = null;
  card: HTMLDivElement;

  constructor(private host: HTMLElement) {
    this.group.renderOrder = 30;
    this.card = document.createElement("div");
    this.card.className = "yls-card";
    this.card.style.display = "none";
    host.appendChild(this.card);
    this.card.addEventListener("click", (e) => { if ((e.target as HTMLElement).dataset.close !== undefined) this.closeCard(); });
  }

  private sprite(tex: THREE.Texture, size: number) {
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, depthWrite: false, sizeAttenuation: false, transparent: true }));
    s.scale.set(size, size, 1);
    s.renderOrder = 31;
    return s;
  }

  private label(cls: string, html: string) {
    const el = document.createElement("div");
    el.className = cls;
    el.innerHTML = html;
    this.host.appendChild(el);
    return el;
  }

  set(data: AnnotationData | undefined) {
    this.clear();
    for (const p of data?.points ?? []) {
      const s = this.sprite(this.icon, 0.042);
      s.position.copy(toThreeW(p.pos));
      s.userData.point = p;
      this.group.add(s);
      this.labels.push({ el: this.label("yls-ptlabel", escapeHtml(p.title)), p: s.position.clone(), world: p.pos, kind: "point", obj: s });
    }
    for (const m of data?.measures ?? []) {
      const a = toThreeW(m.a), b = toThreeW(m.b);
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]),
        new THREE.LineBasicMaterial({ color: 0xffffff, depthTest: false, transparent: true }));
      line.renderOrder = 30;
      const da = this.sprite(this.dot, 0.016), db = this.sprite(this.dot, 0.016);
      da.position.copy(a); db.position.copy(b);
      this.group.add(line, da, db);
      const len = m.length_m ?? Math.hypot(m.a[0] - m.b[0], m.a[1] - m.b[1], m.a[2] - m.b[2]);
      const mid = [(m.a[0] + m.b[0]) / 2, (m.a[1] + m.b[1]) / 2, (m.a[2] + m.b[2]) / 2];
      this.labels.push({ el: this.label("yls-mlabel", fmtM(len)), p: a.clone().lerp(b, 0.5), world: mid, kind: "measure" });
    }
  }

  clear() {
    for (const o of [...this.group.children]) {
      this.group.remove(o);
      (o as THREE.Mesh).geometry?.dispose?.();
    }
    for (const l of this.labels) l.el.remove();
    this.labels = [];
    this.endPreview();
  }

  pointSprites() {
    return this.group.children.filter((o) => o.userData.point);
  }

  openCard(p: InfoPoint) {
    this.card.innerHTML = `<button class="yls-card-x" data-close aria-label="Zamknij">×</button><b>${escapeHtml(p.title)}</b>${p.text ? `<p>${escapeHtml(p.text)}</p>` : ""}`;
    this.card.style.display = "block";
  }

  closeCard() {
    this.card.style.display = "none";
  }

  /** Podgląd pomiaru na żywo (punkt A ustalony, B pod kursorem). */
  startPreview(a: number[]) {
    this.endPreview();
    const A = toThreeW(a);
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([A, A.clone()]),
      new THREE.LineDashedMaterial({ color: 0xffffff, dashSize: 0.05, gapSize: 0.03, depthTest: false, transparent: true }));
    line.renderOrder = 32;
    const dotA = this.sprite(this.dot, 0.016), dotB = this.sprite(this.dot, 0.016);
    dotA.position.copy(A); dotB.position.copy(A);
    this.group.add(line, dotA, dotB);
    this.preview = { line, dotA, dotB, el: this.label("yls-mlabel live", "") };
    this.preview.el.dataset.a = JSON.stringify(a);
  }

  updatePreview(b: number[] | null) {
    if (!this.preview) return;
    const a = JSON.parse(this.preview.el.dataset.a!);
    if (!b) { this.preview.el.style.opacity = "0"; return; }
    const A = toThreeW(a), B = toThreeW(b);
    this.preview.line.geometry.setFromPoints([A, B]);
    this.preview.line.computeLineDistances();
    this.preview.dotB.position.copy(B);
    this.preview.el.textContent = fmtM(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]));
    this.preview.el.style.opacity = "1";
    this.preview.el.dataset.mid = JSON.stringify([A.x + (B.x - A.x) / 2, A.y + (B.y - A.y) / 2, A.z + (B.z - A.z) / 2]);
  }

  endPreview() {
    if (!this.preview) return;
    for (const o of [this.preview.line, this.preview.dotA, this.preview.dotB]) { this.group.remove(o); (o as THREE.Line).geometry?.dispose?.(); }
    this.preview.el.remove();
    this.preview = null;
  }

  /** Etykiety: pozycja na ekranie; visible(p) decyduje, czy element jest widoczny (linia wzroku / tryb). */
  update(cam: THREE.Camera, w: number, h: number, visible: (world: number[]) => boolean) {
    const place = (el: HTMLElement, p: THREE.Vector3, vis: boolean, dy = 0) => {
      const q = p.clone().project(cam);
      const show = vis && q.z < 1 && Math.abs(q.x) < 1.1 && Math.abs(q.y) < 1.1;
      el.style.display = show ? "block" : "none";
      if (show) el.style.transform = `translate(-50%, -50%) translate(${((q.x + 1) / 2) * w}px, ${((1 - q.y) / 2) * h + dy}px)`;
      return show;
    };
    for (const l of this.labels) {
      const vis = visible(l.world);
      if (l.obj) l.obj.visible = vis;
      place(l.el, l.p, vis, l.kind === "point" ? 26 : 0);
    }
    // linie pomiarów: widoczność wg środka
    for (const o of this.group.children) if ((o as THREE.Line).isLine && o !== this.preview?.line) o.visible = true;
    if (this.preview?.el.dataset.mid) {
      const m = JSON.parse(this.preview.el.dataset.mid);
      place(this.preview.el, new THREE.Vector3(m[0], m[1], m[2]), true);
    }
  }
}

function escapeHtml(s: string) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]!));
}
