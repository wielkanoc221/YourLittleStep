import * as THREE from "three";

export type ViewerState = { status: "idle" | "loading" | "loaded" | "error"; error?: string; url?: string };

/** Viewer panoramy equirect: sfera od środka, drag = obrót, kółko = FOV. */
export class PanoViewer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;
  readonly state: ViewerState = { status: "idle" };
  yaw = 0; // rad
  pitch = 0; // rad
  private sphere: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  private onState?: (s: ViewerState) => void;

  constructor(private el: HTMLElement, onState?: (s: ViewerState) => void) {
    this.onState = onState;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    el.appendChild(this.renderer.domElement);
    this.camera = new THREE.PerspectiveCamera(75, 1, 0.1, 100);
    const geo = new THREE.SphereGeometry(10, 128, 64);
    geo.scale(-1, 1, 1); // widok od środka
    this.sphere = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0x222222 }));
    // Konwencja: yaw=0 → środek equirect (u=0.5) na -Z; yaw rośnie w prawo (u rośnie).
    this.sphere.rotation.y = -Math.PI / 2;
    this.scene.add(this.sphere);
    this.bindInput();
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    this.renderer.setAnimationLoop(() => this.render());
  }

  async load(url: string): Promise<void> {
    this.setState({ status: "loading", url });
    try {
      const tex = await new THREE.TextureLoader().loadAsync(url);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
      const old = this.sphere.material.map;
      this.sphere.material.map = tex;
      this.sphere.material.color.set(0xffffff);
      this.sphere.material.needsUpdate = true;
      old?.dispose();
      this.setState({ status: "loaded", url });
    } catch (e) {
      this.setState({ status: "error", url, error: String((e as Event)?.type ?? e) });
    }
  }

  setView(yawDeg: number, pitchDeg: number, fovDeg?: number) {
    this.yaw = THREE.MathUtils.degToRad(yawDeg);
    this.pitch = THREE.MathUtils.clamp(THREE.MathUtils.degToRad(pitchDeg), -1.55, 1.55);
    if (fovDeg) this.camera.fov = THREE.MathUtils.clamp(fovDeg, 20, 110);
    this.camera.updateProjectionMatrix();
  }

  getView(): { yaw: number; pitch: number; fov: number } {
    return { yaw: THREE.MathUtils.radToDeg(this.yaw), pitch: THREE.MathUtils.radToDeg(this.pitch), fov: this.camera.fov };
  }

  /** RGB piksela na środku widoku (testy orientacji). */
  centerPixel(): [number, number, number] {
    this.render();
    const gl = this.renderer.getContext();
    const px = new Uint8Array(4);
    gl.readPixels(gl.drawingBufferWidth >> 1, gl.drawingBufferHeight >> 1, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return [px[0], px[1], px[2]];
  }

  private setState(s: ViewerState) {
    Object.assign(this.state, { error: undefined }, s);
    this.onState?.(this.state);
  }

  private resize() {
    const w = this.el.clientWidth || 1, h = this.el.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private render() {
    // yaw=0 → środek obrazu equirect (u=0.5)
    const dir = new THREE.Vector3(
      Math.sin(this.yaw) * Math.cos(this.pitch),
      Math.sin(this.pitch),
      -Math.cos(this.yaw) * Math.cos(this.pitch),
    );
    this.camera.lookAt(dir);
    this.renderer.render(this.scene, this.camera);
  }

  private bindInput() {
    const c = this.renderer.domElement;
    let drag: { x: number; y: number } | null = null;
    c.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointerup", () => (drag = null));
    c.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const k = THREE.MathUtils.degToRad(this.camera.fov) / this.el.clientHeight;
      this.yaw -= (e.clientX - drag.x) * k;
      this.pitch = THREE.MathUtils.clamp(this.pitch + (e.clientY - drag.y) * k, -1.55, 1.55);
      drag = { x: e.clientX, y: e.clientY };
    });
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.camera.fov = THREE.MathUtils.clamp(this.camera.fov + e.deltaY * 0.05, 20, 110);
      this.camera.updateProjectionMatrix();
    }, { passive: false });
  }
}
