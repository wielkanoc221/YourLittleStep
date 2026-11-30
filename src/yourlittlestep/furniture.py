"""Meble przestrzenne: głębia z panoram (Depth Anything V2 Small) skalibrowana do rzutu,
fuzja zajętości z wycinaniem wolnej przestrzeni, mapa wysokości → siatka; mapy głębi kamer
(test zasłonięcia przy teksturowaniu). Bez Qt — uruchamiane w procesie SfM.
"""
from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path

import cv2
import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import Polygon

MODEL_PATH = Path(__file__).parent / "models" / "depth_anything_v2_small.onnx"
N = 518  # bok ścianki kostki (wielokrotność 14)
FACES = [(0.0, 0.0), (math.pi / 2, 0.0), (math.pi, 0.0), (-math.pi / 2, 0.0), (0.0, -math.pi / 2)]  # bez sufitu
VOX = 0.03
MAX_CAMS = 6
DEPTH_W, DEPTH_H = 256, 128  # mapy głębi do testu zasłonięcia
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


# ---------- geometria promieni ----------
def face_dirs(yaw: float, pitch: float, n: int = N) -> np.ndarray:
    """Kierunki (ramka panoramy: x prawo, y przód, z góra) pikseli ścianki 90°."""
    g = np.arange(n) + 0.5 - n / 2
    u, v = np.meshgrid(g, g)
    d = np.stack([u / (n / 2), np.ones_like(u), -v / (n / 2)], -1)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Ry = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]])
    d = d @ (Ry @ Rp).T
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def equirect_dirs(w: int, h: int) -> np.ndarray:
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    yaw = (u - 0.5) * 2 * np.pi
    pitch = (0.5 - v) * np.pi
    Y, Pt = np.meshgrid(yaw, pitch)
    return np.stack([np.sin(Y) * np.cos(Pt), np.cos(Y) * np.cos(Pt), np.sin(Pt)], -1)


def sample_pano(pano: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    H, W = pano.shape[:2]
    yaw = np.arctan2(dirs[..., 0], dirs[..., 1])
    pitch = np.arcsin(np.clip(dirs[..., 2], -1, 1))
    mx = ((yaw / (2 * np.pi) + 0.5) * W - 0.5).astype(np.float32)
    my = ((0.5 - pitch / np.pi) * H - 0.5).astype(np.float32)
    return cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def layout_depth(dw: np.ndarray, C: np.ndarray, walls: np.ndarray, ceil: float) -> np.ndarray:
    """Odległość wzdłuż promieni (świat) do ścian / podłogi / sufitu."""
    shp = dw.shape[:-1]
    dw = dw.reshape(-1, 3)
    t = np.full(len(dw), 50.0)
    dx, dy = dw[:, 0], dw[:, 1]
    for x1, y1, x2, y2 in walls:
        ex, ey, px, py = x2 - x1, y2 - y1, x1 - C[0], y1 - C[1]
        den = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (px * ey - py * ex) / den
            q = (px * dy - py * dx) / den
        ok = (np.abs(den) > 1e-9) & (s > 0.05) & (q >= 0) & (q <= 1) & (s < t)
        t[ok] = s[ok]
    z = dw[:, 2]
    with np.errstate(divide="ignore"):
        fl = np.where(z < -1e-6, C[2] / -z, np.inf)
        ce = np.where(z > 1e-6, (ceil - C[2]) / z, np.inf)
    return np.minimum(t, np.minimum(fl, ce)).reshape(shp)


# ---------- głębia z modelu ----------
def calibrated_rays(sess, pano: np.ndarray, R: np.ndarray, C: np.ndarray, walls: np.ndarray, ceil: float,
                    sub: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Promienie (świat) i metryczna głębia: model skalibrowany per ścianka do rzutu (odwrotna głębia, odpornie)."""
    D_all, d_all = [], []
    for yaw, pitch in FACES:
        dirs = face_dirs(yaw, pitch)
        img = sample_pano(pano, dirs)
        x = ((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        disp = cv2.resize(sess.run(None, {"pixel_values": x})[0][0], (N, N))
        dw = dirs @ R.T
        DL = layout_depth(dw, C, walls, ceil)
        inv = 1.0 / DL
        m = np.isfinite(inv) & (DL < 20)
        if m.sum() < 1000:
            continue
        a, b = np.polyfit(inv[m], disp[m], 1)
        for _ in range(6):  # iteracyjnie: połowa najlepiej pasujących pikseli (ściany, podłoga)
            r = np.abs(disp - (a * inv + b))
            sel = m & (r < np.percentile(r[m], 50))
            a, b = np.polyfit(inv[sel], disp[sel], 1)
        if a <= 0:
            continue
        D = np.clip(a / np.maximum(disp - b, 1e-3), 0.2, DL)  # nic za ścianą
        D_all.append(D[::sub, ::sub].ravel())
        d_all.append(dw[::sub, ::sub].reshape(-1, 3))
    if not D_all:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    return np.vstack(d_all).astype(np.float32), np.concatenate(D_all).astype(np.float32)


# ---------- fuzja zajętości ----------
def carve(rays: list[tuple[np.ndarray, np.ndarray, np.ndarray]], lo: np.ndarray, n: np.ndarray):
    """rays: [(C, kierunki, głębia)] → (occ, free, cams) — liczniki w wokselach; cams = liczba RÓŻNYCH kamer,
    które widzą powierzchnię w sąsiedztwie 3×3×3 (błędy głębi jednego zdjęcia się nie sumują)."""
    occ = np.zeros(n, np.int16)
    free = np.zeros(n, np.int16)
    cams = np.zeros(n, np.uint8)
    steps = np.arange(0.15, 7.0, VOX * 0.7, dtype=np.float32)
    for C, dirs, depth in rays:
        mine = np.zeros(n, bool)
        for i0 in range(0, len(dirs), 15000):
            dd, dep = dirs[i0:i0 + 15000], depth[i0:i0 + 15000]
            mask = steps[None, :] < (dep[:, None] - 0.10)
            P = C + dd[:, None, :] * steps[None, :, None]
            idx = ((P - lo) / VOX).astype(np.int32)
            ok = mask & np.all((idx >= 0) & (idx < n), -1)
            fi = idx[ok]
            np.add.at(free, (fi[:, 0], fi[:, 1], fi[:, 2]), 1)
            E = ((C + dd * dep[:, None] - lo) / VOX).astype(np.int32)
            ok = np.all((E >= 0) & (E < n), -1)
            E = E[ok]
            np.add.at(occ, (E[:, 0], E[:, 1], E[:, 2]), 1)
            mine[E[:, 0], E[:, 1], E[:, 2]] = True
        cams += ndimage.binary_dilation(mine, structure=np.ones((5, 5, 5))).astype(np.uint8)  # zgodność ±6 cm
    return occ, free, cams


def _wall_distance(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    a, b = poly, np.roll(poly, -1, 0)
    ab = b - a
    out = np.full(len(pts), np.inf)
    for i in range(len(a)):
        t = np.clip(((pts - a[i]) @ ab[i]) / max(ab[i] @ ab[i], 1e-12), 0, 1)
        out = np.minimum(out, np.linalg.norm(pts - (a[i] + t[:, None] * ab[i]), axis=1))
    return out


def room_volume(room: dict, rays: list, n_cams: int, cam_xy: list | None = None):
    """Objętość mebli pokoju (woksele VOX): zajętość z wycinaniem, czyszczenie, wypełnienie niewidzianego wnętrza.
    Zwraca (vol bool [nx,ny,nz], lo) albo None."""
    poly = np.array(room["polygon"])
    lo = np.r_[poly.min(0) - 0.1, 0.0].astype(np.float32)
    hi = np.r_[poly.max(0) + 0.1, room["ceiling_m"]]
    n = np.ceil((hi - lo) / VOX).astype(int)
    occ, free, cams = carve(rays, lo, n)
    k3 = np.ones((3, 3, 3), np.float32)
    occ_s = ndimage.convolve(occ.astype(np.float32), k3, mode="constant")
    free_s = ndimage.convolve(free.astype(np.float32), k3, mode="constant")
    # zajętość z sąsiedztwa (rzadkie próbkowanie), wolna przestrzeń tylko w samym wokselu
    # (promienie muskające powierzchnię w drodze dalej nie mogą jej „wymazać”)
    need_cams = 2 if n_cams >= 2 else 1
    filled = (occ_s >= min(4, 2 * n_cams)) & (occ_s > 0.6 * free) & (cams >= need_cams)
    gx, gy = np.meshgrid(lo[0] + (np.arange(n[0]) + 0.5) * VOX, lo[1] + (np.arange(n[1]) + 0.5) * VOX, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    inside = shapely.contains_xy(Polygon(poly), pts[:, 0], pts[:, 1]).reshape(n[0], n[1])
    wall_d = _wall_distance(poly, pts).reshape(n[0], n[1])
    free_col = inside & (wall_d > 0.12)
    for c in cam_xy or []:  # miejsca statywu są wolne na całej wysokości
        free_col &= np.hypot(gx - c[0], gy - c[1]) >= 0.30
    zc = (np.arange(n[2]) + 0.5) * VOX
    filled &= free_col[..., None] & (zc > 0.06) & (zc < 2.25)
    filled = ndimage.binary_opening(filled, structure=np.ones((3, 3, 3)))
    if not filled.any():
        return None
    # wypełnienie od spodu: to, czego żadna kamera nie widziała jako wolne, pod zajętym wokselem → wnętrze bryły
    seen_free = free_s >= 2
    k = np.arange(n[2])
    top_k = np.where(filled.any(2), np.max(np.where(filled, k, -1), 2), -1)
    below = (k[None, None, :] < top_k[..., None]) & ~seen_free & free_col[..., None] & (zc > 0.03)
    vol = filled | below
    # bryły: zostają stojące na podłodze albo duże i płaskie (stoły, biurka); wiszące (lampy) precz
    lab, nlab = ndimage.label(vol, structure=np.ones((3, 3, 3)))
    keep = np.zeros(nlab + 1, bool)
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        comp = lab[sl] == i
        v = comp.sum() * VOX ** 3
        zmin = sl[2].start * VOX
        footprint = comp.any(2).sum() * VOX * VOX
        if v < 0.012:
            continue
        if zmin < 0.30 or (footprint > 0.15 and zmin < 1.2):
            keep[i] = True
    vol = keep[lab]
    return (vol, lo) if vol.any() else None


def volume_mesh(vol: np.ndarray, lo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gładka powierzchnia brył (marching cubes na wygładzonej zajętości), wierzchołki w świecie."""
    from skimage.measure import marching_cubes

    f = ndimage.gaussian_filter(np.pad(vol, 2).astype(np.float32), sigma=0.9)
    verts, faces, _, _ = marching_cubes(f, level=0.5, step_size=2, allow_degenerate=False)
    verts = (verts - 2) * VOX + lo  # indeksy wokseli → świat (środek woksela ≈ +VOX/2; pomijalne przy wygładzeniu)
    verts[:, 2] = np.maximum(verts[:, 2], 0.003)
    return verts.astype(np.float32), faces[:, ::-1].astype(np.uint32)  # kolejność CCW na zewnątrz


def write_mesh(path: Path, verts: np.ndarray, tris: np.ndarray) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", len(verts), tris.size))
        f.write(verts.astype("<f4").tobytes())
        f.write(tris.astype("<u4").tobytes())


def camera_depth(C: np.ndarray, R: np.ndarray, walls: np.ndarray, ceil: float, volumes: list) -> np.ndarray:
    """Mapa głębi kamery (equirect DEPTH_W×DEPTH_H) z rzutu i brył mebli → test zasłonięcia."""
    dirs = equirect_dirs(DEPTH_W, DEPTH_H).reshape(-1, 3) @ R.T
    t = layout_depth(dirs, C, walls, ceil)
    steps = np.arange(0.1, 8.0, 0.02, dtype=np.float32)
    for vol, lo in volumes:
        n = np.array(vol.shape)
        for i0 in range(0, len(dirs), 4096):
            dd = dirs[i0:i0 + 4096]
            P = C + dd[:, None, :] * steps[None, :, None]
            idx = ((P - lo) / VOX).astype(np.int32)
            ok = np.all((idx >= 0) & (idx < n), -1)
            hit = np.zeros(ok.shape, bool)
            ii = idx[ok]
            hit[ok] = vol[ii[:, 0], ii[:, 1], ii[:, 2]]
            first = np.where(hit.any(1), steps[np.argmax(hit, 1)], np.inf)
            t[i0:i0 + 4096] = np.minimum(t[i0:i0 + 4096], first)
    return np.minimum(t, 20.0).reshape(DEPTH_H, DEPTH_W).astype(np.float32)


def pick_cams(ids: list[str], poses: dict, k: int) -> list[str]:
    """Do k kamer o najlepszym pokryciu: start najbliżej środka, potem najdalsze punkty."""
    ok = [i for i in ids if i in poses]
    if len(ok) <= k:
        return ok
    c = np.array([poses[i]["position"][:2] for i in ok])
    pick = [int(np.argmin(np.linalg.norm(c - c.mean(0), axis=1)))]
    while len(pick) < k:
        d = np.min(np.linalg.norm(c[:, None] - c[pick][None], axis=2), 1)
        d[pick] = -1
        pick.append(int(np.argmax(d)))
    return [ok[i] for i in pick]


def build_furniture(work: Path, poses: dict, layout: dict, duplicates: dict, report=None) -> dict | None:
    """Główna funkcja: meble dla wszystkich pokoi. Zwraca opis plików (siatki, mapy głębi)."""
    if not MODEL_PATH.exists() or not layout or not layout.get("rooms"):
        return None
    import onnxruntime as ort
    from PIL import Image

    sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    out_dir = work / "furniture"
    out_dir.mkdir(exist_ok=True)
    walls = np.array([w[:4] for w in layout["walls"]], float)
    rooms_out, heights, room_cams = {}, [], {}
    total = sum(min(MAX_CAMS, len([s for s in r["scenes"] if s not in duplicates])) for r in layout["rooms"])
    done = 0
    for r in layout["rooms"]:
        cams = pick_cams([s for s in r["scenes"] if s not in duplicates], poses, MAX_CAMS)
        room_cams[r["id"]] = cams
        rays = []
        for sid in cams:
            f = work / "images" / f"{sid}.jpg"
            if not f.exists():
                continue
            R, C = np.array(poses[sid]["rotation"]), np.array(poses[sid]["position"], np.float32)
            # cache: zależy od zdjęcia, pozy i rzutu
            key = hashlib.sha1(np.r_[R.ravel(), C, walls.ravel(), r["ceiling_m"]].astype(np.float32).tobytes()).hexdigest()[:12]
            cache = out_dir / f"rays3_{sid}_{key}.npz"
            if cache.exists():
                z = np.load(cache)
                d, D = z["d"], z["D"]
            else:
                pano = np.asarray(Image.open(f).convert("RGB"))
                d, D = calibrated_rays(sess, pano, R, C, walls, r["ceiling_m"])
                np.savez(cache, d=d, D=D)
            rays.append((C, d, D))
            done += 1
            if report:
                report(0.85 * done / max(total, 1))
        vv = room_volume(r, rays, len(rays), [poses[c]["position"][:2] for c in r["scenes"] if c in poses]) if rays else None
        if vv is None:
            continue
        vol, lo = vv
        heights.append((vol, lo))
        v, t = volume_mesh(vol, lo)
        if len(t) == 0:
            continue
        p = out_dir / f"mesh_{r['id']}.bin"
        write_mesh(p, v, t)
        rooms_out[r["id"]] = {"mesh": str(p), "area_m2": round(float(vol.any(2).sum()) * VOX * VOX, 2),
                              "volume_m3": round(float(vol.sum()) * VOX ** 3, 3), "triangles": int(len(t)),
                              "max_h": round(float(v[:, 2].max()), 2), "tex_cams": cams[:4]}
    # mapy głębi kamer używanych do teksturowania (test zasłonięcia)
    depth = {}
    need = sorted({c for r in rooms_out.values() for c in r["tex_cams"]})
    for k, sid in enumerate(need):
        R, C = np.array(poses[sid]["rotation"]), np.array(poses[sid]["position"], np.float32)
        room = next(r for r in layout["rooms"] if sid in r["scenes"])
        dm = camera_depth(C, R, walls, room["ceiling_m"], heights)
        p = out_dir / f"depth_{sid}.bin"
        p.write_bytes(dm[::-1].astype("<f2").tobytes())  # wiersz 0 = dół (v=0 w teksturze WebGL)
        depth[sid] = str(p)
        if report:
            report(0.85 + 0.15 * (k + 1) / max(len(need), 1))
    return {"rooms": rooms_out, "depth": depth, "depth_size": [DEPTH_W, DEPTH_H], "voxel_m": VOX}
