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

from yourlittlestep import devices
import shapely
from scipy import ndimage
from shapely.geometry import Polygon

MODEL_PATH = Path(__file__).parent / "models" / "depth_anything_v2_small.onnx"
N = 518  # bok ścianki kostki (wielokrotność 14)
FACES = [(0.0, 0.0), (math.pi / 2, 0.0), (math.pi, 0.0), (-math.pi / 2, 0.0), (0.0, -math.pi / 2)]  # bez sufitu
VOX = 0.05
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
                    sub: int = 4) -> tuple[np.ndarray, np.ndarray]:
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
    """rays: [(C, kierunki, głębia)] → (occ, free) liczniki w wokselach."""
    occ = np.zeros(n, np.int16)
    free = np.zeros(n, np.int16)
    steps = np.arange(0.15, 7.0, VOX * 0.7, dtype=np.float32)
    for C, dirs, depth in rays:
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
    return occ, free


def _wall_distance(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    a, b = poly, np.roll(poly, -1, 0)
    ab = b - a
    out = np.full(len(pts), np.inf)
    for i in range(len(a)):
        t = np.clip(((pts - a[i]) @ ab[i]) / max(ab[i] @ ab[i], 1e-12), 0, 1)
        out = np.minimum(out, np.linalg.norm(pts - (a[i] + t[:, None] * ab[i]), axis=1))
    return out


def room_heightmap(room: dict, rays: list, n_cams: int, cam_xy: list | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Mapa wysokości mebli pokoju (komórki VOX) + początek siatki. Meble muszą stać na podłodze."""
    poly = np.array(room["polygon"])
    lo = np.r_[poly.min(0) - 0.1, 0.0].astype(np.float32)
    hi = np.r_[poly.max(0) + 0.1, room["ceiling_m"]]
    n = np.ceil((hi - lo) / VOX).astype(int)
    occ, free = carve(rays, lo, n)
    # głosy w sąsiedztwie 3×3×3 → odporność na rzadkie próbkowanie promieni
    k3 = np.ones((3, 3, 3), np.float32)
    occ_s = ndimage.convolve(occ.astype(np.float32), k3, mode="constant")
    free_s = ndimage.convolve(free.astype(np.float32), k3, mode="constant")
    filled = (occ_s >= min(3, 2 * n_cams)) & (occ_s > 0.6 * free_s)
    gx, gy = np.meshgrid(lo[0] + (np.arange(n[0]) + 0.5) * VOX, lo[1] + (np.arange(n[1]) + 0.5) * VOX, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    inside = shapely.contains_xy(Polygon(poly), pts[:, 0], pts[:, 1]).reshape(n[0], n[1])
    wall_d = _wall_distance(poly, pts).reshape(n[0], n[1])
    zc = (np.arange(n[2]) + 0.5) * VOX
    filled &= inside[..., None] & (wall_d[..., None] > 0.12) & (zc > 0.08) & (zc < 2.2)
    any_f = filled.any(2)
    if not any_f.any():
        return None
    k = np.arange(n[2])
    bottom_k = np.where(any_f, np.min(np.where(filled, k, 10**6), 2), 0)
    # wierzch stosu od dołu: kończy się na pierwszej przerwie (≥2 woksele) widzianej jako wolna przestrzeń
    gap = ~filled & (free_s >= 2)
    gap2 = gap & np.roll(gap, -1, axis=2)
    gap2[..., -1] = False
    above = k[None, None, :] > bottom_k[..., None]
    first_gap = np.where((gap2 & above).any(2), np.argmax(gap2 & above, axis=2), n[2])
    in_stack = filled & (k[None, None, :] < first_gap[..., None])
    top = np.where(any_f, (np.max(np.where(in_stack, k, -1), 2) + 1) * VOX, 0.0)
    # wiszące (lampy, półki): pod spodem kamery widzą wolną przestrzeń (promienie przechodzą pod obiektem)
    lowband = (k[None, None, :] >= 2) & (k[None, None, :] < bottom_k[..., None] - 1)
    seen_free = ((free >= 2) & lowband).sum(2)
    band_len = lowband.sum(2)
    hanging = any_f & (band_len >= 3) & (seen_free > 0.5 * band_len)
    height = np.where(any_f & ~hanging, top, 0.0)
    # miejsca statywu są z definicji wolne (r = 30 cm)
    for c in cam_xy or []:
        height[np.hypot(gx - c[0], gy - c[1]) < 0.30] = 0
    # cienkie struktury / pojedyncze słupki → precz; potem wygładzenie wierzchu
    mask = ndimage.binary_opening(height > 0.08, structure=np.ones((3, 3)))
    height = np.where(mask, height, 0.0)
    height = ndimage.median_filter(height, size=5)
    # usuń drobne plamki (< 0,04 m²)
    lab, nlab = ndimage.label(height > 0.08)
    if nlab:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nlab + 1)) * VOX * VOX
        for i, sz in enumerate(sizes, start=1):
            if sz < 0.04:
                height[lab == i] = 0
    height = np.where(height > 0.08, height, 0.0).astype(np.float32)
    return height, lo


def heightfield_mesh(height: np.ndarray, lo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Siatka „okrywająca” meble: wierzchołki w narożnikach komórek (max z sąsiednich), tylko przy meblach."""
    nx, ny = height.shape
    Hp = np.pad(height, 1)
    corner = np.maximum.reduce([Hp[:-1, :-1], Hp[1:, :-1], Hp[:-1, 1:], Hp[1:, 1:]])  # (nx+1, ny+1)
    xs = lo[0] + np.arange(nx + 1) * VOX
    ys = lo[1] + np.arange(ny + 1) * VOX
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = np.where(corner > 0, corner, 0.004)
    verts = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    use = (height > 0)
    use = ndimage.binary_dilation(use)  # krawędzie mebli (zbocza do podłogi)
    i, j = np.nonzero(use)
    a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
    tris = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).astype(np.uint32)  # CCW z góry
    used = np.unique(tris)
    remap = np.full(len(verts), -1, np.int64)
    remap[used] = np.arange(len(used))
    return verts[used], remap[tris].astype(np.uint32)


# ---------- bryły: mapa wysokości → czyste prostopadłościany / wielokąty prostokątne wzdłuż ścian ----------
BLOCK_MIN_M2 = 0.04
FILL_RECT = 0.72  # wypełnienie prostokąta otaczającego, od którego bryła = prostopadłościan
TIER_GAP_M = 0.25  # różnica wysokości dzieląca bryłę na dwa poziomy (np. łóżko + zagłówek, biurko + szafka)
FINE = 0.025  # siatka konturu (m)


def _tiers(h: np.ndarray) -> float | None:
    """Próg wysokości dzielący komórki na dwa poziomy (największa przerwa ≥ TIER_GAP_M), albo None.
    Dolny poziom ≥ 20% komórek, górny ≥ 6 komórek i ≥ 4% (wąskie: zagłówek, nadstawka)."""
    hs = np.sort(h)
    n = len(hs)
    if n < 12:
        return None
    k0, k1 = int(0.2 * n) - 1, n - max(6, int(0.04 * n)) - 1
    if k1 <= k0:
        return None
    gaps = hs[k0 + 1:k1 + 2] - hs[k0:k1 + 1]
    k = int(np.argmax(gaps))
    if gaps[k] < TIER_GAP_M:
        return None
    return float(hs[k0 + k] + gaps[k] / 2)


def _footprint(cells_xy: np.ndarray, theta_deg: float) -> np.ndarray | None:
    """Środki komórek (świat) → wielokąt o krawędziach wzdłuż ścian (prostokąt, gdy wypełnia ≥ FILL_RECT)."""
    from yourlittlestep.layout import _rot, rectilinear

    q = cells_xy @ _rot(-theta_deg).T  # układ obrócony: osie = kierunki ścian
    origin = q.min(0) - VOX
    size = np.ceil((q.max(0) + VOX - origin) / FINE).astype(int) + 2
    m = np.zeros((size[1], size[0]), np.uint8)
    r = int(math.ceil(VOX / 2 / FINE))
    for x, y in np.round((q - origin) / FINE).astype(int):
        m[max(y - r, 0):y + r, max(x - r, 0):x + r] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = ndimage.binary_fill_holes(m).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    fill = m.sum() / max((x1 - x0) * (y1 - y0), 1)
    if fill >= FILL_RECT:
        rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float) * FINE + origin
        return rect @ _rot(theta_deg).T
    P = rectilinear(m, origin, theta_deg, cell=FINE, eps_px=2.0, min_edge=0.12)
    if P is None or Polygon(P).area < 0.5 * m.sum() * FINE * FINE:
        rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float) * FINE + origin
        return rect @ _rot(theta_deg).T
    return P


def furniture_blocks(height: np.ndarray, lo: np.ndarray, theta_deg: float) -> list[dict]:
    """Mapa wysokości → bryły {polygon (świat, CCW), z0, z1}. Wysokość = 75. percentyl (odporna na szum)."""
    from shapely.geometry.polygon import orient

    nx, ny = height.shape
    gx = lo[0] + (np.arange(nx) + 0.5) * VOX
    gy = lo[1] + (np.arange(ny) + 0.5) * VOX
    lab, n = ndimage.label(height > 0.08, structure=np.ones((3, 3)))
    out = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() * VOX * VOX < BLOCK_MIN_M2:
            continue
        h = height[m]
        t = _tiers(h)
        groups = [(m, 0.0, h if t is None else h[h <= t])]
        if t is not None:
            up = ndimage.binary_opening(m & (height > t), structure=np.ones((2, 2)))
            if up.sum() * VOX * VOX >= BLOCK_MIN_M2:
                groups.append((up, None, height[up]))
        z_low = None
        for mm, z0, hh in groups:
            if not len(hh):
                continue
            ii, jj = np.nonzero(mm)
            P = _footprint(np.stack([gx[ii], gy[jj]], 1), theta_deg)
            if P is None:
                continue
            z1 = float(np.percentile(hh, 75))
            if z0 is None:  # górny poziom stoi na dolnym
                z0 = z_low if z_low is not None else 0.0
                if z1 <= z0 + 0.05:
                    continue
            else:
                z_low = z1
            poly = orient(Polygon(P).buffer(0), 1.0)
            if poly.is_empty or poly.area < BLOCK_MIN_M2:
                continue
            if poly.geom_type != "Polygon":
                poly = max(poly.geoms, key=lambda g: g.area)
            out.append({"polygon": np.asarray(poly.exterior.coords)[:-1], "z0": round(z0, 3), "z1": round(z1, 3)})
    return out


def blocks_mesh(blocks: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Bryły → siatka: wierzch (triangulacja z ograniczeniami) + ściany boczne; bez dna. CCW na zewnątrz."""
    V, T = [], []
    for b in blocks:
        P, z0, z1 = np.asarray(b["polygon"], float), b["z0"], b["z1"]
        poly = Polygon(P)
        base = sum(len(v) for v in V)
        tri = shapely.constrained_delaunay_triangles(poly)
        top = []
        for g in tri.geoms:
            c = np.asarray(g.exterior.coords)[:3]
            if (c[1, 0] - c[0, 0]) * (c[2, 1] - c[0, 1]) - (c[1, 1] - c[0, 1]) * (c[2, 0] - c[0, 0]) < 0:
                c = c[::-1]
            top.append(c)
        k = base
        vs = []
        for c in top:
            vs += [[x, y, z1] for x, y in c]
            T.append([k, k + 1, k + 2])
            k += 3
        n = len(P)
        for a in range(n):
            p, q = P[a], P[(a + 1) % n]
            vs += [[p[0], p[1], z0], [q[0], q[1], z0], [q[0], q[1], z1], [p[0], p[1], z1]]
            T += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
            k += 4
        V.append(np.asarray(vs, float))
    if not V:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32)
    return np.vstack(V).astype(np.float32), np.asarray(T, np.uint32)


def blocks_height(blocks: list[dict], shape: tuple, lo: np.ndarray) -> np.ndarray:
    """Bryły → mapa wysokości (do map głębi kamer, spójnie z tym, co widać)."""
    hgt = np.zeros(shape, np.float32)
    for b in blocks:
        pts = np.round((np.asarray(b["polygon"]) - lo[:2]) / VOX - 0.5).astype(np.int32)[:, ::-1]  # (j=y, i=x)
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [pts], 1)
        hgt = np.where(m > 0, np.maximum(hgt, b["z1"]), hgt)
    return hgt


def write_mesh(path: Path, verts: np.ndarray, tris: np.ndarray) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", len(verts), tris.size))
        f.write(verts.astype("<f4").tobytes())
        f.write(tris.astype("<u4").tobytes())


def camera_depth(C: np.ndarray, R: np.ndarray, walls: np.ndarray, ceil: float, heights: list) -> np.ndarray:
    """Mapa głębi kamery (equirect DEPTH_W×DEPTH_H) z rzutu i map wysokości mebli → test zasłonięcia."""
    dirs = equirect_dirs(DEPTH_W, DEPTH_H).reshape(-1, 3) @ R.T
    t = layout_depth(dirs, C, walls, ceil)
    steps = np.arange(0.1, 8.0, 0.025, dtype=np.float32)
    for height, lo in heights:
        nx, ny = height.shape
        for i0 in range(0, len(dirs), 8192):
            dd = dirs[i0:i0 + 8192]
            P = C + dd[:, None, :] * steps[None, :, None]
            ix = ((P[..., 0] - lo[0]) / VOX).astype(np.int32)
            iy = ((P[..., 1] - lo[1]) / VOX).astype(np.int32)
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            hz = np.zeros(P.shape[:2], np.float32)
            hz[ok] = height[ix[ok], iy[ok]]
            hit = ok & (P[..., 2] <= hz) & (hz > 0)
            first = np.where(hit.any(1), steps[np.argmax(hit, 1)], np.inf)
            t[i0:i0 + 8192] = np.minimum(t[i0:i0 + 8192], first)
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

    sess = devices.session(MODEL_PATH, "depth_anything")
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
            cache = out_dir / f"rays_{sid}_{key}.npz"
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
        hm = room_heightmap(r, rays, len(rays), [poses[c]["position"][:2] for c in r["scenes"] if c in poses]) if rays else None
        if hm is None:
            continue
        height, lo = hm
        blocks = furniture_blocks(height, lo, float(layout.get("manhattan_deg", 0.0)))
        if not blocks:
            continue
        heights.append((blocks_height(blocks, height.shape, lo), lo))
        v, t = blocks_mesh(blocks)
        if len(t) == 0:
            continue
        p = out_dir / f"mesh_{r['id']}.bin"
        write_mesh(p, v, t)
        foot = shapely.union_all([Polygon(b["polygon"]) for b in blocks])
        rooms_out[r["id"]] = {"mesh": str(p), "area_m2": round(float(foot.area), 2),
                              "max_h": round(max(b["z1"] for b in blocks), 2), "tex_cams": cams[:4],
                              "blocks": len(blocks), "mode": "blocks"}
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
