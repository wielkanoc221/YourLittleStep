"""Pipeline SfM (bez Qt — uruchamiany w osobnym procesie).

Wejście: lista scen (id, ścieżka). Wyjście (JSON): pozy scen w układzie świata (patrz geometry.py),
statystyki, ostrzeżenia, rzadka chmura punktów (.npz).
CLI: python -m yourlittlestep.sfm <folder_z_jpg> <out.json> [--height 1.29] [--work DIR]
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from yourlittlestep import devices
from yourlittlestep.geometry import CAM_FROM_PANO

PIPELINE_VERSION = 1  # zmiana → unieważnia cache rekonstrukcji


@dataclass
class SfmParams:
    max_size: int = 4096
    max_features: int = 16384
    peak_threshold: float = 0.004
    nadir_cap_deg: float = 12.0
    camera_height_m: float = 1.60  # skala (nie wchodzi do sygnatury cache)
    device: str = "cpu"  # "cpu" | "gpu" — tylko szybkość, nie wynik (nie wchodzi do sygnatury)
    dense_quality: str = "auto"  # "auto" | "fast" | "standard" | "high" (tryb GPU)

    def signature_part(self) -> str:
        return f"v{PIPELINE_VERSION}|{self.max_size}|{self.max_features}|{self.peak_threshold}|{self.nadir_cap_deg}"


Progress = Callable[[str, float, str], None]  # (etap, 0..1 całości, opis)
STAGES = [("prep", 0.12, "Przygotowanie zdjęć"), ("features", 0.36, "Wykrywanie cech"),
          ("matching", 0.20, "Dopasowywanie zdjęć"), ("mapping", 0.06, "Wyznaczanie pozycji"),
          ("analysis", 0.02, "Analiza i skala"), ("layout", 0.04, "Obrys pomieszczeń"),
          ("furniture", 0.20, "Meble 3D"), ("dense", 0.0, "Gęste 3D (GPU)")]


DENSE_SHARE = 0.45  # tryb GPU: udział gęstego 3D w pasku postępu
_dense_on = [False]


def _stage_base(stage: str) -> tuple[float, float, str]:
    acc = 0.0
    for s, w, label in STAGES:
        if _dense_on[0]:
            w = DENSE_SHARE if s == "dense" else w * (1 - DENSE_SHARE)
        if s == stage:
            return acc, w, label
        acc += w
    raise KeyError(stage)


def file_key(path: str) -> str:
    """Stały klucz zdjęcia z zawartości pliku (nie z id sceny) → cache działa po ponownym imporcie."""
    st = os.stat(path)
    return hashlib.sha1(f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]


def signature(scenes: list[tuple[str, str]], params: SfmParams) -> str:
    h = hashlib.sha1(params.signature_part().encode())
    for k in sorted(file_key(path) for _, path in scenes):
        h.update(k.encode())
    return h.hexdigest()[:16]


MODEL_PATH = Path(__file__).parent / "models" / "horizonnet_zind.onnx"


def floor_outlines(work: Path, poses: dict, report=None) -> tuple[dict, dict] | None:
    """HorizonNet na każdej panoramie → obrys podłogi względem kamery, w osiach świata [m] + wysokość sufitu."""
    if not MODEL_PATH.exists():
        return None
    import onnxruntime as ort
    from PIL import Image

    sess = devices.session(MODEL_PATH, "horizonnet")
    W = 1024
    u = (np.arange(W) + 0.5) / W
    yaw = (u - 0.5) * 2 * np.pi
    local, ceils = {}, {}
    ids = list(poses)
    for k, sid in enumerate(ids):
        f = work / "images" / f"{sid}.jpg"
        if not f.exists():
            continue
        img = Image.open(f).convert("RGB").resize((1024, 512), Image.Resampling.LANCZOS)
        x = (np.asarray(img, np.float32) / 255.0).transpose(2, 0, 1)[None]
        bon, _ = sess.run(None, {"image": x})
        pitch_c, pitch_f = -bon[0, 0], -bon[0, 1]
        h = poses[sid]["position"][2]
        d = h / np.tan(np.clip(-pitch_f, 0.02, None))
        R = np.array(poses[sid]["rotation"])
        P = np.stack([np.sin(yaw) * d, np.cos(yaw) * d, np.zeros(W)], 1) @ R.T
        local[sid] = P[:, :2]
        ceils[sid] = float(np.median(h + d * np.tan(pitch_c)))
        if report:
            report((k + 1) / len(ids))
    return local, ceils


def run_layout(work: Path, poses: dict, tour: dict, pairs: dict, report=None, outlines=None) -> dict | None:
    from yourlittlestep.layout import build_layout

    fo = outlines or floor_outlines(work, poses, report)
    if fo is None:
        return None
    local, ceils = fo
    floors = {s: local[s] + np.array(poses[s]["position"][:2]) for s in local}
    return build_layout(floors, ceils, poses, tour["edges"], pairs)


def _rekey_layout(L: dict, m: dict) -> dict:
    g = lambda k: m.get(k, k)  # noqa: E731
    return {
        "rooms": [{**r, "scenes": [g(s) for s in r["scenes"]]} for r in L["rooms"]],
        "openings": [{**o, "support": [[g(a), g(b)] for a, b in o["support"]]} for o in L["openings"]],
        "walls": L["walls"], "wall_rooms": L.get("wall_rooms", []), "lintels": L.get("lintels", []),
        "manhattan_deg": L["manhattan_deg"],
        "removed_edges": [[g(a), g(b)] for a, b in L["removed_edges"]],
        "room_of": {g(k): v for k, v in L["room_of"].items()},
    }


def _rekey_furniture(F: dict, m: dict) -> dict:
    g = lambda k: m.get(k, k)  # noqa: E731
    return {**F, "rooms": {rid: {**r, "tex_cams": [g(c) for c in r["tex_cams"]]} for rid, r in F["rooms"].items()},
            "depth": {g(k): v for k, v in F["depth"].items()}}


def _rekey_tour(t: dict, m: dict) -> dict:
    g = lambda k: m.get(k, k)  # noqa: E731
    return {
        "start": g(t["start"]) if t.get("start") else None,
        "duplicates": {g(a): g(b) for a, b in t["duplicates"].items()},
        "scenes": {g(k): {**v, "links": [{**l, "to": g(l["to"])} for l in v["links"]]} for k, v in t["scenes"].items()},
        "edges": [[g(a), g(b)] for a, b in t["edges"]],
        "bridges": [[g(a), g(b)] for a, b in t["bridges"]],
        "components": t["components"],
    }


# ---------- etapy ----------
def prepare_images(scenes, work: Path, p: SfmParams, report: Callable[[float], None]) -> None:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    img_dir, mask_dir = work / "images", work / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    w = p.max_size
    mask = np.full((w // 2, w), 255, np.uint8)
    mask[int(w // 2 * (1 - p.nadir_cap_deg / 180)):, :] = 0
    Image.fromarray(mask).save(work / "mask.png")
    done = [0]

    def one(item):
        sid, path = item
        out = img_dir / f"{sid}.jpg"
        if not out.exists():
            im = Image.open(path)
            im.draft("RGB", (w, w // 2))
            im = im.convert("RGB").resize((w, w // 2), Image.Resampling.LANCZOS)
            tmp = out.with_suffix(".tmp.jpg")
            im.save(tmp, quality=95)
            tmp.replace(out)
        shutil.copyfile(work / "mask.png", mask_dir / f"{sid}.jpg.png")
        done[0] += 1
        report(done[0] / len(scenes))

    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as ex:
        list(ex.map(one, scenes))


def run_colmap(work: Path, p: SfmParams, progress: Progress):
    import pycolmap

    db = work / "database.db"
    img_dir = work / "images"
    rec_dir = work / "sparse"
    if (rec_dir / "0" / "images.bin").exists():
        return pycolmap.Reconstruction(str(rec_dir / "0"))
    for f in (db, rec_dir):
        if f.is_dir():
            shutil.rmtree(f)
        elif f.exists():
            f.unlink()
    _emit(progress, "features", 0.0)
    ex = pycolmap.FeatureExtractionOptions(use_gpu=False, max_image_size=p.max_size)
    ex.sift.max_num_features = p.max_features
    ex.sift.peak_threshold = p.peak_threshold
    reader = pycolmap.ImageReaderOptions(camera_model="EQUIRECTANGULAR")
    reader.mask_path = str(work / "masks")
    names = sorted(f.name for f in img_dir.glob("*.jpg"))
    batch = 4  # partiami → postęp w UI; jedna wspólna kamera
    for k in range(0, len(names), batch):
        pycolmap.extract_features(db, img_dir, image_names=names[k:k + batch], reader_options=reader,
                                  camera_mode=pycolmap.CameraMode.SINGLE, extraction_options=ex)
        if k == 0:
            with pycolmap.Database.open(db) as d:
                reader.existing_camera_id = d.read_all_cameras()[0].camera_id
        _emit(progress, "features", (k + batch) / len(names), f"Wykrywanie cech ({min(k + batch, len(names))}/{len(names)})")
    _emit(progress, "matching", 0.0)
    pycolmap.match_exhaustive(db, matching_options=pycolmap.FeatureMatchingOptions(use_gpu=False))
    _emit(progress, "mapping", 0.0)
    tmp = work / "sparse_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    recs = pycolmap.global_mapping(db, img_dir, tmp, pycolmap.GlobalPipelineOptions(random_seed=0))
    if not recs:
        raise RuntimeError("Nie udało się połączyć zdjęć w model (za mało wspólnych cech).")
    best = max(recs.values(), key=lambda r: r.num_reg_images())
    (tmp / "best").mkdir()
    best.write(str(tmp / "best"))
    rec_dir.mkdir()
    shutil.move(str(tmp / "best"), str(rec_dir / "0"))
    shutil.rmtree(tmp, ignore_errors=True)
    return best


def postprocess(cams: dict[str, tuple[np.ndarray, np.ndarray]], points: np.ndarray, order: list[str],
                camera_height_m: float) -> dict:
    """cams: id → (R world→cam, środek w świecie COLMAP). Zwraca pozy w układzie świata aplikacji."""
    ids = [i for i in order if i in cams]
    if not ids:
        raise RuntimeError("Brak zarejestrowanych zdjęć.")
    Rwc = {i: cams[i][0].T for i in ids}
    C = np.array([cams[i][1] for i in ids])
    ups = np.array([Rwc[i] @ np.array([0, -1.0, 0]) for i in ids])
    up = ups.mean(0)
    up /= np.linalg.norm(up)
    # Oś +Y = „na wprost” pierwszej sceny, zrzutowane na poziom.
    f0 = Rwc[ids[0]] @ np.array([0, 0, 1.0])
    y = f0 - (f0 @ up) * up
    if np.linalg.norm(y) < 1e-6:
        y = np.cross(up, [1.0, 0, 0])
    y /= np.linalg.norm(y)
    x = np.cross(y, up)
    B = np.stack([x, y, up])  # świat COLMAP → lokalny (obrót)

    Cl = C @ B.T
    Pl = points @ B.T if len(points) else np.zeros((0, 3))
    cam_z = float(np.median(Cl[:, 2]))
    rel = Pl[:, 2] - cam_z
    below = rel[rel < 0]
    if len(below) < 20:
        raise RuntimeError("Za mało punktów podłogi do wyznaczenia skali.")
    lo = np.percentile(below, 1)
    hist, edges = np.histogram(below[below >= lo], bins=200)
    floor_rel = float(edges[np.argmax(hist)] + (edges[1] - edges[0]) / 2)
    s = camera_height_m / -floor_rel
    origin = np.array([Cl[0, 0], Cl[0, 1], cam_z + floor_rel])
    to_world = lambda v: (v - origin) * s  # noqa: E731

    poses, tilts, heights = {}, [], []
    for k, i in enumerate(ids):
        Rwp = B @ Rwc[i] @ CAM_FROM_PANO
        pos = to_world(Cl[k])
        poses[i] = {"position": [round(float(v), 4) for v in pos], "rotation": np.round(Rwp, 6).tolist()}
        tilts.append(math.degrees(math.acos(float(np.clip(Rwp[:, 2] @ np.array([0, 0, 1.0]), -1, 1)))))
        heights.append(float(pos[2]))
    Pw = to_world(Pl).astype(np.float32)
    return {"poses": poses, "points": Pw, "scale_m_per_unit": float(s), "tilt_deg": tilts, "heights_m": heights}


def _read_pairs(work: Path, min_inliers: int = 15) -> dict[tuple[str, str], int]:
    import pycolmap

    out = {}
    with pycolmap.Database.open(work / "database.db") as db:
        name = {i.image_id: Path(i.name).stem for i in db.read_all_images()}
        pair_ids, geoms = db.read_two_view_geometries()
        for pid, g in zip(pair_ids, geoms):
            a, b = pycolmap.pair_id_to_image_pair(pid)
            n = len(g.inlier_matches)
            if n >= min_inliers:
                out[(name[a], name[b])] = n
    return out


def _sharpness(work: Path, ids: list[str]) -> dict[str, float]:
    """Ostrość (wariancja krawędzi, pas wokół horyzontu) do wyboru reprezentanta duplikatów."""
    from PIL import Image, ImageFilter, ImageStat

    out = {}
    for sid in ids:
        f = work / "images" / f"{sid}.jpg"
        if f.exists():
            im = Image.open(f).convert("L").resize((1024, 512))
            band = im.crop((0, 128, 1024, 384)).filter(ImageFilter.FIND_EDGES)
            out[sid] = round(float(ImageStat.Stat(band).var[0]), 2)
    return out


HEIGHT_TOL_M = 0.30


def _reject_outliers(pp: dict) -> list[str]:
    """Kamery z wysokością odstającą od mediany (ten sam statyw!) → bez pozy. Zwraca ich id."""
    ids = list(pp["poses"])
    h = np.array([pp["poses"][i]["position"][2] for i in ids])
    if len(h) < 3:
        return []
    med = float(np.median(h))
    bad = [i for i, z in zip(ids, h) if abs(z - med) > HEIGHT_TOL_M]
    keep = [k for k, i in enumerate(ids) if i not in bad]
    pp.setdefault("rejected", {})
    for i in bad:
        pp["rejected"][i] = pp["poses"].pop(i)
    pp["heights_m"] = [pp["heights_m"][k] for k in keep]
    pp["tilt_deg"] = [pp["tilt_deg"][k] for k in keep]
    return bad


def relocalize_translation(R_n: np.ndarray, C_n: np.ndarray, R_x: np.ndarray, rays_n: np.ndarray,
                           rays_x: np.ndarray, rng=None) -> dict:
    """Pozycja kamery X z jednego sąsiada N przy znanych orientacjach (świat ← panorama) i znanej
    wysokości N nad podłogą (C_n[2]). Kierunek baseline: RANSAC na koplanarności promieni;
    długość: podłoga z triangulacji (jednostkowa baseline) ma wypaść na z=0.
    rays_*: promienie w ramkach kamer COLMAP (N×3)."""
    from yourlittlestep.geometry import CAM_FROM_PANO

    rng = rng or np.random.default_rng(0)
    a = rays_n @ (R_n @ CAM_FROM_PANO.T).T  # promienie w świecie
    b = rays_x @ (R_x @ CAM_FROM_PANO.T).T
    n = np.cross(a, b)
    nn = np.linalg.norm(n, axis=1)
    ok = nn > 1e-3
    a, b, n = a[ok], b[ok], n[ok] / nn[ok, None]
    if len(n) < 30:
        return {"error": "za mało dopasowań"}
    best_t, best_in = None, None
    for _ in range(400):
        i, j = rng.choice(len(n), 2, replace=False)
        t = np.cross(n[i], n[j])
        if np.linalg.norm(t) < 1e-6:
            continue
        t /= np.linalg.norm(t)
        inl = np.abs(n @ t) < 0.01
        if best_in is None or inl.sum() > best_in.sum():
            best_t, best_in = t, inl
    if best_in is None or best_in.sum() < 30:
        return {"error": "brak spójnego kierunku przesunięcia"}
    t = np.linalg.svd(n[best_in])[2][-1]  # dopracowanie na inlierach
    A, B = a, b  # do triangulacji wszystkie dopasowania; filtr niżej: błąd kątowy w obu kamerach

    def tri(tv):
        # d1·a − d2·b = t (środek N = 0, środek X = t)
        M = np.stack([A, -B], axis=2)  # K×3×2
        d = np.array([np.linalg.lstsq(M[k], tv, rcond=None)[0] for k in range(len(M))])
        return d

    d = tri(t)
    if (d > 0).all(1).mean() < 0.5:  # znak t z warunku „przed kamerą”
        t = -t
        d = tri(t)
    Xm = (d[:, :1] * A + (t + d[:, 1:] * B)) / 2  # środek odcinka między promieniami

    def ang(u, v):
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        return np.degrees(np.arccos(np.clip((u * v).sum(1), -1, 1)))

    err = np.maximum(ang(A, Xm), ang(B, Xm - t))
    # Blisko nadiru szycie panoram jest mniej dokładne → luźniejszy próg (punkty służą tylko do poziomu podłogi).
    front = (d > 0).all(1) & (err < 3.0)
    z_unit = d[:, 0] * A[:, 2]
    # Kandydaci na podłogę: przed obiema kamerami, poniżej N, promień ≥ 10° w dół.
    floor = front & (A[:, 2] < -0.17) & (z_unit < 0)
    if floor.sum() < 12:
        return {"error": f"za mało kandydatów podłogi ({int(floor.sum())})"}
    zf = np.sort(z_unit[floor])
    # Podłoga = NAJNIŻSZY istotny poziom (meble/łóżko leżą wyżej), nie najgęstszy.
    hist, edges = np.histogram(zf, bins=max(8, min(40, len(zf) // 5)))
    k = int(np.argmax(hist >= max(4, 0.3 * hist.max())))
    mode = (edges[k] + edges[k + 1]) / 2
    sel = np.abs(zf - mode) < max(0.12 * abs(mode), edges[1] - edges[0])
    if sel.sum() < 8:
        return {"error": f"za mało punktów podłogi ({int(sel.sum())})"}
    lam = C_n[2] / -float(np.median(zf[sel]))
    if not (0.15 < lam < 8.0):
        return {"error": f"odległość poza zakresem ({lam:.2f} m)"}
    return {"position": C_n + lam * t, "baseline_m": lam, "inliers": int(best_in.sum()), "floor_points": int(sel.sum()),
            "floor_spread": float(np.std(zf[sel]) / abs(mode))}


def solve_center_known_rotation(P: np.ndarray, rays: np.ndarray, rng=None, thr_deg: float = 1.0) -> dict:
    """Środek kamery z korespondencji 2D-3D przy znanej orientacji: promień b_i z C ma trafić w P_i.
    RANSAC (2 punkty) + LS na inlierach. P, rays: w świecie (N×3)."""
    rng = rng or np.random.default_rng(0)
    if len(P) < 6:
        return {"error": f"za mało punktów 3D ({len(P)})"}

    def ls(idx):
        A = np.zeros((3, 3))
        b = np.zeros(3)
        for i in idx:
            M = np.eye(3) - np.outer(rays[i], rays[i])
            A += M
            b += M @ P[i]
        return np.linalg.lstsq(A, b, rcond=None)[0]

    def inliers(C):
        v = P - C
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return np.degrees(np.arccos(np.clip((v * rays).sum(1), -1, 1))) < thr_deg

    best = None
    for _ in range(300):
        C = ls(rng.choice(len(P), 2, replace=False))
        inl = inliers(C)
        if best is None or inl.sum() > best.sum():
            best = inl
    if best.sum() < 6:
        return {"error": f"za mało zgodnych punktów 3D ({int(best.sum())}/{len(P)})"}
    C = ls(np.flatnonzero(best))
    inl = inliers(C)
    C = ls(np.flatnonzero(inl))
    return {"position": C, "inliers": int(inl.sum()), "total": len(P)}


def _relocalize(work: Path, pp: dict, rec=None, pid_row: dict | None = None, min_inliers: int = 60) -> list[str]:
    """Odzyskuje pozycje odrzuconych kamer (orientacja jest dobra). Kolejno:
    1) duplikat (brak paralaksy z sąsiadem) → pozycja sąsiada,
    2) punkty 3D modelu widziane przez sąsiadów (2D-3D, znana orientacja) → pewna,
    3) jeden sąsiad + poziom podłogi → przybliżona (oznaczona)."""
    import pycolmap

    from yourlittlestep.geometry import CAM_FROM_PANO

    rejected = pp.get("rejected", {})
    if not rejected:
        return []
    from PIL import Image

    w, h = Image.open(next((work / "images").glob("*.jpg"))).size
    cam = pycolmap.Camera(model="EQUIRECTANGULAR", width=w, height=h, params=[w, h])
    rec_imgs = {Path(i.name).stem: i for i in rec.images.values()} if rec is not None else {}
    errors = pp.setdefault("reloc_errors", {})
    fixed = []
    with pycolmap.Database.open(work / "database.db") as db:
        ids = {Path(i.name).stem: i.image_id for i in db.read_all_images()}
        for x, xpose in list(rejected.items()):
            Rx = np.array(xpose["rotation"])
            to_w_x = (Rx @ CAM_FROM_PANO.T).T
            nbs = []
            for nb in pp["poses"]:
                lo, hi = sorted((ids[nb], ids[x]))
                if db.exists_two_view_geometry(lo, hi):
                    m = db.read_two_view_geometry(lo, hi).inlier_matches
                    if len(m) >= 30:
                        nbs.append((len(m), nb, m if ids[nb] < ids[x] else m[:, ::-1]))
            nbs.sort(key=lambda t: -t[0])
            if not nbs:
                errors[x] = "brak sąsiadów"
                continue
            kx_all = db.read_keypoints(ids[x])[:, :2]
            result = None
            # 1) duplikat
            n_in, nb, m = nbs[0]
            npose = pp["poses"][nb]
            a = cam.cam_ray_from_img(db.read_keypoints(ids[nb])[m[:, 0], :2]) @ (np.array(npose["rotation"]) @ CAM_FROM_PANO.T).T
            b = cam.cam_ray_from_img(kx_all[m[:, 1]]) @ to_w_x
            par = np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))
            if np.median(par) < 0.3:
                result = (np.array(npose["position"]), f"duplikat {nb}", "pewna")
            # 2) 2D-3D przez punkty sąsiadów
            if result is None and rec is not None and pid_row is not None:
                x_img_id = rec_imgs[x].image_id if x in rec_imgs else None
                P, R = [], []
                seen = set()
                for _, nb2, m2 in nbs:
                    if nb2 not in rec_imgs:
                        continue
                    im = rec_imgs[nb2]
                    for kn, kx in m2:
                        p2 = im.points2D[int(kn)]
                        if not p2.has_point3D() or p2.point3D_id in seen:
                            continue
                        others = {e.image_id for e in rec.points3D[p2.point3D_id].track.elements} - {x_img_id}
                        if len(others) < 2:  # punkt musi być wyznaczony przez ≥2 inne kamery
                            continue
                        seen.add(p2.point3D_id)
                        P.append(pp["points"][pid_row[p2.point3D_id]])
                        R.append(kx)
                if len(P) >= 6:
                    rays = cam.cam_ray_from_img(kx_all[np.array(R)]) @ to_w_x
                    r = solve_center_known_rotation(np.array(P, float), rays)
                    if "error" not in r:
                        result = (r["position"], f"punkty 3D ({r['inliers']}/{r['total']})", "pewna")
                    else:
                        errors[x] = r["error"]
            # 3) podłoga: z ≥2 sąsiadów wymagana zgodność; z jednego → przybliżona
            if result is None:
                est = []
                for n2, nb2, m2 in nbs[:3]:
                    if n2 < min_inliers:
                        continue
                    p2 = pp["poses"][nb2]
                    rn = cam.cam_ray_from_img(db.read_keypoints(ids[nb2])[m2[:, 0], :2])
                    rx = cam.cam_ray_from_img(kx_all[m2[:, 1]])
                    r = relocalize_translation(np.array(p2["rotation"]), np.array(p2["position"]), Rx, rn, rx)
                    if "error" in r:
                        errors[x] = r["error"]
                    else:
                        est.append((r, nb2))
                if len(est) >= 2:
                    (r1, n1), (r2, _) = est[0], est[1]
                    gap = np.linalg.norm(r1["position"] - r2["position"])
                    if gap < max(0.10, 0.1 * min(r1["baseline_m"], r2["baseline_m"])):
                        result = ((r1["position"] + r2["position"]) / 2, f"poziom podłogi (2 sąsiadów, zgodność {gap*100:.0f} cm)", "pewna")
                    else:
                        errors[x] = f"niezgodne szacunki z podłogi ({gap*100:.0f} cm)"
                elif len(est) == 1 and len(nbs) == 1:
                    r1, n1 = est[0]
                    result = (r1["position"], f"poziom podłogi z {n1} ({r1['floor_points']} pkt)", "przybliżona")
            if result is None:
                continue
            pos, src, conf = result
            if abs(pos[2] - np.median(pp["heights_m"] or [pos[2]])) > HEIGHT_TOL_M:
                errors[x] = "niespójna wysokość po relokalizacji"
                continue
            pp["poses"][x] = {"position": [round(float(v), 4) for v in pos], "rotation": xpose["rotation"],
                              "source": src, "confidence": conf}
            pp["heights_m"].append(float(pos[2]))
            del rejected[x]
            errors.pop(x, None)
            fixed.append(x)
    return fixed


def _proxy_radius(rec, pp: dict, pid_row: dict) -> None:
    """Promień bryły zastępczej viewera per scena: mediana poziomej odległości do widzianych punktów
    na wysokości ścian (0,2–2,3 m), ograniczona do 1–6 m."""
    P = pp["points"]
    for im in rec.images.values():
        sid = Path(im.name).stem
        pose = pp["poses"].get(sid)
        if not pose:
            continue
        C = np.array(pose["position"])
        rows = [pid_row[p.point3D_id] for p in im.points2D if p.has_point3D()]
        if not rows:
            continue
        Q = P[rows]
        Q = Q[(Q[:, 2] > 0.2) & (Q[:, 2] < 2.3)]
        if len(Q) < 10:
            continue
        d = np.hypot(Q[:, 0] - C[0], Q[:, 1] - C[1])
        pose["radius"] = round(float(np.clip(np.median(d), 1.0, 6.0)), 3)


def _pose_check(rec, pp: dict, pid_index: dict) -> float:
    """Mediana błędu kątowego [°]: kierunek do punktu z pozy (konwencja viewera) vs piksel obserwacji."""
    from yourlittlestep.geometry import yaw_pitch_in_pano

    errs = []
    P = pp["points"]
    for im in rec.images.values():
        sid = Path(im.name).stem
        pose = pp["poses"].get(sid)
        if not pose:
            continue
        R, C = np.array(pose["rotation"]), np.array(pose["position"])
        w, h = im.camera.width, im.camera.height
        for p2 in im.points2D[::20]:
            if not p2.has_point3D():
                continue
            yaw, pitch = yaw_pitch_in_pano(R, C, P[pid_index[p2.point3D_id]])
            u, v = p2.xy
            dy = (yaw - (u / w - 0.5) * 360 + 180) % 360 - 180
            dp = pitch - (0.5 - v / h) * 180
            errs.append(math.hypot(dy * math.cos(math.radians(pitch)), dp))
    return float(np.median(errs)) if errs else float("nan")


def _emit(progress: Progress | None, stage: str, frac: float, msg: str = ""):
    if progress:
        base, w, label = _stage_base(stage)
        progress(stage, base + w * min(max(frac, 0.0), 1.0), msg or label)


def _dense_step(work, poses, layout, duplicates, furniture, paths, params, progress, stats, warnings):
    """Tryb GPU: gęste meble z COLMAP CUDA; błąd → zostają meble trybu uniwersalnego."""
    from yourlittlestep import dense

    ok, why = dense.available()
    if not ok:
        warnings.append(f"Gęste 3D niedostępne ({why}) — użyto trybu uniwersalnego.")
        stats["dense"] = f"niedostępne: {why}"
        return furniture
    _emit(progress, "dense", 0.0)
    try:
        F = dense.build_dense(work, poses, layout, duplicates, furniture, paths, params.nadir_cap_deg,
                              lambda f, m="": _emit(progress, "dense", f, f"Gęste 3D (GPU) · {m}" if m else "Gęste 3D (GPU)"),
                              tier=params.dense_quality)
    except Exception as e:  # noqa: BLE001
        warnings.append(f"Gęste 3D (GPU) nie powiodło się — użyto trybu uniwersalnego.\nPrzyczyna: {str(e)[:700]}")
        stats["dense"] = f"błąd: {str(e)[:700]}"
        return furniture
    stats["dense"] = "ok"
    stats["dense_tier"] = F.get("dense_tier")
    stats["dense_refs"] = F.get("dense_refs")
    if F.get("dense_rate_s"):
        stats["dense_rate_s"] = F["dense_rate_s"]
    stats["dense_points"] = F.get("dense_points", 0)
    stats["dense_rooms"] = sum(1 for r in F["rooms"].values() if r.get("mode") == "dense")
    return F


def run_pipeline(scenes: list[tuple[str, str]], work: Path, params: SfmParams, progress: Progress | None = None) -> dict:
    t0 = time.time()
    devices.CURRENT["device"] = params.device
    devices.USED.clear()
    from yourlittlestep import dense as _dense

    _dense_on[0] = params.device == "gpu" and _dense.available()[0]
    timings: dict[str, float] = {}
    _last = [time.time(), None]

    def _tick(stage: str | None):  # czasy etapów (porównanie CPU / GPU)
        now = time.time()
        if _last[1]:
            timings[_last[1]] = round(timings.get(_last[1], 0) + now - _last[0], 1)
        _last[0], _last[1] = now, stage

    _orig = progress

    def progress(st, f, m):  # noqa: F811
        if st != _last[1]:
            _tick(st)
        if _orig:
            _orig(st, f, m)

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    sig = signature(scenes, params)
    # Wewnętrznie pracujemy na kluczach plików; na końcu mapujemy z powrotem na id scen.
    key_of = {sid: file_key(path) for sid, path in scenes}
    sid_of = {k: sid for sid, k in key_of.items()}
    scenes = [(key_of[sid], path) for sid, path in scenes]
    _emit(progress, "prep", 0.0)
    prepare_images(scenes, work, params, lambda f: _emit(progress, "prep", f))
    rec = run_colmap(work, params, progress)
    _emit(progress, "analysis", 0.0)
    cams = {}
    for im in rec.images.values():
        if im.has_pose:
            sid = Path(im.name).stem
            cams[sid] = (im.cam_from_world().rotation.matrix(), im.projection_center())
    pid_list = list(rec.points3D.keys())
    pts = np.array([rec.points3D[i].xyz for i in pid_list]) if pid_list else np.zeros((0, 3))
    order = [sid for sid, _ in scenes]
    pp = postprocess(cams, pts, order, params.camera_height_m)
    pose_err = _pose_check(rec, pp, {pid: k for k, pid in enumerate(pid_list)})
    uncertain = _reject_outliers(pp)
    relocalized = _relocalize(work, pp, rec, {pid: k for k, pid in enumerate(pid_list)})
    _proxy_radius(rec, pp, {pid: k for k, pid in enumerate(pid_list)})
    approx = [r for r in relocalized if pp["poses"][r].get("confidence") == "przybliżona"]
    uncertain = [u for u in uncertain if u not in relocalized]

    missing = [sid for sid in order if sid not in pp["poses"]]
    if uncertain:
        warnings_pre = [f"Niepewna pozycja {len(uncertain)} zdjęć: pominięte."]
    else:
        warnings_pre = []
    heights = np.array(pp["heights_m"])
    tilts = np.array(pp["tilt_deg"])
    stats = {
        "registered": len(pp["poses"]), "total": len(order), "points": int(len(pts)),
        "reproj_error_px": round(float(rec.compute_mean_reprojection_error()), 3),
        "tilt_median_deg": round(float(np.median(tilts)), 2), "tilt_max_deg": round(float(tilts.max()), 2),
        "height_std_cm": round(float(heights.std() * 100), 1),
        "pose_check_deg": round(pose_err, 3),
        "duration_s": round(time.time() - t0, 1), "camera_height_m": params.camera_height_m,
        "uncertain": uncertain, "relocalized": relocalized, "approximate": approx,
    }
    warnings = list(warnings_pre)
    if approx:
        warnings.append(f"Przybliżona pozycja {len(approx)} zdjęć (słabe połączenie z resztą): sprawdź na rzucie.")
    if missing and len(missing) > len(uncertain):
        warnings.append(f"Nie udało się ustawić {len(missing)} z {len(order)} zdjęć.")
    if stats["tilt_max_deg"] > 3:
        warnings.append(f"Duże odchylenie od pionu ({stats['tilt_max_deg']}°): sprawdź poziomowanie horyzontu.")
    if stats["height_std_cm"] > 5:
        warnings.append(f"Niespójna wysokość kamer (±{stats['height_std_cm']} cm): skala może być niedokładna.")
    if pose_err > 0.5:
        warnings.append(f"Niespójność orientacji ({pose_err:.2f}°): błąd wewnętrzny, zgłoś projekt.")
    if len(pts) < 500:
        warnings.append("Mało punktów 3D: wynik może być niestabilny.")
    pairs = _read_pairs(work)
    sharp = _sharpness(work, [sid for sid in order if sid in pp["poses"]])
    from yourlittlestep.layout import estimate_scale
    from yourlittlestep.tour import build_tour

    # Obrysy HorizonNet są metryczne niezależnie od SfM → kontrola (i korekta) skali pozycji.
    _emit(progress, "layout", 0.0)
    outlines = floor_outlines(work, pp["poses"], lambda f: _emit(progress, "layout", 0.8 * f))
    if outlines is not None:
        C = {s: np.array(p["position"][:2]) for s, p in pp["poses"].items()}
        sc = estimate_scale(outlines[0], C, pairs)
        stats["scale_check"] = round(sc["scale"], 4)
        stats["scale_check_err"] = sc["score"]
        stats["scale_check_err_at_1"] = sc["score_at_1"]
        # korekta tylko przy wyraźnej poprawie zgodności (koszt = mediana |log| błędu odległości do ścian)
        if sc["pairs"] >= 2 and not sc.get("at_bound") and abs(sc["scale"] - 1) > 0.03 and sc["score"] < 0.8 * sc["score_at_1"]:
            k = sc["scale"]
            for p in pp["poses"].values():
                p["position"][0] = round(p["position"][0] * k, 4)
                p["position"][1] = round(p["position"][1] * k, 4)
                if "radius" in p:
                    p["radius"] = round(p["radius"] * k, 3)
            pp["points"][:, :2] *= k
            stats["scale_corrected"] = round(k, 4)
            warnings.append(f"Skala z chmury punktów była niedokładna: poprawiono o {abs(k - 1) * 100:.0f}% na podstawie obrysów pomieszczeń.")
    tour = build_tour(pp["poses"], pairs, sharp, order)
    layout = run_layout(work, pp["poses"], tour, pairs, outlines=outlines) if outlines is not None else None
    if layout is None:
        warnings.append("Brak modelu obrysu pomieszczeń: rzut i dollhouse niedostępne (uruchom tools/build_models.py).")
    else:
        if layout["removed_edges"]:  # przejścia przez ściany → przebudowa spaceru bez nich (o ile zostaje spójny)
            t2 = build_tour(pp["poses"], pairs, sharp, order, {frozenset(e) for e in layout["removed_edges"]})
            if t2["components"] <= tour["components"]:
                tour = t2
        for sid, rid in layout["room_of"].items():
            if sid in pp["poses"]:
                pp["poses"][sid]["room"] = rid
                pp["poses"][sid]["ceiling"] = next(r["ceiling_m"] for r in layout["rooms"] if r["id"] == rid)
        stats["rooms"] = len(layout["rooms"])
        stats["doors"] = len(layout["openings"])
        stats["area_m2"] = round(sum(r["area_m2"] for r in layout["rooms"]), 2)
        stats["walls_removed_links"] = len(layout["removed_edges"])
    furniture = None
    if layout is not None:
        _emit(progress, "furniture", 0.0)
        try:
            from yourlittlestep.furniture import build_furniture

            furniture = build_furniture(work, pp["poses"], layout, tour["duplicates"], lambda f: _emit(progress, "furniture", f))
        except Exception as e:  # noqa: BLE001 — meble są dodatkiem: błąd nie może zatrzymać reszty
            warnings.append(f"Meble 3D niedostępne: {e}")
        if params.device == "gpu":
            furniture = _dense_step(work, pp["poses"], layout, tour["duplicates"], furniture, dict(scenes), params,
                                    progress, stats, warnings)
        if furniture:
            stats["furniture_m2"] = round(sum(r["area_m2"] for r in furniture["rooms"].values()), 2)
    stats["tour_links"] = len(tour["edges"])
    stats["tour_duplicates"] = len(tour["duplicates"])
    stats["tour_components"] = tour["components"]
    if tour["components"] > 1:
        warnings.append(f"Spacer rozpada się na {tour['components']} części: brak połączenia między niektórymi pomieszczeniami.")
    np.savez_compressed(work / "points.npz", xyz=pp["points"])
    g = lambda k: sid_of.get(k, k)  # noqa: E731
    stats["uncertain"] = [g(k) for k in stats["uncertain"]]
    stats["relocalized"] = [g(k) for k in stats["relocalized"]]
    stats["approximate"] = [g(k) for k in stats["approximate"]]
    result = {"signature": sig, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "poses": {g(k): v for k, v in pp["poses"].items()},
              "tour": _rekey_tour(tour, sid_of), "layout": _rekey_layout(layout, sid_of) if layout else None,
              "furniture": _rekey_furniture(furniture, sid_of) if furniture else None, "pairs": [[g(a), g(b), n] for (a, b), n in pairs.items()],
              "missing": [g(k) for k in missing], "stats": stats, "warnings": warnings, "points_file": str(work / "points.npz")}
    _tick(None)
    result["stats"]["device"] = devices.describe(params.device)
    result["stats"]["providers"] = dict(devices.USED)
    result["stats"]["stage_s"] = timings
    (work / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    _emit(progress, "dense", 1.0, "Gotowe")
    return result


def worker_main(scenes, work, params_dict, queue) -> None:
    """Wejście procesu potomnego: komunikaty do kolejki („progress”|„done”|„error”, ...)."""
    try:
        res = run_pipeline(scenes, Path(work), SfmParams(**params_dict),
                           lambda st, f, m: queue.put(("progress", st, f, m)))
        queue.put(("done", res))
    except Exception as e:  # noqa: BLE001
        queue.put(("error", f"{e}\n\n{traceback.format_exc(limit=4)}"))


def _utf8_console() -> None:
    """Konsola Windows (cp1252) nie zna polskich znaków → UTF-8, a w razie czego zamiana znaków."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def cli(argv=None) -> int:
    import argparse

    _utf8_console()
    ap = argparse.ArgumentParser(prog="yourlittlestep.sfm")
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--height", type=float, default=1.60)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--spawn", action="store_true", help="licz w procesie potomnym (jak GUI)")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--dense-quality", choices=["auto", "fast", "standard", "high"], default="auto")
    a = ap.parse_args(argv)
    files = sorted(f for f in a.folder.iterdir() if f.suffix.lower() in (".jpg", ".jpeg"))
    scenes = [(f.stem, str(f)) for f in files]
    work = a.work or a.out.with_suffix(".work")
    params = SfmParams(camera_height_m=a.height, device=a.device, dense_quality=a.dense_quality)
    if a.spawn:
        import multiprocessing as mp
        from dataclasses import asdict

        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        proc = ctx.Process(target=worker_main, args=(scenes, str(work), asdict(params), q), daemon=True)
        proc.start()
        while True:
            msg = q.get()
            if msg[0] == "progress":
                print(f"[{msg[2]*100:5.1f}%] {msg[3]}", flush=True)
            elif msg[0] == "done":
                res = msg[1]
                break
            else:
                print(msg[1], flush=True)
                return 1
        proc.join(30)
    else:
        res = run_pipeline(scenes, work, params, lambda st, f, m: print(f"[{f*100:5.1f}%] {m}", flush=True))
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res["stats"], ensure_ascii=False))
    return 0 if not res["missing"] else 2


if __name__ == "__main__":
    raise SystemExit(cli())
