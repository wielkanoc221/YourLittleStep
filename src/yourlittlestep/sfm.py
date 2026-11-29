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

from yourlittlestep.geometry import CAM_FROM_PANO

PIPELINE_VERSION = 1  # zmiana → unieważnia cache rekonstrukcji


@dataclass
class SfmParams:
    max_size: int = 4096
    max_features: int = 16384
    peak_threshold: float = 0.004
    nadir_cap_deg: float = 12.0
    camera_height_m: float = 1.60  # skala (nie wchodzi do sygnatury cache)

    def signature_part(self) -> str:
        return f"v{PIPELINE_VERSION}|{self.max_size}|{self.max_features}|{self.peak_threshold}|{self.nadir_cap_deg}"


Progress = Callable[[str, float, str], None]  # (etap, 0..1 całości, opis)
STAGES = [("prep", 0.15, "Przygotowanie zdjęć"), ("features", 0.45, "Wykrywanie cech"),
          ("matching", 0.25, "Dopasowywanie zdjęć"), ("mapping", 0.10, "Wyznaczanie pozycji"),
          ("analysis", 0.05, "Analiza i skala")]


def _stage_base(stage: str) -> tuple[float, float, str]:
    acc = 0.0
    for s, w, label in STAGES:
        if s == stage:
            return acc, w, label
        acc += w
    raise KeyError(stage)


def signature(scenes: list[tuple[str, str]], params: SfmParams) -> str:
    h = hashlib.sha1(params.signature_part().encode())
    for sid, path in sorted(scenes):
        st = os.stat(path)
        h.update(f"{sid}|{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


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
    for i in bad:
        del pp["poses"][i]
    pp["heights_m"] = [pp["heights_m"][k] for k in keep]
    pp["tilt_deg"] = [pp["tilt_deg"][k] for k in keep]
    return bad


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


def run_pipeline(scenes: list[tuple[str, str]], work: Path, params: SfmParams, progress: Progress | None = None) -> dict:
    t0 = time.time()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    sig = signature(scenes, params)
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
        "uncertain": uncertain,
    }
    warnings = list(warnings_pre)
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
    np.savez_compressed(work / "points.npz", xyz=pp["points"])
    result = {"signature": sig, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "poses": pp["poses"],
              "missing": missing, "stats": stats, "warnings": warnings, "points_file": str(work / "points.npz")}
    (work / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    _emit(progress, "analysis", 1.0, "Gotowe")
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
    a = ap.parse_args(argv)
    files = sorted(f for f in a.folder.iterdir() if f.suffix.lower() in (".jpg", ".jpeg"))
    scenes = [(f.stem, str(f)) for f in files]
    work = a.work or a.out.with_suffix(".work")
    params = SfmParams(camera_height_m=a.height)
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
