"""Gęste 3D na karcie NVIDIA (CUDA): COLMAP PatchMatch Stereo na ściankach sześcianu panoram.

Przebieg: panoramy (znane pozy) → 8 widoków perspektywicznych na zdjęcie (4 poziome + 4 w dół) →
przestrzeń robocza COLMAP (PINHOLE, jawne listy zdjęć źródłowych, zakres głębi z rzutu) →
`colmap.exe patch_match_stereo` (CUDA, oficjalny build Windows) → fuzja (pycolmap, CPU) →
Poisson per pomieszczenie, przycięty do wnętrza (bez ścian / podłogi / sufitu, te daje rzut) →
siatki mebli w tym samym formacie co tryb uniwersalny + mapy głębi kamer z chmury punktów.

Bez Qt — uruchamiane w procesie SfM. Wyniki cache'owane w `work/dense` (patch match pomija gotowe mapy).
"""
from __future__ import annotations

import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from yourlittlestep import devices
from yourlittlestep.furniture import (DEPTH_H, DEPTH_W, camera_depth, equirect_dirs, face_dirs, sample_pano,
                                      write_mesh)

FACE_N = 1024  # bok widoku (px), FOV 90° — domyślny (próg „standard”)
VIEWS = [(k * math.pi / 2, 0.0) for k in range(4)] + [(math.pi / 4 + k * math.pi / 2, -math.pi / 4) for k in range(4)]
MAX_SRC = 8
# Progi jakości: koszt patch match ~ widoki_ref × źródła × piksele × iteracje × okno².
TIERS = {
    "fast": {"label": "Szybka", "n": 768, "src": 5, "iters": 3, "radius": 4, "refs": 4, "ws": "dense_fast"},
    "standard": {"label": "Standardowa", "n": 1024, "src": 8, "iters": 5, "radius": 5, "refs": 5, "ws": "dense"},
    "high": {"label": "Wysoka", "n": 1536, "src": 10, "iters": 5, "radius": 5, "refs": None, "ws": "dense_high"},
}


def auto_tier(nv: dict | None = None) -> str:
    """Próg wg karty: stare / ≤4 GB → szybka, do 10 GB → standardowa, mocniejsze → wysoka."""
    nv = nv or devices.detect_nvidia()
    mem, cap = nv.get("memory_mb", 0) or 0, nv.get("compute_cap") or 0
    if mem and mem < 5000 or cap and cap < 7.0:
        return "fast"
    if mem and mem < 11000:
        return "standard"
    return "high" if mem else "standard"


def estimate_minutes(tier: str, n_scenes: int, n_rooms: int, rate_s: float) -> int:
    """Szacowany czas patch match (min) z tempa zmierzonego wcześniej na tej karcie."""
    refs = n_scenes if TIERS[tier]["refs"] is None else min(n_scenes, max(n_rooms, 1) * TIERS[tier]["refs"])
    return max(1, round(tier_cost(tier, refs * len(VIEWS)) * rate_s / 60))


def tier_cost(tier: str, n_refs_views: int) -> float:
    """Względny koszt (standard, 1 widok = 1)."""
    t, b = TIERS[tier], TIERS["standard"]
    return n_refs_views * (t["src"] / b["src"]) * (t["n"] / b["n"]) ** 2 * (t["iters"] / b["iters"]) * \
        ((2 * t["radius"] + 1) / (2 * b["radius"] + 1)) ** 2
DEPTH_RANGE = (0.15, 12.0)
WALL_MARGIN, FLOOR_MARGIN, CEIL_MARGIN = 0.07, 0.04, 0.08  # to, co bliżej, należy do rzutu
DENSE_VERSION = 1
_M = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # ramka widoku ← kamera COLMAP (x prawo, y dół, z przód)


# ---------- gdzie jest COLMAP z CUDA ----------
def colmap_exe() -> Path | None:
    env = os.environ.get("YLS_COLMAP_CUDA")
    cands = [Path(env)] if env else []
    cands.append(Path(__file__).parent / "colmap_cuda" / "bin" / ("colmap.exe" if sys.platform == "win32" else "colmap"))
    return next((c for c in cands if c.is_file()), None)


def available() -> tuple[bool, str]:
    """(czy gęste 3D możliwe, powód jeśli nie)."""
    nv = devices.detect_nvidia()
    if not nv["available"]:
        return False, nv["reason"]
    if colmap_exe() is None:
        return False, "Brak modułu COLMAP CUDA w tej instalacji."
    cap = nv.get("compute_cap")
    if cap is not None and cap < 5.0:
        return False, f"Karta {nv.get('name')} jest za stara dla CUDA (compute {cap}, wymagane 5.0+)."
    if 0 < nv.get("memory_mb", 0) < 1800:
        return False, f"Za mało pamięci karty ({nv['memory_mb']} MB, wymagane 2 GB)."
    return True, ""


# ---------- geometria widoków ----------
def view_rotation(yaw: float, pitch: float) -> np.ndarray:
    """pano_from_cam (ramka panoramy ← kamera COLMAP widoku) — zgodna z furniture.face_dirs."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Ry = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]])
    return Ry @ Rp @ _M


def view_cams(poses: dict, ids: list[str]) -> list[dict]:
    """Lista widoków: nazwa, scena, R (cam_from_world), C, oś optyczna (świat)."""
    out = []
    for sid in ids:
        Rwp, C = np.array(poses[sid]["rotation"], float), np.array(poses[sid]["position"], float)
        for k, (yaw, pitch) in enumerate(VIEWS):
            Rwc = Rwp @ view_rotation(yaw, pitch)
            out.append({"name": f"{sid}_{k}.jpg", "sid": sid, "k": k, "R": Rwc.T, "C": C, "axis": Rwc[:, 2]})
    return out


def pick_sources(views: list[dict], room_of: dict, neighbours: dict, max_src: int = MAX_SRC,
                 refs: set | None = None, src_any: bool = False) -> dict[str, list[str]]:
    """Zdjęcia źródłowe dla widoków referencyjnych (domyślnie wszystkich): inne panoramy, baza 0.25–5 m,
    zbliżony kierunek, ten sam / sąsiedni pokój.

    Źródła tylko spośród referencyjnych (domyślnie): przebieg geometryczny COLMAP czyta mapy głębi
    źródeł — źródło bez własnej mapy kończy się awarią (0xC0000005). `src_any` = dowolna panorama
    (tylko przebieg fotometryczny, np. test rozdzielczości)."""
    src = {}
    for v in views:
        if refs is not None and v["sid"] not in refs:
            continue
        ra = room_of.get(v["sid"])
        cand = []
        for w in views:
            if w["sid"] == v["sid"] or (refs is not None and not src_any and w["sid"] not in refs):
                continue
            rb = room_of.get(w["sid"])
            if ra is not None and rb is not None and rb != ra and rb not in neighbours.get(ra, ()):
                continue
            b = float(np.linalg.norm(w["C"] - v["C"]))
            cosang = float(v["axis"] @ w["axis"])
            if not 0.25 <= b <= 5.0 or cosang < 0.35:
                continue
            # najlepiej: podobny kierunek i baza ~1–2 m (kąt triangulacji)
            cand.append((cosang - 0.25 * abs(math.log(b / 1.4)), w["name"]))
        cand.sort(reverse=True)
        src[v["name"]] = [n for _, n in cand[:max_src]]
    if not src_any:  # widok bez źródeł nie dostaje mapy → nie może być źródłem (do skutku)
        while True:
            dead = {k for k, x in src.items() if not x}
            pruned = {k: [n for n in x if n not in dead] for k, x in src.items()}
            if pruned == src:
                break
            src = pruned
    return src


# ---------- przestrzeń robocza ----------
def pseudo_points(views: list[dict], layout: dict, n: int, step: float = 0.3) -> tuple[np.ndarray, list[list]]:
    """Punkty pomocnicze na ścianach / podłodze / suficie z rzutu + widoczność w widokach.

    COLMAP (fuzja, zakresy głębi) wybiera sąsiednie widoki po wspólnych punktach rzadkiej chmury."""
    from shapely.geometry import Point, Polygon

    from yourlittlestep.furniture import layout_depth

    walls = np.array([w[:4] for w in layout["walls"]], float)
    pts = []
    for r in layout["rooms"]:
        ceil = r["ceiling_m"]
        poly = Polygon(r["polygon"])
        P = np.asarray(r["polygon"], float)
        for a, b in zip(P, np.roll(P, -1, 0)):
            L = np.linalg.norm(b - a)
            for s_ in np.arange(step / 2, L, step):
                xy = a + (b - a) * s_ / L
                inward = np.array([-(b - a)[1], (b - a)[0]]) / L * 0.01  # CCW → do środka
                for z in np.arange(0.2, ceil - 0.1, step):
                    pts.append([*(xy + inward), z])
        x0, y0, x1, y1 = poly.bounds
        for x in np.arange(x0 + step / 2, x1, step):
            for y in np.arange(y0 + step / 2, y1, step):
                if poly.contains(Point(x, y)):
                    pts += [[x, y, 0.01], [x, y, ceil - 0.01]]
    X = np.asarray(pts, float)
    tracks: list[list] = [[] for _ in X]
    ceil_of = max(r["ceiling_m"] for r in layout["rooms"])
    f = n / 2
    for vi, v in enumerate(views):
        Xc = (X - v["C"]) @ v["R"].T
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = Xc[:, :2] / z[:, None] * f + n / 2
        ok = (z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < n) & (uv[:, 1] >= 0) & (uv[:, 1] < n)
        idx = np.nonzero(ok)[0]
        if not len(idx):
            continue
        d = X[idx] - v["C"]
        dist = np.linalg.norm(d, axis=1)
        t = layout_depth(d / dist[:, None], v["C"], walls, ceil_of)
        vis = idx[np.abs(t - dist) < 0.06]
        for i in vis:
            tracks[i].append((vi, uv[i]))
    return X, tracks


def write_workspace(ws: Path, views: list[dict], sources: dict, panos: dict, nadir_cap_deg: float, n: int = FACE_N,
                    layout: dict | None = None):
    """images/, masks/, sparse/ (tekst), stereo/patch-match.cfg i fusion.cfg."""
    from PIL import Image

    (ws / "images").mkdir(parents=True, exist_ok=True)
    (ws / "masks").mkdir(exist_ok=True)
    (ws / "sparse").mkdir(exist_ok=True)
    for d in ("depth_maps", "normal_maps", "consistency_graphs"):
        (ws / "stereo" / d).mkdir(parents=True, exist_ok=True)
    cos_cap = math.cos(math.radians(nadir_cap_deg))
    by_sid: dict[str, list[dict]] = {}
    for v in views:
        by_sid.setdefault(v["sid"], []).append(v)
    for sid, vs in by_sid.items():
        if all((ws / "images" / v["name"]).exists() for v in vs):
            continue
        pano = panos[sid]() if callable(panos[sid]) else panos[sid]
        for v in vs:
            yaw, pitch = VIEWS[v["k"]]
            d = face_dirs(yaw, pitch, n)
            Image.fromarray(sample_pano(pano, d.astype(np.float32))).save(ws / "images" / v["name"], quality=95)
            m = np.where(-d[..., 2] > cos_cap, 0, 255).astype(np.uint8)  # statyw (nadir) poza fuzją
            Image.fromarray(m).save(ws / "masks" / f"{v['name']}.png")
    f = n / 2
    X, tracks = pseudo_points(views, layout, n) if layout else (np.zeros((0, 3)), [])
    obs: list[list] = [[] for _ in views]  # per widok: (x, y, id punktu)
    ptrack: list[list] = []
    for pid, tr in enumerate(tracks, 1):
        row = []
        for vi, uv in tr:
            row.append((vi + 1, len(obs[vi])))
            obs[vi].append((uv[0], uv[1], pid))
        ptrack.append(row)
    with open(ws / "sparse" / "cameras.txt", "w") as fc:
        fc.write(f"1 PINHOLE {n} {n} {f} {f} {n / 2} {n / 2}\n")
    with open(ws / "sparse" / "images.txt", "w") as fi:
        for i, v in enumerate(views, 1):
            q = _quat(v["R"])
            t = -v["R"] @ v["C"]
            fi.write(f"{i} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} 1 {v['name']}\n")
            fi.write(" ".join(f"{x:.2f} {y:.2f} {p}" for x, y, p in obs[i - 1]) + "\n")
    with open(ws / "sparse" / "points3D.txt", "w") as fp3:
        for pid, (x, row) in enumerate(zip(X, ptrack), 1):
            if len(row) >= 2:
                fp3.write(f"{pid} {x[0]:.4f} {x[1]:.4f} {x[2]:.4f} 128 128 128 0.5 " + " ".join(f"{a} {b}" for a, b in row) + "\n")
    with open(ws / "stereo" / "patch-match.cfg", "w") as fp:
        for v in views:
            if sources.get(v["name"]):
                fp.write(f"{v['name']}\n{', '.join(sources[v['name']])}\n")
    (ws / "stereo" / "fusion.cfg").write_text("".join(f"{v['name']}\n" for v in views if sources.get(v["name"])))


def _quat(R: np.ndarray) -> np.ndarray:
    """Kwaternion (w, x, y, z) z macierzy obrotu."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def write_map(path: Path, a: np.ndarray) -> None:
    """Format map COLMAP: „W&H&D&” + float32 (kanał, wiersz, kolumna)."""
    a = np.asarray(a, np.float32)
    if a.ndim == 2:
        a = a[..., None]
    h, w, d = a.shape
    with open(path, "wb") as f:
        f.write(f"{w}&{h}&{d}&".encode())
        f.write(np.ascontiguousarray(a.transpose(2, 0, 1)).astype("<f4").tobytes())


def read_map(path: Path) -> np.ndarray:
    raw = Path(path).read_bytes()
    m = re.match(rb"(\d+)&(\d+)&(\d+)&", raw)
    w, h, d = (int(x) for x in m.groups())
    a = np.frombuffer(raw[m.end():], "<f4", w * h * d).reshape(d, h, w)
    return a.transpose(1, 2, 0)


# ---------- CUDA: patch match ----------
def _kill_with_parent(proc: subprocess.Popen) -> None:
    """Windows: COLMAP ginie razem z procesem SfM (anulowanie w aplikacji = terminate rodzica)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        job = k32.CreateJobObjectW(None, None)

        class LIMIT(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

        class EXT(ctypes.Structure):
            _fields_ = [("Basic", LIMIT), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        info = EXT()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        k32.AssignProcessToJobObject(job, wintypes.HANDLE(proc._handle))
        _JOBS.append(job)  # uchwyt żyje tyle co proces SfM
    except Exception:  # noqa: BLE001
        pass


_JOBS: list = []


def patch_match(exe: Path, ws: Path, n_views: int, report=None, log: Path | None = None, tier: str = "standard",
                size: int | None = None, geom: bool = True) -> None:
    """report(frac, opis) — opis z szacowanym czasem do końca (z tempa dotychczasowych widoków)."""
    import time

    t = TIERS[tier]
    args = [str(exe), "patch_match_stereo", "--workspace_path", str(ws), "--workspace_format", "COLMAP",
            "--PatchMatchStereo.geom_consistency", "true" if geom else "false",
            "--PatchMatchStereo.filter", "true",
            "--PatchMatchStereo.depth_min", str(DEPTH_RANGE[0]), "--PatchMatchStereo.depth_max", str(DEPTH_RANGE[1]),
            "--PatchMatchStereo.max_image_size", str(size or t["n"]), "--PatchMatchStereo.window_radius", str(t["radius"]),
            "--PatchMatchStereo.num_iterations", str(t["iters"]), "--PatchMatchStereo.filter_min_ncc", "0.07",
            "--PatchMatchStereo.cache_size", "8", "--PatchMatchStereo.gpu_index", "0"]
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                            cwd=str(exe.parent), **kw)
    _kill_with_parent(proc)
    tail: list[str] = []
    errs: list[str] = []
    seen = 0
    t0, first = time.time(), None
    with open(log or os.devnull, "a", encoding="utf-8") as lf:
        for line in proc.stdout:
            lf.write(line)
            tail = (tail + [line.rstrip()])[-25:]
            if _ERR.search(line):
                errs.append(_strip_glog(line))
            m = re.search(r"Processing view (\d+) / (\d+)", line)
            if m and report:
                seen += 1  # dwa przebiegi (fotometryczny + geometryczny); gotowe mapy z cache są pomijane szybko
                total = (2 if geom else 1) * max(int(m.group(2)), 1)
                now = time.time()
                first = first or now
                eta = ""
                if seen > 3 and now - first > 20:
                    rate = (now - first) / (seen - 1)
                    left = int(rate * (total - seen))
                    eta = f" · zostało ok. {left // 3600} h {left % 3600 // 60:02d} min" if left >= 3600 else \
                        f" · zostało ok. {max(left // 60, 1)} min"
                report(min(seen / total, 1.0), f"widok {seen}/{total}{eta}")
    code = proc.wait()
    if code != 0:
        msg = " | ".join(dict.fromkeys(errs))[:400] or _strip_glog(next((t for t in reversed(tail) if t), ""))
        raise RuntimeError(f"{explain(msg, code)} [kod {code}; pełny log: {log}]")


_ERR = re.compile(r"^[EF]\d{8}|error|Error|ERROR|Check failed|CUDA|cuda|exception|Exception")


def _strip_glog(line: str) -> str:
    """„E20261202 21:58:35.59 1904 plik.cc:65] treść” → „treść”."""
    return re.sub(r"^[IWEF]\d{8} [\d:.]+\s+\d+ [^\]]+\]\s*", "", line.strip())


def explain(msg: str, code: int) -> str:
    """Komunikat dla użytkownika z typowych błędów CUDA."""
    m = msg.lower()
    if "no kernel image" in m or "invalid device function" in m or "unsupported gpu architecture" in m:
        return "Karta nieobsługiwana przez tę wersję CUDA (zbyt stara architektura)"
    if "out of memory" in m:
        return "Za mało pamięci karty graficznej"
    if "insufficient for cuda runtime" in m or "driver version" in m:
        return "Sterownik NVIDIA za stary — zaktualizuj sterownik"
    if code in (-1073741515, 3221225781):  # 0xC0000135: brak DLL
        return "Brak biblioteki DLL modułu COLMAP"
    if code in (-1073741819, 3221225477):  # 0xC0000005
        return "COLMAP przerwał pracę (naruszenie pamięci) — zgłoś log"
    return msg or "COLMAP CUDA zakończył się błędem"


# ---------- fuzja i siatki ----------
def fuse(ws: Path, n: int = FACE_N) -> tuple[np.ndarray, np.ndarray]:
    """Chmura punktów (N×3) i normalne (N×3) z map głębi geometric (pycolmap, CPU)."""
    import pycolmap

    o = pycolmap.StereoFusionOptions()
    o.min_num_pixels = 3
    o.max_reproj_error = 2.0
    o.max_depth_error = 0.02
    o.max_normal_error = 15.0
    o.mask_path = str(ws / "masks")
    o.max_image_size = n
    out = ws / "fused.ply"
    pycolmap.stereo_fusion(str(out), str(ws), "COLMAP", "option-all", "geometric", o, "PLY")
    return read_ply_points(out)


def read_ply_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    v, _, props = _read_ply(path)
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    nrm = np.stack([v["nx"], v["ny"], v["nz"]], 1).astype(np.float32) if "nx" in props else np.zeros_like(xyz)
    return xyz, nrm


_PLY_T = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1", "char": "i1",
          "int8": "i1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4",
          "uint": "u4", "uint32": "u4"}


def _read_ply(path: Path):
    """Minimalny czytnik PLY (binary_little_endian / ascii): wierzchołki + trójkąty."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header") + len(b"end_header")
    end = raw.index(b"\n", end) + 1
    head = raw[:end].decode("ascii", "replace").splitlines()
    fmt = next(l.split()[1] for l in head if l.startswith("format"))
    elems, cur = [], None
    for l in head:
        p = l.split()
        if p[:1] == ["element"]:
            cur = {"name": p[1], "n": int(p[2]), "props": []}
            elems.append(cur)
        elif p[:1] == ["property"] and cur is not None:
            cur["props"].append(("list", p[2], p[3], p[4]) if p[1] == "list" else (p[1], p[2]))
    verts, faces, props = {}, np.zeros((0, 3), np.uint32), []
    if fmt == "ascii":
        rows = raw[end:].decode("ascii").split("\n")
        i = 0
        for e in elems:
            if e["name"] == "vertex":
                a = np.loadtxt(rows[i:i + e["n"]], ndmin=2)
                props = [p[1] for p in e["props"]]
                verts = {k: a[:, j] for j, k in enumerate(props)}
            elif e["name"] == "face":
                faces = np.array([[int(x) for x in r.split()[1:4]] for r in rows[i:i + e["n"]]], np.uint32).reshape(-1, 3)
            i += e["n"]
        return verts, faces, props
    off = end
    for e in elems:
        if all(p[0] != "list" for p in e["props"]):
            dt = np.dtype([(p[1], "<" + _PLY_T[p[0]]) for p in e["props"]])
            a = np.frombuffer(raw, dt, e["n"], off)
            off += dt.itemsize * e["n"]
            if e["name"] == "vertex":
                props = [p[1] for p in e["props"]]
                verts = {k: a[k] for k in props}
        else:  # ściany: zakładamy same trójkąty z listą jako jedyną właściwością
            p = e["props"][0]
            ct, it = np.dtype("<" + _PLY_T[p[1]]), np.dtype("<" + _PLY_T[p[2]])
            dt = np.dtype([("c", ct), ("i", it, 3)])
            a = np.frombuffer(raw, dt, e["n"], off)
            if e["n"] and (a["c"] != 3).any():
                raise ValueError("PLY: tylko trójkąty")
            off += dt.itemsize * e["n"]
            if e["name"] == "face":
                faces = a["i"].astype(np.uint32)
    return verts, faces, props


def interior_points(xyz: np.ndarray, nrm: np.ndarray, room: dict) -> np.ndarray:
    """Maska punktów mebli: we wnętrzu pokoju, z dala od ścian, podłogi i sufitu."""
    import shapely
    from shapely.geometry import Polygon

    poly = Polygon(room["polygon"]).buffer(-WALL_MARGIN)
    if poly.is_empty:
        return np.zeros(len(xyz), bool)
    zok = (xyz[:, 2] > FLOOR_MARGIN) & (xyz[:, 2] < room["ceiling_m"] - CEIL_MARGIN)
    idx = np.nonzero(zok)[0]
    inside = shapely.contains_xy(poly, xyz[idx, 0], xyz[idx, 1])
    m = np.zeros(len(xyz), bool)
    m[idx[inside]] = True
    return m


def room_mesh(xyz: np.ndarray, nrm: np.ndarray, room: dict, tmp: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Poisson z punktów mebli pokoju, przycięty do bliskości punktów i do wnętrza."""
    import pycolmap
    from scipy.spatial import cKDTree

    if len(xyz) < 500:
        return None
    p_in = tmp / f"pts_{room['id']}.ply"
    _write_ply_points(p_in, xyz, nrm)
    p_out = tmp / f"mesh_{room['id']}.ply"
    o = pycolmap.PoissonMeshingOptions()
    o.depth = 9
    o.trim = 0  # przycinanie własne: odległość od zmierzonych punktów
    o.point_weight = 2.0
    pycolmap.poisson_meshing(str(p_in), str(p_out), o)
    v, f, _ = _read_ply(p_out)
    if not len(f):
        return None
    V = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    # trójkąty daleko od zmierzonych punktów = wymysł Poissona → precz
    dist, _ = cKDTree(xyz).query(V, k=1)
    keep_v = (dist < 0.05) & interior_points(V, None, room)
    f = f[keep_v[f].all(1)]
    f = _drop_small_components(f, len(V), min_tris=40)
    if not len(f):
        return None
    used = np.unique(f)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[f].astype(np.uint32)


def _drop_small_components(f: np.ndarray, nv: int, min_tris: int) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if not len(f):
        return f
    a = np.r_[f[:, 0], f[:, 1], f[:, 2]]
    b = np.r_[f[:, 1], f[:, 2], f[:, 0]]
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(nv, nv)), directed=False)
    cnt = np.bincount(lab[f[:, 0]], minlength=lab.max() + 1)
    return f[cnt[lab[f[:, 0]]] >= min_tris]


def _write_ply_points(path: Path, xyz: np.ndarray, nrm: np.ndarray) -> None:
    hdr = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\n"
           "property float z\nproperty float nx\nproperty float ny\nproperty float nz\nend_header\n")
    with open(path, "wb") as f:
        f.write(hdr.encode())
        f.write(np.hstack([xyz, nrm]).astype("<f4").tobytes())


def points_depth(C: np.ndarray, R: np.ndarray, xyz: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Mapa głębi kamery (equirect) = min(rzut, punkty gęstej chmury) → test zasłonięcia przy teksturowaniu."""
    d = (xyz - C) @ R  # ramka panoramy
    r = np.linalg.norm(d, axis=1)
    ok = (r > 0.2) & (r < 20)
    d, r = d[ok], r[ok]
    yaw = np.arctan2(d[:, 0], d[:, 1])
    pitch = np.arcsin(np.clip(d[:, 2] / r, -1, 1))
    u = ((yaw / (2 * np.pi) + 0.5) * DEPTH_W).astype(np.int32) % DEPTH_W
    v = np.clip(((0.5 - pitch / np.pi) * DEPTH_H).astype(np.int32), 0, DEPTH_H - 1)
    dm = np.full(DEPTH_H * DEPTH_W, np.inf, np.float32)
    np.minimum.at(dm, v * DEPTH_W + u, r.astype(np.float32))
    cnt = np.bincount(v * DEPTH_W + u, minlength=DEPTH_H * DEPTH_W)
    dm[cnt < 2] = np.inf  # pojedyncze punkty = szum
    return np.minimum(base, dm.reshape(DEPTH_H, DEPTH_W))


# ---------- całość ----------
def pick_refs(layout: dict, poses: dict, ids: list[str], per_room: int | None) -> set:
    """Panoramy, dla których liczymy mapy głębi: do `per_room` na pokój o najlepszym pokryciu (reszta = tylko źródła)."""
    if per_room is None:
        return set(ids)
    from yourlittlestep.furniture import pick_cams

    ok = set(ids)
    refs = set()
    for r in layout["rooms"]:
        refs |= set(pick_cams([s for s in r["scenes"] if s in ok], poses, per_room))
    return refs or ok


def build_dense(work: Path, poses: dict, layout: dict, duplicates: dict, furniture: dict | None, sources_of: dict,
                nadir_cap_deg: float, report=None, tier: str | None = None) -> dict:
    """Gęste meble dla pokoi; zwraca słownik w formacie furniture (rooms/depth). Wyjątek = brak trybu gęstego."""
    exe = colmap_exe()
    if exe is None:
        raise RuntimeError("brak COLMAP CUDA")
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    tier = tier if tier in TIERS else auto_tier()
    T = TIERS[tier]
    n = T["n"]
    ws = work / T["ws"]
    ws.mkdir(exist_ok=True)
    rooms = layout["rooms"]
    room_of = {s: r["id"] for r in rooms for s in r["scenes"]}
    neighbours: dict = {}
    for o in layout.get("openings", []):
        a, b = o.get("rooms", [None, None])[:2] if isinstance(o.get("rooms"), list) else (None, None)
        if a and b:
            neighbours.setdefault(a, set()).add(b)
            neighbours.setdefault(b, set()).add(a)
    ids = [s for s in poses if s not in duplicates and s in sources_of]
    views = view_cams(poses, ids)
    refs = pick_refs(layout, poses, ids, T["refs"])
    src = pick_sources(views, room_of, neighbours, T["src"], refs)

    def loader(sid):
        def f():
            im = Image.open(sources_of[sid])
            im.draft("RGB", (4 * n, 2 * n))
            im = im.convert("RGB")
            if im.width > 4 * n:
                im = im.resize((4 * n, 2 * n), Image.Resampling.LANCZOS)
            return np.asarray(im)
        return f

    def rep(f, msg=""):
        if report:
            report(f, msg)

    lab = f"{T['label']}: {len(refs)}/{len(ids)} zdjęć"
    rep(0.0, f"{lab} · przygotowanie widoków")
    write_workspace(ws, views, src, {s: loader(s) for s in ids}, nadir_cap_deg, n=n, layout=layout)
    rep(0.08, lab)
    cached = len(list((ws / "stereo" / "depth_maps").glob("*.geometric.bin")))
    import time as _t

    t_pm = _t.time()
    patch_match(exe, ws, len(src), lambda f, m="": rep(0.08 + 0.72 * f, f"{lab} · {m}"), ws / "patch_match.log", tier)
    t_pm = _t.time() - t_pm
    rep(0.80, f"{lab} · fuzja chmury punktów")
    xyz, nrm = fuse(ws, n)
    rep(0.86, f"{lab} · siatki mebli")
    F = assemble(work, xyz, nrm, poses, layout, furniture, lambda f: rep(0.86 + 0.14 * f, f"{lab} · siatki mebli"), ws)
    F["dense_tier"] = tier
    F["dense_refs"] = len(refs)
    if cached == 0 and t_pm > 30:  # tempo karty: sekundy na jednostkę kosztu (do szacowania czasu w oknie wyboru)
        F["dense_rate_s"] = round(t_pm / max(tier_cost(tier, len(src)), 1e-6), 2)
    return F


def assemble(work: Path, xyz, nrm, poses, layout, furniture, report=None, ws: Path | None = None) -> dict:
    """Chmura → siatki per pokój + mapy głębi; zastępuje siatki trybu uniwersalnego tam, gdzie się udało."""
    ws = ws or work / "dense"
    ws.mkdir(parents=True, exist_ok=True)
    out_dir = work / "furniture"
    out_dir.mkdir(exist_ok=True)
    walls = np.array([w[:4] for w in layout["walls"]], float)
    base = furniture or {"rooms": {}, "depth": {}, "depth_size": [DEPTH_W, DEPTH_H]}
    rooms_out = dict(base["rooms"])
    from yourlittlestep.furniture import pick_cams

    n_dense = 0
    for i, r in enumerate(layout["rooms"]):
        m = interior_points(xyz, nrm, r)
        res = room_mesh(xyz[m], nrm[m], r, ws)
        if report:
            report(0.7 * (i + 1) / len(layout["rooms"]))
        if res is None:
            continue
        V, T = res
        p = out_dir / f"dense_{r['id']}.bin"
        write_mesh(p, V, T)
        prev = rooms_out.get(r["id"], {})
        cams = prev.get("tex_cams") or pick_cams([s for s in r["scenes"] if s in poses], poses, 4)
        area = _footprint_area(V)
        rooms_out[r["id"]] = {"mesh": str(p), "area_m2": area, "max_h": round(float(V[:, 2].max()), 2),
                              "tex_cams": cams[:4], "mode": "dense", "points": int(m.sum()), "tris": int(len(T))}
        n_dense += 1
    if not n_dense:
        raise RuntimeError("gęsta chmura nie dała żadnej siatki")
    depth = {}
    need = sorted({c for r in rooms_out.values() for c in r["tex_cams"]})
    for k, sid in enumerate(need):
        R, C = np.array(poses[sid]["rotation"]), np.array(poses[sid]["position"], np.float32)
        room = next((r for r in layout["rooms"] if sid in r["scenes"]), layout["rooms"][0])
        dm = points_depth(C, R, xyz, camera_depth(C, R, walls, room["ceiling_m"], []))
        p = out_dir / f"depth_{sid}.bin"
        p.write_bytes(np.minimum(dm, 20.0)[::-1].astype("<f2").tobytes())
        depth[sid] = str(p)
        if report:
            report(0.7 + 0.3 * (k + 1) / len(need))
    return {**base, "rooms": rooms_out, "depth": depth, "depth_size": [DEPTH_W, DEPTH_H], "mode": "dense",
            "dense_points": int(len(xyz))}


def _footprint_area(V: np.ndarray, cell: float = 0.05) -> float:
    ij = np.unique(np.floor(V[:, :2] / cell).astype(np.int64), axis=0)
    return round(len(ij) * cell * cell, 2)


__all__ = ["available", "build_dense", "assemble", "colmap_exe", "write_map", "read_map", "view_cams",
           "write_workspace", "pick_sources", "fuse", "VIEWS", "FACE_N", "DENSE_VERSION", "equirect_dirs",
           "struct"]


# ---------- test rozdzielczości (diagnostyka: czy wyższa rozdzielczość daje więcej punktów na meblach) ----------
TEST_VIEWS = (4, 5, 6, 7)  # widoki w dół: tam stoją meble
TEST_SIZES = (1024, 2048)


def coverage(z: np.ndarray, v: dict, n: int, room: dict) -> dict:
    """Odsetek pikseli z głębią: wszystkie i „na meblach” (punkt we wnętrzu, z dala od ścian/podłogi/sufitu)."""
    ok = np.isfinite(z) & (z > 0)
    g = (np.arange(n) + 0.5 - n / 2) / (n / 2)
    u, w = np.meshgrid(g, g)
    c = np.stack([u, w, np.ones_like(u)], -1)[ok]
    P = v["C"] + (c * z[ok][:, None]) @ v["R"]
    furn = interior_points(P, None, room)
    return {"all": round(float(ok.mean()), 4), "furniture": round(float(furn.sum()) / ok.size, 4)}


def resolution_test(work: Path, poses: dict, layout: dict, duplicates: dict, paths: dict, nadir_cap_deg: float,
                    report=None, sizes=TEST_SIZES) -> dict:
    """Jeden pokój, 1 zdjęcie referencyjne (4 widoki w dół), do 5 zdjęć źródłowych; patch match w każdej
    rozdzielczości z `sizes`. Wynik: pokrycie (ogółem / na meblach) i czas na rozdzielczość."""
    import time

    from PIL import Image

    from yourlittlestep.furniture import pick_cams

    exe = colmap_exe()
    if exe is None:
        raise RuntimeError("brak COLMAP CUDA")
    Image.MAX_IMAGE_PIXELS = None
    ok_ids = [s for s in poses if s not in duplicates and s in paths]
    rooms = [r for r in layout["rooms"] if len([s for s in r["scenes"] if s in ok_ids]) >= 3]
    if not rooms:
        raise RuntimeError("brak pomieszczenia z co najmniej 3 zdjęciami")
    room = max(rooms, key=lambda r: (len([s for s in r["scenes"] if s in ok_ids]), r.get("area_m2", 0)))
    ids = [s for s in room["scenes"] if s in ok_ids]
    ref = pick_cams(ids, poses, 1)[0]
    srcs = pick_cams([s for s in ids if s != ref], poses, 5)
    use = [ref] + srcs
    views = view_cams(poses, use)
    room_of = {s: room["id"] for s in use}
    refs_v = [v for v in views if v["sid"] == ref and v["k"] in TEST_VIEWS]
    out = {"room": room["id"], "ref": ref, "sources": srcs, "views": [v["name"] for v in refs_v], "sizes": {}}
    rep = report or (lambda f, m="": None)
    big = {}
    for s in use:
        im = Image.open(paths[s])
        im = im.convert("RGB")
        w = max(sizes) * 4
        big[s] = np.asarray(im.resize((w, w // 2), Image.Resampling.LANCZOS) if im.width > w else im)
    total = sum(n * n for n in sizes)
    done = 0
    for n in sizes:
        ws = work / f"dense_test_{n}"
        src = pick_sources(views, room_of, {}, 6, {ref}, src_any=True)
        src = {k: v for k, v in src.items() if k in {x["name"] for x in refs_v}}
        rep(done / total, f"{n} px · przygotowanie")
        write_workspace(ws, views, src, {s: (lambda s=s: cv2_resize(big[s], 4 * n)) for s in use}, nadir_cap_deg, n=n,
                        layout=layout)
        t0 = time.time()
        patch_match(exe, ws, len(src), lambda f, m="": rep((done + f * n * n) / total, f"{n} px · {m}"),
                    ws / "patch_match.log", "standard", size=n, geom=False)
        dt = time.time() - t0
        cov = []
        for v in refs_v:
            f = ws / "stereo" / "depth_maps" / f"{v['name']}.photometric.bin"
            if f.exists():
                cov.append(coverage(read_map(f)[..., 0], v, n, room))
        out["sizes"][str(n)] = {"seconds": round(dt), "all": round(float(np.mean([c["all"] for c in cov])), 4) if cov else 0,
                                "furniture": round(float(np.mean([c["furniture"] for c in cov])), 4) if cov else 0}
        done += n * n
    import json

    (work / "dense_test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def cv2_resize(img: np.ndarray, w: int) -> np.ndarray:
    import cv2

    return img if img.shape[1] == w else cv2.resize(img, (w, w // 2), interpolation=cv2.INTER_AREA)
