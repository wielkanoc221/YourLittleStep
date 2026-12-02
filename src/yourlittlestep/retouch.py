"""Automatyczny retusz panoram (niedestrukcyjny): usunięcie statywu z nadiru (LaMa) lub logo, rozmycie twarzy (YuNet).
Ciężkie obliczenia raz na zdjęcie (cache): łatka nadiru 512×512 i lista twarzy jako kierunki — potem wklejane
do podglądu dowolnej rozdzielczości."""
from __future__ import annotations

import hashlib
import json
import math
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MODELS = Path(__file__).parent / "models"
LAMA = MODELS / "lama_fp32.onnx"
YUNET = MODELS / "face_detection_yunet_2023mar.onnx"
FACE_N = 512  # bok ścianki „w dół” (LaMa ma stałe wejście 512×512)
DEFAULTS = {"nadir": "inpaint", "nadir_cap_deg": 14.0, "faces": True, "logo": None}
_sessions: dict = {}


def _lama():
    if "lama" not in _sessions:
        import onnxruntime as ort

        _sessions["lama"] = ort.InferenceSession(str(LAMA), providers=["CPUExecutionProvider"])
    return _sessions["lama"]


def _key(path: Path, *extra) -> str:
    st = Path(path).stat()
    return hashlib.sha1(f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}|{'|'.join(map(str, extra))}".encode()).hexdigest()[:16]


def _load(path: Path, w: int = 4096) -> np.ndarray:
    im = Image.open(path)
    im.draft("RGB", (w, w // 2))
    im = im.convert("RGB")
    if im.width != w:
        im = im.resize((w, w // 2), Image.Resampling.LANCZOS)
    return np.asarray(im)


# ---------- geometria: ścianka „w dół” ↔ equirect ----------
def _down_fov(cap_deg: float) -> float:
    return 2 * (cap_deg + 10)  # zapas wokół maski na kontekst dla LaMa


def down_face(pano: np.ndarray, fov_deg: float, n: int = FACE_N) -> np.ndarray:
    """Widok perspektywiczny prosto w dół (oś x obrazu = x panoramy, oś y obrazu = −y panoramy)."""
    H, W = pano.shape[:2]
    f = (n / 2) / math.tan(math.radians(fov_deg / 2))
    g = np.arange(n) + 0.5 - n / 2
    u, v = np.meshgrid(g, g)
    d = np.stack([u / f, -v / f, -np.ones_like(u)], -1)  # x prawo, y przód (w górę obrazu), z w dół
    yaw = np.arctan2(d[..., 0], d[..., 1])
    pitch = np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1]))
    mx = ((yaw / (2 * np.pi) + 0.5) * W - 0.5).astype(np.float32)
    my = ((0.5 - pitch / np.pi) * H - 0.5).astype(np.float32)
    return cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def nadir_mask(fov_deg: float, cap_deg: float, n: int = FACE_N) -> np.ndarray:
    f = (n / 2) / math.tan(math.radians(fov_deg / 2))
    g = np.arange(n) + 0.5 - n / 2
    u, v = np.meshgrid(g, g)
    ang = np.degrees(np.arctan(np.hypot(u, v) / f))  # kąt od nadiru
    return (ang < cap_deg).astype(np.float32)


def paste_down(pano: np.ndarray, patch: np.ndarray, fov_deg: float, cap_deg: float, feather_deg: float = 3.0) -> np.ndarray:
    """Wkleja ściankę „w dół” do equirect w czapie nadiru (z miękkim przejściem)."""
    H, W = pano.shape[:2]
    n = patch.shape[0]
    f = (n / 2) / math.tan(math.radians(fov_deg / 2))
    r1 = int(math.ceil(H * (1 - (cap_deg + feather_deg) / 180))) - 1
    rows = np.arange(max(r1, 0), H)
    pitch = (0.5 - (rows + 0.5) / H) * np.pi
    yaw = ((np.arange(W) + 0.5) / W - 0.5) * 2 * np.pi
    Y, P = np.meshgrid(yaw, pitch)
    dx, dy, dz = np.sin(Y) * np.cos(P), np.cos(Y) * np.cos(P), np.sin(P)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = (dx / -dz * f + n / 2 - 0.5).astype(np.float32)
        my = (-dy / -dz * f + n / 2 - 0.5).astype(np.float32)
    samp = cv2.remap(patch, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ang = 90 + np.degrees(P)  # kąt od nadiru
    a = np.clip((cap_deg + feather_deg - ang) / feather_deg, 0, 1)[..., None]
    out = pano.copy()
    out[rows] = (samp * a + pano[rows] * (1 - a)).astype(np.uint8)
    return out


# ---------- statyw ----------
def nadir_patch(src: Path, cache_dir: Path, cap_deg: float) -> np.ndarray | None:
    """Łatka 512×512 (ścianka w dół) z usuniętym statywem — liczona raz na zdjęcie."""
    if not LAMA.exists():
        return None
    out = Path(cache_dir) / f"nadir_{_key(src, cap_deg)}.png"
    if out.exists():
        return np.asarray(Image.open(out).convert("RGB"))
    fov = _down_fov(cap_deg)
    face = down_face(_load(src), fov)
    m = nadir_mask(fov, cap_deg)
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))  # zapas na cień i krawędź plamy
    x = (face.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    y = _lama().run(None, {"image": x, "mask": m[None, None]})[0][0]
    res = np.clip(y.transpose(1, 2, 0), 0, 255).astype(np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{threading.get_ident()}.tmp.png")
    Image.fromarray(res).save(tmp)
    tmp.replace(out)  # atomowo (równoległe zadania w tle)
    return res


def logo_patch(pano: np.ndarray, cap_deg: float, logo: Path | None) -> np.ndarray:
    """Okrągła łatka z logo (lub neutralny krążek) w miejscu statywu."""
    fov = _down_fov(cap_deg)
    face = down_face(pano, fov).copy()
    m = nadir_mask(fov, cap_deg) > 0
    face[m] = (0.15 * face[m] + 0.85 * np.array([28, 26, 24])).astype(np.uint8)
    if logo and Path(logo).exists():
        L = np.asarray(Image.open(logo).convert("RGBA"))
        ys, xs = np.nonzero(m)
        r = int((xs.max() - xs.min()) * 0.36)
        L = cv2.resize(L, (2 * r, 2 * r), interpolation=cv2.INTER_AREA)
        c = FACE_N // 2
        a = (L[..., 3:4] / 255.0)
        region = face[c - r:c + r, c - r:c + r]
        face[c - r:c + r, c - r:c + r] = (L[..., :3] * a + region * (1 - a)).astype(np.uint8)
    return face


# ---------- twarze ----------
def _persp_dirs(yaw: float, pitch: float, fov: float, n: int) -> np.ndarray:
    f = (n / 2) / math.tan(math.radians(fov / 2))
    g = np.arange(n) + 0.5 - n / 2
    u, v = np.meshgrid(g, g)
    d = np.stack([u / f, np.ones_like(u), -v / f], -1)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Ry = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]])
    d = d @ (Ry @ Rp).T
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def detect_faces(src: Path, cache_dir: Path, score: float = 0.72) -> list[dict]:
    """Twarze jako kierunki: [{"yaw", "pitch", "r"}] w stopniach (r = promień kątowy). Raz na zdjęcie (cache)."""
    if not YUNET.exists():
        return []
    out = Path(cache_dir) / f"faces_{_key(src, score)}.json"
    if out.exists():
        return json.loads(out.read_text())
    pano = _load(src)
    H, W = pano.shape[:2]
    n, fov = 900, 60.0
    det = cv2.FaceDetectorYN.create(str(YUNET), "", (n, n), score, 0.3, 5000)
    f = (n / 2) / math.tan(math.radians(fov / 2))
    found = []
    for pitch in (0.0, 28.0, -28.0):
        for yaw in range(0, 360, 30):
            dirs = _persp_dirs(math.radians(yaw), math.radians(pitch), fov, n)
            yy = np.arctan2(dirs[..., 0], dirs[..., 1])
            pp = np.arcsin(np.clip(dirs[..., 2], -1, 1))
            mx = ((yy / (2 * np.pi) + 0.5) * W - 0.5).astype(np.float32)
            my = ((0.5 - pp / np.pi) * H - 0.5).astype(np.float32)
            view = cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            _, faces = det.detect(cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
            for fc in faces if faces is not None else []:
                x, y, w, h = fc[:4]
                cx, cy = int(np.clip(x + w / 2, 0, n - 1)), int(np.clip(y + h / 2, 0, n - 1))
                d = dirs[cy, cx]
                r = math.degrees(math.atan(math.hypot(w, h) / 2 / f))
                found.append({"yaw": math.degrees(math.atan2(d[0], d[1])), "pitch": math.degrees(math.asin(d[2])),
                              "r": r, "score": float(fc[-1])})
    # scal duplikaty (te same twarze z sąsiednich widoków)
    uniq = []
    for fc in sorted(found, key=lambda x: -x["score"]):
        v = _dir(fc)
        if all(math.degrees(math.acos(np.clip(v @ _dir(u), -1, 1))) > 0.6 * max(fc["r"], u["r"]) for u in uniq):
            uniq.append(fc)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(uniq))
    tmp.replace(out)
    return uniq


def _dir(fc) -> np.ndarray:
    y, p = math.radians(fc["yaw"]), math.radians(fc["pitch"])
    return np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)])


def blur_faces(pano: np.ndarray, faces: list[dict], grow: float = 1.35) -> np.ndarray:
    """Mocne rozmycie obszarów twarzy (miękka krawędź) — w dowolnej rozdzielczości equirect."""
    if not faces:
        return pano
    out = pano.copy()
    H, W = pano.shape[:2]
    for fc in faces:
        R = fc["r"] * grow
        c = _dir(fc)
        rows = slice(max(0, int((0.5 - math.radians(fc["pitch"] + R) / math.pi) * H)), min(H, int((0.5 - math.radians(fc["pitch"] - R) / math.pi) * H) + 1))
        span = R / max(math.cos(math.radians(fc["pitch"])), 0.2)
        c0 = int(((fc["yaw"] - span) / 360 + 0.5) * W)
        c1 = int(((fc["yaw"] + span) / 360 + 0.5) * W) + 1
        cols = np.arange(c0, c1) % W
        win = out[rows][:, cols]
        if win.size == 0:
            continue
        r_idx = np.arange(rows.start, rows.stop)
        P = (0.5 - (r_idx + 0.5) / H) * np.pi
        Y = ((cols + 0.5) / W - 0.5) * 2 * np.pi
        Yg, Pg = np.meshgrid(Y, P)
        d = np.stack([np.sin(Yg) * np.cos(Pg), np.cos(Yg) * np.cos(Pg), np.sin(Pg)], -1)
        ang = np.degrees(np.arccos(np.clip(d @ c, -1, 1)))
        a = np.clip((R - ang) / (0.25 * R), 0, 1)[..., None]
        k = max(3, int(min(win.shape[:2]) * 0.25) | 1)
        blurred = cv2.GaussianBlur(win, (k, k), 0)
        out[rows.start:rows.stop, cols] = (blurred * a + win * (1 - a)).astype(np.uint8)
    return out


def apply(img: Image.Image, src: Path, cache_dir: Path, settings: dict | None) -> Image.Image:
    """Retusz podglądu: najpierw statyw, potem twarze. settings=None → bez zmian."""
    if not settings:
        return img
    s = {**DEFAULTS, **settings}
    pano = np.asarray(img.convert("RGB"))
    cap = float(s["nadir_cap_deg"])
    if s["nadir"] == "inpaint":
        patch = nadir_patch(src, cache_dir, cap)
        if patch is not None:
            pano = paste_down(pano, patch, _down_fov(cap), cap)
    elif s["nadir"] == "logo":
        pano = paste_down(pano, logo_patch(pano, cap, s.get("logo")), _down_fov(cap), cap)
    if s["faces"]:
        pano = blur_faces(pano, detect_faces(src, cache_dir))
    return Image.fromarray(pano)
