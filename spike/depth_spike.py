"""Spike: Depth Anything V2 Small (ONNX) na ściankach kostki + kalibracja do rzutu → meble.
python spike/depth_spike.py <model.onnx> <result.json> <scene_suffix> <out_dir>"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from yourlittlestep.sfm import file_key

model, res_path, suffix, out = sys.argv[1:5]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
res = json.load(open(res_path))
sid = next(k for k in res["poses"] if k.endswith(suffix))
pose = res["poses"][sid]
L = res["layout"]
room = next(r for r in L["rooms"] if sid in r["scenes"])
R, C = np.array(pose["rotation"]), np.array(pose["position"])
h, ceil = C[2], room["ceiling_m"]
pano = np.asarray(Image.open(Path("testdata/sfm/app_work2/images") / f"{file_key(str(Path('testdata/raw') / (sid + '.jpg')))}.jpg").convert("RGB"))
H, W = pano.shape[:2]
N = 518
f = N / 2  # FOV 90°
sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
walls = np.array([w[:4] for w in L["walls"]])


def face_dirs(yaw, pitch):
    """Kierunki (ramka panoramy: x prawo, y przód, z góra) dla pikseli ścianki o danym yaw/pitch."""
    u, v = np.meshgrid(np.arange(N) + 0.5 - N / 2, np.arange(N) + 0.5 - N / 2)
    d = np.stack([u / f, np.ones_like(u), -v / f], -1)  # kamera: x prawo, y przód, z góra
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])  # pitch wokół x
    Ry = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]])  # yaw w prawo
    d = d @ (Ry @ Rp).T
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def sample(dirs):
    yaw = np.arctan2(dirs[..., 0], dirs[..., 1])
    pitch = np.arcsin(np.clip(dirs[..., 2], -1, 1))
    mx = ((yaw / (2 * np.pi) + 0.5) * W - 0.5).astype(np.float32)
    my = ((0.5 - pitch / np.pi) * H - 0.5).astype(np.float32)
    return cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def layout_depth(dirs):
    """Odległość wzdłuż promienia do ściany / podłogi / sufitu (świat)."""
    dw = dirs @ R.T
    t = np.full(dirs.shape[:2], 50.0)
    dx, dy = dw[..., 0], dw[..., 1]
    for x1, y1, x2, y2 in walls:
        ex, ey = x2 - x1, y2 - y1
        px, py = x1 - C[0], y1 - C[1]
        den = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (px * ey - py * ex) / den
            q = (px * dy - py * dx) / den
        ok = (np.abs(den) > 1e-9) & (s > 0.05) & (q >= 0) & (q <= 1)
        t = np.where(ok & (s < t), s, t)
    z = dw[..., 2]
    with np.errstate(divide="ignore"):
        t = np.where(z < -1e-6, np.minimum(t, h / -z), t)
        t = np.where(z > 1e-6, np.minimum(t, (ceil - h) / z), t)
    return t


MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
faces = [("przód", 0, 0), ("prawo", math.pi / 2, 0), ("tył", math.pi, 0), ("lewo", -math.pi / 2, 0), ("dół", 0, -math.pi / 2)]
rows = []
furn_pts = []
rays = []
for name, yaw, pitch in faces:
    dirs = face_dirs(yaw, pitch)
    img = sample(dirs)
    x = ((img / 255.0 - MEAN) / STD).astype(np.float32).transpose(2, 0, 1)[None]
    disp = sess.run(None, {"pixel_values": x})[0][0]
    disp = cv2.resize(disp, (N, N))
    DL = layout_depth(dirs)
    inv = 1.0 / DL
    # odporne dopasowanie disp ≈ a·(1/D) + b na pikselach zgodnych z rzutem
    m = np.isfinite(inv) & (DL < 20)
    a, b = np.polyfit(inv[m], disp[m], 1)
    for _ in range(6):
        r = np.abs(disp - (a * inv + b))
        thr = np.percentile(r[m], 50)
        sel = m & (r < thr)
        a, b = np.polyfit(inv[sel], disp[sel], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        D = a / np.maximum(disp - b, 1e-3)
    D = np.clip(D, 0.2, DL)  # meble nie mogą być za ścianą
    furn = (D < DL - np.maximum(0.12, 0.08 * DL)) & (D < 6)
    P = dirs[furn] * D[furn][:, None] @ R.T + C
    furn_pts.append(P)
    sub = (slice(None, None, 4), slice(None, None, 4))
    rays.append((dirs[sub].reshape(-1, 3) @ R.T, D[sub].ravel()))
    # wizualizacja: obraz | głębia (metry) | meble
    vis_d = cv2.applyColorMap((np.clip(D / 4, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    vis_f = img.copy()
    vis_f[furn] = (0.4 * vis_f[furn] + 0.6 * np.array([255, 60, 60])).astype(np.uint8)
    rows.append(np.hstack([img, vis_d, vis_f]))
    print(f"{name}: a={a:.3f} b={b:.3f} meble {furn.mean() * 100:.0f}% pikseli, mediana |Δ| na ścianach {np.median(np.abs(D - DL)[sel]) * 100:.1f} cm")
Image.fromarray(np.vstack(rows)).resize((3 * 300, len(rows) * 300)).save(out / f"depth_{suffix}.jpg", quality=85)
P = np.vstack(furn_pts)
np.save(out / f"furn_{suffix}.npy", P.astype(np.float32))
np.savez(out / f"rays_{suffix}.npz", C=C, dirs=np.vstack([r[0] for r in rays]).astype(np.float32), depth=np.concatenate([r[1] for r in rays]).astype(np.float32))
print("punkty mebli:", len(P), "wysokości (p10/p50/p90):", np.round(np.percentile(P[:, 2], [10, 50, 90]), 2))
