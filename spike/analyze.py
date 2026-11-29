"""Analiza rekonstrukcji: pion, skala z wysokości kamery, rzut z góry.
python spike/analyze.py <sparse_model_dir> <out.png> [camera_height_m]"""
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap

rec = pycolmap.Reconstruction(sys.argv[1])
out = sys.argv[2]
CAM_H = float(sys.argv[3]) if len(sys.argv) > 3 else 1.60

# Jeden wpis na panoramę (w trybie perspektywicznym obrazów jest wiele na ramkę).
def pano_name(n):
    m = re.search(r"_(\d{3})\.jpg", n)
    return m.group(1) if m else n

cams = {}
for im in rec.images.values():
    if not im.has_pose:
        continue
    k = pano_name(im.name)
    R = im.cam_from_world().rotation.matrix()  # world→cam
    if k not in cams or "pano_camera0" in im.name or "/0/" in im.name:
        cams[k] = (im.projection_center(), R)
names = sorted(cams)
C = np.array([cams[n][0] for n in names])

# Pion: panoramy X5 wypoziomowane → oś „w górę” kamery (−y w konwencji COLMAP) = pion świata.
ups = np.array([cams[n][1].T @ np.array([0, -1.0, 0]) for n in names])
up = ups.mean(0)
up /= np.linalg.norm(up)
tilt = np.degrees(np.arccos(np.clip(ups @ up, -1, 1)))

# Baza: z = up, x = dowolny prostopadły.
x = np.cross(up, [1, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1, 0])
x /= np.linalg.norm(x)
y = np.cross(up, x)
B = np.stack([x, y, up])  # świat→lokalny
P = np.array([p.xyz for p in rec.points3D.values()])
Pl, Cl = P @ B.T, C @ B.T

# Skala: podłoga = gęsty poziom punktów poniżej kamer.
rel = Pl[:, 2] - np.median(Cl[:, 2])
below = rel[rel < 0]
hist, edges = np.histogram(below, bins=200)
floor_rel = edges[np.argmax(hist)] + (edges[1] - edges[0]) / 2
s = CAM_H / -floor_rel
# Sufit: najwyższe gęste pasmo powyżej 2,2 m nad podłogą (pomija meble).
zabs = (rel - floor_rel) * s
hi = zabs[(zabs > 2.2) & (zabs < 4.0)]
h3, e3 = np.histogram(hi, bins=np.arange(2.2, 4.0, 0.02)) if len(hi) else (np.array([0]), np.array([0, 0]))
ceil_h = e3[np.argmax(h3)] + 0.01
ceil_rel = ceil_h / s + floor_rel
Pl, Cl = Pl * s, Cl * s
cam_z = Cl[:, 2] - (np.median(Cl[:, 2]) + floor_rel * s)

print(f"panoram: {len(names)}, punktów: {len(P)}, skala: {s:.3f} m/jedn.")
print(f"odchylenie od pionu: mediana {np.median(tilt):.2f}°, max {tilt.max():.2f}° ({names[int(tilt.argmax())]})")
print(f"wysokość kamer nad podłogą: {cam_z.min():.2f}–{cam_z.max():.2f} m (std {cam_z.std()*100:.1f} cm)")
print(f"wysokość sufitu (szacunek): {(ceil_rel - floor_rel) * s:.2f} m")
ext = np.ptp(Cl[:, :2], axis=0)
print(f"rozpiętość pozycji kamer: {ext[0]:.2f} × {ext[1]:.2f} m")
order = sorted(range(len(names)), key=lambda i: names[i])
steps = np.linalg.norm(np.diff(Cl[order, :2], axis=0), axis=1)
print("odległości między kolejnymi zdjęciami [m]:", " ".join(f"{names[order[i]]}→{names[order[i+1]]}:{d:.2f}" for i, d in enumerate(steps)))

# Rzut z góry: punkty w paśmie 0.3–2.0 m nad podłogą (ściany, meble), bez podłogi i sufitu.
zf = Pl[:, 2] - (np.median(Cl[:, 2]) + floor_rel * s)
band = (zf > 0.3) & (zf < 2.0)
fig, ax = plt.subplots(figsize=(10, 10), dpi=110)
ax.scatter(Pl[band, 0], Pl[band, 1], s=1, c="#999")
ax.plot(Cl[order, 0], Cl[order, 1], "-", c="#3b82f6", lw=1, alpha=0.6)
for i in order:
    ax.plot(Cl[i, 0], Cl[i, 1], "o", c="#e11d48", ms=6)
    ax.annotate(names[i], Cl[i, :2], xytext=(4, 4), textcoords="offset points", fontsize=9)
ax.set_aspect("equal")
ax.set_title(f"Rzut z góry: {len(names)} panoram, skala z wys. kamery {CAM_H} m [m]")
ax.grid(alpha=0.3)
fig.savefig(out, bbox_inches="tight")
print("zapisano", out)
