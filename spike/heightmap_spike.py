"""Mapa wysokości mebli z konsensusu wielu zdjęć. python spike/heightmap_spike.py <result.json> <dir> <out.png> 041 042 ..."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MPath

res = json.load(open(sys.argv[1]))
d, out, ids = sys.argv[2], sys.argv[3], sys.argv[4:]
L = res["layout"]
sid = next(k for k in res["poses"] if k.endswith(ids[0]))
room = next(r for r in L["rooms"] if sid in r["scenes"])
poly = np.array(room["polygon"])
CELL = 0.05
lo, hi = poly.min(0), poly.max(0)
nx, ny = np.ceil((hi - lo) / CELL).astype(int)
H = np.zeros((len(ids), ny, nx), np.float32)  # wysokość per kamera (p80)
for k, s in enumerate(ids):
    P = np.load(f"{d}/furn_{s}.npy")
    ix = ((P[:, 0] - lo[0]) / CELL).astype(int)
    iy = ((P[:, 1] - lo[1]) / CELL).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (P[:, 2] > 0.05) & (P[:, 2] < 2.3)
    for x, y, z in zip(ix[ok], iy[ok], P[ok, 2]):
        H[k, y, x] = max(H[k, y, x], z)
# wnętrze pokoju bez pasa 15 cm przy ścianach
gx, gy = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * CELL, lo[1] + (np.arange(ny) + 0.5) * CELL)
pts = np.stack([gx.ravel(), gy.ravel()], 1)
inside = MPath(poly).contains_points(pts).reshape(ny, nx)
seg = np.stack([poly, np.roll(poly, -1, 0)], 1)


def dist_to_walls(p):
    a, b = seg[:, 0], seg[:, 1]
    ab = b - a
    t = np.clip(((p[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
    return np.min(np.linalg.norm(p[:, None] - (a + t[..., None] * ab), axis=-1), 1)


wall_d = dist_to_walls(pts).reshape(ny, nx)
support = (H > 0.08).sum(0)
Hc = np.where(H > 0.08, H, np.nan)
height = np.nanmedian(Hc, 0)
height = np.where((support >= 2) & inside & (wall_d > 0.15), height, 0)
from scipy.ndimage import median_filter

height = median_filter(np.nan_to_num(height), size=5)
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
im = ax[0].imshow(height, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]], cmap="viridis", vmin=0, vmax=2.2)
ax[0].plot(*np.vstack([poly, poly[:1]]).T, "w-")
for s in ids:
    c = res["poses"][next(k for k in res["poses"] if k.endswith(s))]["position"]
    ax[0].plot(c[0], c[1], "r.")
    ax[0].annotate(s, c[:2], color="w", fontsize=7)
plt.colorbar(im, ax=ax[0], label="wysokość [m]")
ax[0].set_title("mapa wysokości mebli (konsensus ≥2 zdjęć)")
ax[1].imshow(support, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]], cmap="magma")
ax[1].set_title("liczba zdjęć potwierdzających")
fig.savefig(out, dpi=90, bbox_inches="tight")
occ = height > 0.08
print(f"meble: {occ.sum() * CELL * CELL:.2f} m² z {inside.sum() * CELL * CELL:.2f} m²; wysokości p50 {np.median(height[occ]):.2f} m")
