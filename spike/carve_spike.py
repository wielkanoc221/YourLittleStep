"""Fuzja zajętości z wycinaniem wolnej przestrzeni. python spike/carve_spike.py <result.json> <dir> <out.png> 041 ..."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MPath

res = json.load(open(sys.argv[1]))
d, out, ids = sys.argv[2], sys.argv[3], sys.argv[4:]
sid = next(k for k in res["poses"] if k.endswith(ids[0]))
room = next(r for r in res["layout"]["rooms"] if sid in r["scenes"])
poly = np.array(room["polygon"])
V = 0.05
lo = np.r_[poly.min(0) - 0.1, 0.0]
hi = np.r_[poly.max(0) + 0.1, room["ceiling_m"]]
n = np.ceil((hi - lo) / V).astype(int)
occ = np.zeros(n, np.int16)
free = np.zeros(n, np.int16)
for s in ids:
    z = np.load(f"{d}/rays_{s}.npz")
    C, dirs, depth = z["C"], z["dirs"], z["depth"]
    steps = np.arange(0.15, 7.0, V * 0.7)
    for i0 in range(0, len(dirs), 20000):
        dd, dep = dirs[i0:i0 + 20000], depth[i0:i0 + 20000]
        # wolne: próbki przed punktem (z marginesem 10 cm)
        T = steps[None, :]
        mask = T < (dep[:, None] - 0.10)
        P = C + dd[:, None, :] * T[..., None]
        idx = ((P - lo) / V).astype(int)
        ok = mask & np.all((idx >= 0) & (idx < n), -1)
        fi = idx[ok]
        np.add.at(free, (fi[:, 0], fi[:, 1], fi[:, 2]), 1)
        E = C + dd * dep[:, None]
        ei = ((E - lo) / V).astype(int)
        okE = np.all((ei >= 0) & (ei < n), -1)
        ei = ei[okE]
        np.add.at(occ, (ei[:, 0], ei[:, 1], ei[:, 2]), 1)
filled = (occ >= 2) & (occ > 0.6 * free)
# wnętrze bez pasa przy ścianach, ponad podłogą
gx, gy = np.meshgrid(lo[0] + (np.arange(n[0]) + 0.5) * V, lo[1] + (np.arange(n[1]) + 0.5) * V, indexing="ij")
pts = np.stack([gx.ravel(), gy.ravel()], 1)
inside = MPath(poly).contains_points(pts).reshape(n[0], n[1])
seg = np.stack([poly, np.roll(poly, -1, 0)], 1)
a, b = seg[:, 0], seg[:, 1]
ab = b - a
t = np.clip(((pts[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
wall_d = np.min(np.linalg.norm(pts[:, None] - (a + t[..., None] * ab), axis=-1), 1).reshape(n[0], n[1])
zc = lo[2] + (np.arange(n[2]) + 0.5) * V
valid = inside[..., None] & (wall_d[..., None] > 0.12) & (zc[None, None, :] > 0.08) & (zc[None, None, :] < 2.2)
filled &= valid
top = np.where(filled.any(2), zc[np.argmax(np.cumsum(filled[..., ::-1], 2)[..., ::-1] * 0 + filled * np.arange(n[2]), axis=2)], 0)
height = np.where(filled.any(2), lo[2] + (np.max(np.where(filled, np.arange(n[2]), -1), 2) + 1) * V, 0)
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
ext = [lo[0], hi[0], lo[1], hi[1]]
im = ax[0].imshow(height.T, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=2.2)
ax[0].plot(*np.vstack([poly, poly[:1]]).T, "w-")
for s in ids:
    c = res["poses"][next(k for k in res["poses"] if k.endswith(s))]["position"]
    ax[0].plot(c[0], c[1], "r.")
    ax[0].annotate(s, c[:2], color="w", fontsize=7)
plt.colorbar(im, ax=ax[0], label="wysokość [m]")
ax[0].set_title("wysokość mebli (zajętość z wycinaniem)")
ax[1].imshow(filled.sum(2).T, origin="lower", extent=ext, cmap="magma")
ax[1].set_title("zajęte woksele w kolumnie")
fig.savefig(out, dpi=90, bbox_inches="tight")
occ2 = height > 0.08
print(f"meble: {occ2.sum() * V * V:.2f} m² z {inside.sum() * V * V:.2f} m²; wys. p50 {np.median(height[occ2]) if occ2.any() else 0:.2f} m")
np.save(out.replace(".png", ".npy"), filled)
