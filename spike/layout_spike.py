"""Spike kroku 6: HorizonNet (ONNX) per panorama → obrys podłogi w świecie + wysokość sufitu.
python spike/layout_spike.py <model.onnx> <result.json> <out.png>"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image

from yourlittlestep.sfm import file_key

model, res_path, out = sys.argv[1:4]
res = json.load(open(res_path))
sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
W = 1024
rows = {}
for f in sorted(Path("testdata/raw").glob("*.jpg")):
    sid = f.stem
    pose = res["poses"].get(sid)
    if not pose:
        continue
    img = Image.open(Path("testdata/sfm/app_work2/images") / f"{file_key(str(f))}.jpg").convert("RGB").resize((1024, 512), Image.Resampling.LANCZOS)
    x = (np.asarray(img, np.float32) / 255.0).transpose(2, 0, 1)[None]
    bon, cor = sess.run(None, {"image": x})
    pitch_c, pitch_f = -bon[0, 0], -bon[0, 1]  # rad: sufit > 0, podłoga < 0
    u = (np.arange(W) + 0.5) / W
    yaw = (u - 0.5) * 2 * np.pi
    h = pose["position"][2]
    d = h / np.tan(np.clip(-pitch_f, 0.02, None))
    ceil = h + d * np.tan(pitch_c)
    R, C = np.array(pose["rotation"]), np.array(pose["position"])
    P = np.stack([np.sin(yaw) * d, np.cos(yaw) * d, np.full(W, -h)], 1) @ R.T + C
    rows[sid] = {"floor_xy": P[:, :2], "ceil_h": float(np.median(ceil)), "dist": d, "cor": cor[0, 0]}
    print(f"{sid[-3:]}: sufit {np.median(ceil):.2f} m (IQR {np.percentile(ceil, 25):.2f}–{np.percentile(ceil, 75):.2f}), "
          f"odl. do ściany mediana {np.median(d):.2f} m, max {d.max():.1f} m", flush=True)

pts = np.load(res["points_file"].replace("app_work", "app_work2") if "app_work2" not in res["points_file"] else res["points_file"])["xyz"]
fig, ax = plt.subplots(figsize=(12, 12), dpi=100)
band = pts[(pts[:, 2] > 0.3) & (pts[:, 2] < 2.0)]
ax.scatter(band[:, 0], band[:, 1], s=1, c="#bbb")
cmap = plt.get_cmap("tab20")
for k, (sid, r) in enumerate(rows.items()):
    xy = r["floor_xy"]
    ax.plot(np.r_[xy[:, 0], xy[0, 0]], np.r_[xy[:, 1], xy[0, 1]], "-", lw=0.8, color=cmap(k % 20), alpha=0.8)
    c = res["poses"][sid]["position"]
    ax.plot(c[0], c[1], "o", color=cmap(k % 20), ms=5)
    ax.annotate(sid[-3:], c[:2], fontsize=8)
ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.set_title("HorizonNet (ZInD): obrys podłogi z każdej panoramy [m]")
fig.savefig(out, bbox_inches="tight")
json.dump({k: {"floor_xy": v["floor_xy"].round(4).tolist(), "ceil_h": v["ceil_h"]} for k, v in rows.items()},
          open(Path(out).with_suffix(".json"), "w"))
print("zapisano", out)
