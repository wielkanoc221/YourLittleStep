"""Spike: fuzja obrysów → rzut. python spike/layout_plot.py <layout_raw.json> <result.json> <out.png>"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from yourlittlestep.layout import build_layout

raw = json.load(open(sys.argv[1]))
res = json.load(open(sys.argv[2]))
pairs = {(a, b): n for a, b, n in res["pairs"]}
L = build_layout({k: np.array(v["floor_xy"]) for k, v in raw.items()}, {k: v["ceil_h"] for k, v in raw.items()},
                 res["poses"], res["tour"]["edges"], pairs)
print("kąt Manhattan:", L["manhattan_deg"], "| pokoi:", len(L["rooms"]), "| drzwi:", len(L["openings"]), "| usunięte przejścia:", [[a[-3:], b[-3:]] for a, b in L["removed_edges"]])
fig, ax = plt.subplots(figsize=(11, 12), dpi=100)
for r in L["rooms"]:
    P = np.array(r["polygon"] + [r["polygon"][0]])
    ax.fill(P[:, 0], P[:, 1], alpha=0.12)
    c = np.array(r["polygon"]).mean(0)
    ax.text(c[0], c[1], f"{r['id']}\n{r['area_m2']:.1f} m²\nh {r['ceiling_m']:.2f} m", ha="center", fontsize=9)
    print(f"{r['id']}: {r['area_m2']:.2f} m², sufit {r['ceiling_m']:.2f} m, ścian {len(r['polygon'])}, sceny {[s[-3:] for s in r['scenes']]}")
for w in L["walls"]:
    ax.plot([w[0], w[2]], [w[1], w[3]], "-", c="#111", lw=2.5)
for o in L["openings"]:
    ax.plot(*o["p"], "s", c="#e11d48", ms=8)
for a, b in res["tour"]["edges"]:
    A, B = res["poses"][a]["position"], res["poses"][b]["position"]
    bad = [a, b] in L["removed_edges"] or [b, a] in L["removed_edges"]
    ax.plot([A[0], B[0]], [A[1], B[1]], "--" if bad else "-", c="#ef4444" if bad else "#3b82f6", lw=1, alpha=0.6)
for s, p in res["poses"].items():
    ax.plot(p["position"][0], p["position"][1], "o", c="#3b82f6", ms=4)
    ax.annotate(s[-3:], p["position"][:2], fontsize=7)
ax.set_aspect("equal"); ax.grid(alpha=0.25)
ax.set_title("Auto-rzut: pokoje, ściany, drzwi (■), przejścia (czerwone = usunięte)")
fig.savefig(sys.argv[3], bbox_inches="tight")
