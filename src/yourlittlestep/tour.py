"""Automatyczny spacer: graf przejść z póz i dopasowań (bez Qt)."""
from __future__ import annotations

import math

import numpy as np

from yourlittlestep.geometry import heading_xy, yaw_pitch_in_pano

DUP_DIST_M = 0.10
DUP_MIN_INLIERS = 500
LINK_MAX_DIST_M = 3.0
LINK_MIN_INLIERS = 30
SECTOR_DEG = 30.0
MAX_LINKS = 6
BRIDGE_MAX_DIST_M = 6.0


def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def build_tour(poses: dict[str, dict], pairs: dict[tuple[str, str], int], sharpness: dict[str, float] | None = None,
               order: list[str] | None = None, exclude: set[frozenset] | None = None) -> dict:
    """poses: id → {"position", "rotation"} (geometry.py); pairs: (a, b) → liczba zweryfikowanych dopasowań.
    Zwraca {"start", "duplicates": {dup: rep}, "scenes": {id: {"heading_deg", "links": [...]}}}."""
    ids = [i for i in (order or sorted(poses)) if i in poses]
    sharp = sharpness or {}
    pos = {i: np.array(poses[i]["position"], float) for i in ids}
    rot = {i: np.array(poses[i]["rotation"], float) for i in ids}

    def inl(a, b):
        return pairs.get((a, b), pairs.get((b, a), 0))

    def dist(a, b):
        return float(np.linalg.norm(pos[a][:2] - pos[b][:2]))

    # 1) duplikaty (ten sam punkt stania) → reprezentant = najostrzejszy (remis: wcześniejszy)
    parent = {i: i for i in ids}
    for k, a in enumerate(ids):
        for b in ids[k + 1:]:
            if dist(a, b) < DUP_DIST_M and abs(pos[a][2] - pos[b][2]) < 0.2 and inl(a, b) >= DUP_MIN_INLIERS:
                parent[_find(parent, b)] = _find(parent, a)
    groups: dict[str, list[str]] = {}
    for i in ids:
        groups.setdefault(_find(parent, i), []).append(i)
    rep_of, reps = {}, []
    for members in groups.values():
        rep = max(members, key=lambda m: (sharp.get(m, 0.0), -ids.index(m)))
        reps.append(rep)
        for m in members:
            rep_of[m] = rep
    reps.sort(key=ids.index)

    def g_inl(a, b):  # dopasowania między grupami = max po członkach
        ga = [m for m in ids if rep_of[m] == a]
        gb = [m for m in ids if rep_of[m] == b]
        return max(inl(x, y) for x in ga for y in gb)

    # 2) kandydaci (bez przejść wykluczonych, np. przez ściany)
    exclude = exclude or set()
    cand = {a: [] for a in reps}
    for k, a in enumerate(reps):
        for b in reps[k + 1:]:
            if frozenset((a, b)) in exclude:
                continue
            d, n = dist(a, b), g_inl(a, b)
            if d <= LINK_MAX_DIST_M and n >= LINK_MIN_INLIERS:
                cand[a].append((d, b))
                cand[b].append((d, a))

    # 3) przycinanie kątowe: w sektorze zostaje najbliższy
    def azimuth(a, b):
        v = pos[b][:2] - pos[a][:2]
        return math.degrees(math.atan2(v[0], v[1]))

    edges = set()
    for a in reps:
        kept = []
        for d, b in sorted(cand[a]):
            az = azimuth(a, b)
            if all(abs((az - k + 180) % 360 - 180) >= SECTOR_DEG for k in kept) and len(kept) < MAX_LINKS:
                kept.append(az)
                edges.add(tuple(sorted((a, b))))

    # 4) spójność: łączymy składowe najlepszą parą
    def components():
        par = {r: r for r in reps}
        for a, b in edges:
            par[_find(par, b)] = _find(par, a)
        comp = {}
        for r in reps:
            comp.setdefault(_find(par, r), []).append(r)
        return list(comp.values())

    bridges = []
    comps = components()
    while len(comps) > 1:
        best = None
        for ci in range(len(comps)):
            for cj in range(ci + 1, len(comps)):
                for a in comps[ci]:
                    for b in comps[cj]:
                        d, n = dist(a, b), g_inl(a, b)
                        if d <= BRIDGE_MAX_DIST_M and n >= 15 and (best is None or n > best[0]):
                            best = (n, a, b)
        if best is None:
            break  # nie da się połączyć — zgłaszamy w statystykach
        edges.add(tuple(sorted(best[1:])))
        bridges.append(list(best[1:]))
        comps = components()

    # 5) hotspoty: kierunek z A do punktu podłogi pod B
    scenes = {}
    for a in reps:
        head = heading_xy(rot[a])
        links = []
        for e in sorted(edges):
            if a not in e:
                continue
            b = e[1] if e[0] == a else e[0]
            target = np.array([pos[b][0], pos[b][1], 0.0])
            yaw, pitch = yaw_pitch_in_pano(rot[a], pos[a], target)
            vec = rot[a].T @ (target - pos[a])  # ramka panoramy A [m]
            links.append({"to": b, "yaw": round(yaw, 2), "pitch": round(pitch, 2), "distance": round(dist(a, b), 3),
                          "vec": [round(float(v), 4) for v in vec]})
        links.sort(key=lambda l: l["yaw"])
        scenes[a] = {"heading_deg": round(math.degrees(math.atan2(head[0], head[1])), 3), "links": links}

    return {"start": reps[0] if reps else None, "duplicates": {m: r for m, r in rep_of.items() if m != r},
            "scenes": scenes, "edges": [list(e) for e in sorted(edges)], "bridges": bridges,
            "components": len(comps)}
