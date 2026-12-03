"""Automatyczny rzut: obrysy podłogi z panoram (HorizonNet) → pokoje, ściany pod kątem prostym, drzwi.

Wejście: per scena obrys podłogi w świecie (N×2) i wysokość sufitu; pozy; graf spaceru.
Wyjście: {"rooms": [...], "openings": [...], "manhattan_deg", "walls": [[x1,y1,x2,y2], ...]}.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.validation import make_valid

GRID_M = 0.02
MIN_EDGE_M = 0.25
DOOR_W_M = 0.80
DOOR_H_M = 2.03


# ---------- geometria pomocnicza ----------
def _poly(xy) -> Polygon:
    p = Polygon(xy)
    if not p.is_valid:
        p = make_valid(p)
        if p.geom_type != "Polygon":  # największy kawałek
            p = max(getattr(p, "geoms", [p]), key=lambda g: g.area)
    return p


def manhattan_angle(polys: list[np.ndarray]) -> float:
    """Dominujący kierunek ścian (°, mod 90). 1) histogram orientacji cięciw ważony długością,
    2) dokładnie: średnia kołowa (na kącie ×4) z cięciw w ±8° od szczytu."""
    A, Wt = [], []
    for xy in polys:
        xy = np.asarray(xy, float)
        k = max(1, min(8, len(xy) // 16))  # cięciwy zamiast sąsiednich krawędzi → odporność na szum
        d = np.roll(xy, -k, axis=0) - xy
        A.append(np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90)
        Wt.append(np.hypot(d[:, 0], d[:, 1]))
    a, w = np.concatenate(A), np.concatenate(Wt)
    hist = np.zeros(90)
    np.add.at(hist, a.astype(int) % 90, w)
    k = np.convolve(np.r_[hist[-3:], hist, hist[:3]], np.ones(7) / 7, "valid")
    peak = float(np.argmax(k)) + 0.5
    diff = (a - peak + 45) % 90 - 45
    sel = np.abs(diff) < 8
    if not sel.any():
        return peak % 90
    ang4 = np.radians(a[sel] * 4)
    m = math.degrees(math.atan2(np.sum(w[sel] * np.sin(ang4)), np.sum(w[sel] * np.cos(ang4)))) / 4
    return float(m % 90)


def _rot(theta_deg: float) -> np.ndarray:
    t = math.radians(theta_deg)
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def rectilinear(mask: np.ndarray, origin: np.ndarray, theta: float, cell: float = GRID_M,
                eps_px: float = 5.0, min_edge: float = MIN_EDGE_M) -> np.ndarray | None:
    """Maska (w układzie obróconym o −theta) → wielokąt o krawędziach poziomych/pionowych (w świecie)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
    c = cv2.approxPolyDP(c.astype(np.float32).reshape(-1, 1, 2), eps_px, True)[:, 0, :].astype(float)
    if len(c) < 3:
        return None
    # każdą krawędź przyciągamy do osi; scalamy kolejne o tej samej orientacji
    n = len(c)
    segs = []  # (orient 'h'|'v', współrzędna stała, długość)
    for i in range(n):
        a, b = c[i], c[(i + 1) % n]
        dx, dy = b - a
        if abs(dx) >= abs(dy):
            segs.append(["h", (a[1] + b[1]) / 2, abs(dx) * cell])
        else:
            segs.append(["v", (a[0] + b[0]) / 2, abs(dy) * cell])
    changed = True
    while changed and len(segs) > 4:
        changed = False
        # scal sąsiednie o tej samej orientacji
        out = []
        for s in segs:
            if out and out[-1][0] == s[0]:
                L = out[-1][2] + s[2]
                out[-1][1] = (out[-1][1] * out[-1][2] + s[1] * s[2]) / max(L, 1e-9)
                out[-1][2] = L
                changed = True
            else:
                out.append(s)
        if len(out) > 1 and out[0][0] == out[-1][0]:
            L = out[0][2] + out[-1][2]
            out[0][1] = (out[0][1] * out[0][2] + out[-1][1] * out[-1][2]) / max(L, 1e-9)
            out[0][2] = L
            out.pop()
            changed = True
        # usuń najkrótszy ząbek
        if len(out) > 4:
            k = int(np.argmin([s[2] for s in out]))
            if out[k][2] < min_edge:
                out.pop(k)
                changed = True
        segs = out
    if len(segs) < 4 or len(segs) % 2:
        return None
    # wierzchołki = przecięcia kolejnych (h, v)
    pts = []
    for i in range(len(segs)):
        s1, s2 = segs[i], segs[(i + 1) % len(segs)]
        if s1[0] == s2[0]:
            return None
        x = s1[1] if s1[0] == "v" else s2[1]
        y = s1[1] if s1[0] == "h" else s2[1]
        pts.append([x, y])
    P = np.array(pts) * cell + origin  # w układzie obróconym
    return P @ _rot(theta).T  # z powrotem do świata


# ---------- skala ----------
def _ray_hits(edges_a: np.ndarray, edges_b: np.ndarray, origin: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Najbliższe przecięcie półprostych (origin + t·dir) z odcinkami (a→b). Zwraca t (inf = brak)."""
    e = edges_b - edges_a  # E×2
    p = edges_a - origin  # E×2
    den = dirs[:, None, 0] * e[None, :, 1] - dirs[:, None, 1] * e[None, :, 0]  # D×E
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (p[None, :, 0] * e[None, :, 1] - p[None, :, 1] * e[None, :, 0]) / den
        q = (p[None, :, 0] * dirs[:, None, 1] - p[None, :, 1] * dirs[:, None, 0]) / den
    ok = (np.abs(den) > 1e-12) & (t > 0.05) & (q >= 0) & (q <= 1)
    return np.where(ok, t, np.inf).min(1)


def estimate_scale(local_floor: dict[str, np.ndarray], centers: dict[str, np.ndarray],
                   pairs: dict | None = None, lo: float = 0.4, hi: float = 2.5) -> dict:
    """Skala pozycji (xy) z obrysów metrycznych: z punktu B (pozycja × skala) promienie trafiają w obrys A;
    odległości mają się zgadzać z tymi, które B zmierzył sam. Minimalizujemy medianę |log(d_A/d_B)|."""
    ids = [i for i in local_floor if i in centers]
    K = 72
    yaws = np.linspace(0, 2 * np.pi, K, endpoint=False)
    dirs = np.stack([np.sin(yaws), np.cos(yaws)], 1)
    edges, own, shape = {}, {}, {}
    for i in ids:
        P = local_floor[i][:: max(1, len(local_floor[i]) // 256)]
        edges[i] = (P, np.roll(P, -1, axis=0))
        shape[i] = _poly(P)
        own[i] = _ray_hits(*edges[i], np.zeros(2), dirs)  # odległości mierzone przez samo zdjęcie
    cand = []
    for a_i, a in enumerate(ids):
        for b in ids[a_i + 1:]:
            n = (pairs or {}).get((a, b), (pairs or {}).get((b, a), 0))
            if (pairs is None or n >= 50) and np.linalg.norm(centers[b] - centers[a]) < 8:
                cand.append((a, b))
    if not cand:
        return {"scale": 1.0, "score": float("nan"), "score_at_1": float("nan"), "pairs": 0}

    def cost(sc):
        res = []
        for a, b in cand:
            for x, y in ((a, b), (b, a)):
                off = (centers[y] - centers[x]) * sc  # pozycja y w układzie x
                if not np.isfinite(own[x]).any():
                    continue
                if not shape[x].contains(Point(off)):  # y poza pokojem widzianym przez x → pełna kara
                    res.append(np.full(K // 3, 1.0))
                    continue
                pred = _ray_hits(*edges[x], off, dirs)
                ok = np.isfinite(pred) & np.isfinite(own[y])
                if ok.sum() > K // 3:
                    res.append(np.abs(np.log(pred[ok] / own[y][ok])))
        if not res:
            return np.inf
        r = np.concatenate(res)
        return float(np.median(r))

    grid = np.geomspace(lo, hi, 81)
    cs = [cost(g) for g in grid]
    k = int(np.argmin(cs))
    fine = np.geomspace(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)], 41)
    fc = [cost(g) for g in fine]
    j = int(np.argmin(fc))
    return {"scale": float(fine[j]), "score": round(fc[j], 4), "score_at_1": round(cost(1.0), 4), "pairs": len(cand),
            "at_bound": bool(k in (0, len(grid) - 1))}


# ---------- główny algorytm ----------
def build_layout(scene_floor: dict[str, np.ndarray], scene_ceil: dict[str, float], poses: dict[str, dict],
                 tour_edges: list[list[str]] | None = None, pair_inliers: dict | None = None) -> dict:
    ids = [s for s in scene_floor if s in poses]
    polys = {s: _poly(scene_floor[s]) for s in ids}
    pos = {s: np.array(poses[s]["position"][:2]) for s in ids}

    # 1) pokoje: wzajemne zawieranie (z marginesem) → składowe spójne
    inside = {s: {t for t in ids if polys[s].buffer(-0.15).contains(Point(pos[t]))} for s in ids}
    parent = {s: s for s in ids}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for s in ids:
        for t in inside[s]:
            if s != t and s in inside[t]:
                parent[find(t)] = find(s)
    groups: dict[str, list[str]] = {}
    for s in ids:
        groups.setdefault(find(s), []).append(s)
    # małe grupy (1 zdjęcie, np. w progu) dołączamy do pokoju, z którym najbardziej się pokrywają
    big = {k: v for k, v in groups.items() if len(v) >= 2}
    for k, v in list(groups.items()):
        if len(v) >= 2 or not big:
            continue
        pv = polys[v[0]]
        best = max(big, key=lambda g: max(pv.intersection(polys[m]).area for m in big[g]) / max(pv.area, 1e-9))
        ov = max(pv.intersection(polys[m]).area for m in big[best]) / max(pv.area, 1e-9)
        if ov > 0.3:
            big[best].extend(v)
            del groups[k]

    theta = manhattan_angle([scene_floor[s] for s in ids])
    Rinv = _rot(-theta)

    rooms = []
    for members in sorted(groups.values(), key=lambda m: min(ids.index(x) for x in m)):
        # 2) fuzja głosowaniem w układzie obróconym
        local = [np.asarray(polys[s].exterior.coords) @ Rinv.T for s in members]
        allp = np.vstack(local)
        origin = allp.min(0) - 0.1
        size = np.ceil((allp.max(0) + 0.1 - origin) / GRID_M).astype(int) + 1
        votes = np.zeros((size[1], size[0]), np.uint16)
        for xy in local:
            m = np.zeros_like(votes, np.uint8)
            cv2.fillPoly(m, [np.round((xy - origin) / GRID_M).astype(np.int32)], 1)
            votes += m
        need = max(1, math.ceil(0.5 * len(members)))
        mask = (votes >= need).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        poly = rectilinear(mask, origin, theta)
        if poly is None:
            continue
        P = _poly(poly)
        if P.exterior.is_ccw is False:
            poly = poly[::-1]
            P = _poly(poly)
        ceil_vals = [scene_ceil[s] for s in members if s in scene_ceil]
        rooms.append({
            "id": f"r{len(rooms) + 1}", "name": f"Pomieszczenie {len(rooms) + 1}", "scenes": members, "polygon": np.round(poly, 4).tolist(),
            "area_m2": round(P.area, 2), "ceiling_m": round(float(np.median(ceil_vals)), 3) if ceil_vals else 2.6,
        })

    if rooms:
        all_c = [scene_ceil[s] for s in ids if s in scene_ceil]
        med = float(np.median(all_c)) if all_c else 2.6
        for r in rooms:
            if len(r["scenes"]) < 3 and abs(r["ceiling_m"] - med) > 0.08 * med:
                r["ceiling_m"] = round(med, 3)
                r["ceiling_source"] = "mediana mieszkania"

    room_of = {s: r["id"] for r in rooms for s in r["scenes"]}
    rpoly = {r["id"]: _poly(r["polygon"]) for r in rooms}

    # 3) drzwi z przejść spaceru między pokojami + filtr przejść przez ściany
    openings, removed = [], []
    by_pair: dict[tuple, list] = {}
    for a, b in tour_edges or []:
        ra, rb = room_of.get(a), room_of.get(b)
        if not ra or not rb or ra == rb:
            continue
        seg = LineString([pos[a], pos[b]])
        pts = []
        for rr in (ra, rb):
            x = seg.intersection(rpoly[rr].exterior)
            pts += [x] if x.geom_type == "Point" else [g for g in getattr(x, "geoms", []) if g.geom_type == "Point"]
        if not pts:  # obrysy nachodzą: rzut środka odcinka na najbliższą granicę
            mid = seg.interpolate(0.5, normalized=True)
            ext = rpoly[ra].exterior
            pts = [ext.interpolate(ext.project(mid))]
        # punkt najbliżej granicy między pokojami: średnia przecięć
        pts = [Point(np.mean([p.coords[0] for p in pts], axis=0))]
        # przechodzi przez inny pokój → przez ścianę
        through = [r for r, p in rpoly.items() if r not in (ra, rb) and seg.crosses(p) and seg.intersection(p).length > 0.15]
        n = (pair_inliers or {}).get((a, b), (pair_inliers or {}).get((b, a), 1))
        by_pair.setdefault(tuple(sorted((ra, rb))), []).append({"edge": [a, b], "p": np.array(pts[0].coords[0]),
                                                                 "w": n, "through": through})
    for pair, items in by_pair.items():
        ok = [i for i in items if not i["through"]]
        removed += [i["edge"] for i in items if i["through"]]
        if not ok:
            continue
        # klaster drzwi: najsilniejsze przejście, pozostałe muszą przecinać ścianę blisko niego
        best = max(ok, key=lambda i: i["w"])
        door = [i for i in ok if np.linalg.norm(i["p"] - best["p"]) < DOOR_W_M / 2 + 0.10]
        removed += [i["edge"] for i in ok if i not in door]
        c = np.average([i["p"] for i in door], axis=0, weights=[i["w"] for i in door])
        openings.append({"rooms": list(pair), "p": np.round(c, 4).tolist(), "width": DOOR_W_M,
                         "support": [i["edge"] for i in door]})

    # 4) ściany (wszystkie krawędzie pokoi, wielokąty CCW → normalna do wnętrza = lewa) z wyciętymi otworami
    walls, wall_rooms, lintels = [], [], []
    for r in rooms:
        P = r["polygon"]
        for i in range(len(P)):
            a, b = np.array(P[i]), np.array(P[(i + 1) % len(P)])
            pieces = [(a, b)]
            for o in openings:
                if r["id"] not in o["rooms"]:
                    continue
                c = np.array(o["p"])
                nxt = []
                for s, e in pieces:
                    d = e - s
                    L = np.linalg.norm(d)
                    if L < 1e-6:
                        continue
                    u = d / L
                    t = float(np.dot(c - s, u))
                    off = float(np.linalg.norm((c - s) - t * u))
                    if off < 0.35 and -0.2 < t < L + 0.2:
                        t0, t1 = t - o["width"] / 2, t + o["width"] / 2
                        g0, g1 = s + u * max(t0, 0), s + u * min(t1, L)
                        if r["ceiling_m"] > DOOR_H_M + 0.05 and np.linalg.norm(g1 - g0) > 0.05:  # nadproże nad drzwiami
                            lintels.append([*np.round(g0, 4).tolist(), *np.round(g1, 4).tolist(), DOOR_H_M, r["ceiling_m"], r["id"]])
                        if t0 > 0.02:
                            nxt.append((s, s + u * min(t0, L)))
                        if t1 < L - 0.02:
                            nxt.append((s + u * max(t1, 0), e))
                    else:
                        nxt.append((s, e))
                pieces = nxt
            walls += [[*np.round(s, 4).tolist(), *np.round(e, 4).tolist(), r["ceiling_m"]] for s, e in pieces]
            wall_rooms += [r["id"]] * len(pieces)

    return {"rooms": rooms, "openings": openings, "walls": walls, "wall_rooms": wall_rooms, "lintels": lintels,
            "manhattan_deg": round(theta, 2),
            "removed_edges": removed, "room_of": room_of}
