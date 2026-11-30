"""Rzut na danych syntetycznych: 2 pokoje obrócone o 25°, zaszumione obrysy z kilku punktów, drzwi."""
import math

import numpy as np
from shapely.geometry import Polygon

from yourlittlestep.layout import build_layout, manhattan_angle


def rot(t):
    t = math.radians(t)
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


THETA = 25.0
ROOM_A = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], float)      # 12 m²
ROOM_B = np.array([[4.12, 0], [7.12, 0], [7.12, 3], [4.12, 3]], float)  # 9 m², ściana 12 cm


def floor_outline(room, cam, rng, n=512, noise=0.03):
    """Obrys „z panoramy”: promienie z kamery do ścian prostokąta + szum."""
    out = []
    x0, y0 = room.min(0)
    x1, y1 = room.max(0)
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        d = np.array([math.sin(a), math.cos(a)])
        ts = []
        for k, lo, hi in ((0, x0, x1), (1, y0, y1)):
            if abs(d[k]) > 1e-9:
                ts += [(lo - cam[k]) / d[k], (hi - cam[k]) / d[k]]
        t = min(t for t in ts if t > 0)
        out.append(cam + d * t * (1 + rng.normal(0, noise)))
    return np.array(out)


def make(rng):
    R = rot(THETA)
    cams = {"a1": [0.6, 2.7], "a2": [3, 2], "a3": [2, 1.5], "b1": [5, 1], "b2": [6.5, 2.7]}
    floors, poses = {}, {}
    for sid, c in cams.items():
        room = ROOM_A if sid[0] == "a" else ROOM_B
        floors[sid] = floor_outline(room, np.array(c, float), rng) @ R.T
        w = R @ np.array(c, float)
        poses[sid] = {"position": [w[0], w[1], 1.3], "rotation": np.eye(3).tolist()}
    return floors, poses


def test_manhattan_angle_recovered():
    rng = np.random.default_rng(0)
    floors, _ = make(rng)
    assert abs(manhattan_angle(list(floors.values())) - THETA) < 1.0


def test_two_rooms_areas_door_and_wall_filter():
    rng = np.random.default_rng(1)
    floors, poses = make(rng)
    ceil = {s: 2.6 + rng.normal(0, 0.02) for s in floors}
    # a2–b1 i a3–b1 przez drzwi (x=4, y≈1,2–1,5); a1–b2 przecina ścianę 1,2 m dalej (y=2,7) → przez ścianę
    edges = [["a2", "b1"], ["a3", "b1"], ["a1", "b2"]]
    pairs = {("a2", "b1"): 300, ("a3", "b1"): 200, ("a1", "b2"): 40}
    L = build_layout(floors, ceil, poses, edges, pairs)
    assert len(L["rooms"]) == 2
    areas = sorted(r["area_m2"] for r in L["rooms"])
    assert abs(areas[0] - 9) / 9 < 0.06 and abs(areas[1] - 12) / 12 < 0.06, areas
    for r in L["rooms"]:  # ściany pod kątem prostym, zgodnie z kierunkiem Manhattan
        P = np.array(r["polygon"])
        d = np.diff(np.vstack([P, P[:1]]), axis=0)
        ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90
        assert np.all(np.minimum(abs(ang - THETA), 90 - abs(ang - THETA)) < 1.5), ang
        assert abs(r["ceiling_m"] - 2.6) < 0.05
    assert len(L["openings"]) == 1
    door = np.array(L["openings"][0]["p"]) @ rot(THETA)  # z powrotem do układu pokoi
    assert abs(door[0] - 4.06) < 0.25
    assert ["a1", "b2"] in L["removed_edges"]
    # ściany mają wycięty otwór: suma długości < obwody
    total = sum(math.dist(w[:2], w[2:4]) for w in L["walls"])
    perim = sum(Polygon(r["polygon"]).length for r in L["rooms"])
    assert perim - total > 1.2  # 2 × 0,8 m drzwi (z tolerancją)


def test_scale_recovered_from_outline_consistency():
    """Pozycje SfM zawyżone 1,7× → estymator z obrysów (metrycznych) zwraca ≈ 1/1,7."""
    from yourlittlestep.layout import estimate_scale

    rng = np.random.default_rng(4)
    floors, poses = make(rng)
    local = {s: f - np.array(poses[s]["position"][:2]) for s, f in floors.items()}
    centers = {s: np.array(poses[s]["position"][:2]) * 1.7 for s in floors}
    r = estimate_scale(local, centers, None)
    assert abs(r["scale"] * 1.7 - 1) < 0.04, r
    ok = estimate_scale(local, {s: np.array(poses[s]["position"][:2]) for s in floors}, None)
    assert abs(ok["scale"] - 1) < 0.04, ok
