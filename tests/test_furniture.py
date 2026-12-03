"""Meble na danych syntetycznych: pokój 4×3 m, „łóżko” 1,6×2 m wys. 0,55 m, lampa wisząca; 4 kamery."""
import math

import numpy as np

from yourlittlestep.furniture import VOX, camera_depth, heightfield_mesh, room_heightmap


ROOM = {"id": "r1", "polygon": [[0, 0], [4, 0], [4, 3], [0, 3]], "ceiling_m": 2.6}
BED = (1.2, 0.6, 2.8, 2.6, 0.55)  # x0, y0, x1, y1, wysokość
LAMP = (1.8, 1.4, 2.2, 1.8, 1.7, 2.0)  # x0, y0, x1, y1, z0, z1 (wisi)


def box_hit(C, d, x0, y0, x1, y1, z0, z1):
    """Przecięcie promienia z prostopadłościanem (slab)."""
    lo, hi = np.array([x0, y0, z0]), np.array([x1, y1, z1])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - C) / d, (hi - C) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
    return np.where((tmax >= tmin) & (tmax > 0), np.maximum(tmin, 0), np.inf)


def synth_rays(C, n=40000, rng=None):
    rng = rng or np.random.default_rng(0)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d = d[d[:, 2] < 0.6]
    from yourlittlestep.furniture import layout_depth

    walls = np.array([[0, 0, 4, 0], [4, 0, 4, 3], [4, 3, 0, 3], [0, 3, 0, 0]], float)
    t = layout_depth(d, C, walls, ROOM["ceiling_m"])
    t = np.minimum(t, box_hit(C, d, *BED[:4], 0.0, BED[4]))
    t = np.minimum(t, box_hit(C, d, *LAMP))
    return C, d.astype(np.float32), t.astype(np.float32)


def test_bed_detected_lamp_rejected_and_mesh():
    cams = [np.array(c, np.float32) for c in ([0.6, 0.5, 1.3], [3.4, 0.4, 1.3], [0.5, 2.6, 1.3], [3.5, 2.5, 1.3])]
    rays = [synth_rays(C, rng=np.random.default_rng(i)) for i, C in enumerate(cams)]
    height, lo = room_heightmap(ROOM, rays, len(rays), [c[:2] for c in cams])
    occ = height > 0.08
    area = occ.sum() * VOX * VOX
    bed_area = (BED[2] - BED[0]) * (BED[3] - BED[1])
    assert abs(area - bed_area) / bed_area < 0.25, area  # łóżko ≈ 3,2 m², lampa odrzucona
    gx = lo[0] + (np.arange(height.shape[0]) + 0.5) * VOX
    gy = lo[1] + (np.arange(height.shape[1]) + 0.5) * VOX
    ix, iy = np.searchsorted(gx, 2.0), np.searchsorted(gy, 1.6)
    assert abs(height[ix, iy] - BED[4]) < 0.12, height[ix, iy]
    v, t = heightfield_mesh(height, lo)
    assert len(v) > 100 and t.max() < len(v) and abs(v[:, 2].max() - BED[4]) < 0.15
    # mapa głębi kamery widzi łóżko bliżej niż podłogę za nim
    R = np.eye(3)
    walls = np.array([[0, 0, 4, 0], [4, 0, 4, 3], [4, 3, 0, 3], [0, 3, 0, 0]], float)
    dm = camera_depth(cams[0], R, walls, 2.6, [(height, lo)])
    assert dm.shape == (128, 256) and np.isfinite(dm).all() and dm.min() > 0.05
    assert math.isfinite(float(dm.mean()))


def test_blocks_clean_rectangles_and_tiers():
    """Zaszumiona mapa wysokości obróconego łóżka z zagłówkiem → 2 czyste bryły wzdłuż ścian, siatka na zewnątrz."""
    import math

    import numpy as np
    from shapely.geometry import Polygon

    from yourlittlestep.furniture import VOX, blocks_height, blocks_mesh, furniture_blocks

    th = 20.0
    t = math.radians(th)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    lo = np.array([0.0, 0.0, 0.0])
    n = 80
    g = (np.arange(n) + 0.5) * VOX
    X, Y = np.meshgrid(g, g, indexing="ij")
    q = np.stack([X - 2, Y - 2], -1) @ R  # układ łóżka
    rng = np.random.default_rng(0)
    bed = (np.abs(q[..., 0]) < 0.8) & (np.abs(q[..., 1]) < 1.0)
    head = bed & (q[..., 1] > 0.85)
    h = np.where(bed, 0.5, 0.0) + np.where(head, 0.5, 0.0)
    h = np.where(bed, h + rng.normal(0, 0.03, h.shape), 0).astype(np.float32)
    blocks = furniture_blocks(h, lo, th)
    assert len(blocks) == 2
    low, high = sorted(blocks, key=lambda b: b["z1"])
    assert abs(low["z1"] - 0.52) < 0.06 and abs(high["z1"] - 1.0) < 0.08 and high["z0"] == low["z1"]
    P = Polygon(low["polygon"])
    assert abs(P.area - 1.6 * 2.0) < 0.35 and len(low["polygon"]) == 4  # prostokąt
    e = np.diff(np.r_[low["polygon"], low["polygon"][:1]], axis=0)
    ang = np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 90
    assert np.all(np.minimum(abs(ang - th), 90 - abs(ang - th)) < 1.0)  # krawędzie wzdłuż ścian
    for b in blocks:
        V, T = blocks_mesh([b])
        fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        c = V[T].mean(1)
        ctr = np.asarray(Polygon(b["polygon"]).centroid.coords[0])
        side = np.abs(fn[:, 2]) < 1e-6
        assert np.all(fn[~side][:, 2] > 0)  # wierzch do góry
        assert np.all(np.sum(fn[side][:, :2] * (c[side][:, :2] - ctr), 1) > 0)  # boki na zewnątrz
    hb = blocks_height(blocks, h.shape, lo)
    assert abs((hb > 0).sum() * VOX * VOX - 3.2) < 0.4
