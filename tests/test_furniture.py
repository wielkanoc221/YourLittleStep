"""Meble (bryły 3D) na danych syntetycznych: pokój 4×3 m, łóżko, stół z nawisem (pusto pod blatem), wisząca lampa."""
import numpy as np

from yourlittlestep.furniture import VOX, camera_depth, layout_depth, room_volume, volume_mesh

ROOM = {"id": "r1", "polygon": [[0, 0], [4, 0], [4, 3], [0, 3]], "ceiling_m": 2.6}
WALLS = np.array([[0, 0, 4, 0], [4, 0, 4, 3], [4, 3, 0, 3], [0, 3, 0, 0]], float)
BED = (0.3, 0.3, 1.9, 2.3, 0.0, 0.55)
TABLE = (2.6, 1.2, 3.6, 2.0, 0.70, 0.76)  # sam blat (nogi pomijalne) → nawis
LAMP = (1.9, 1.3, 2.2, 1.6, 1.75, 2.0)


def box_hit(C, d, x0, y0, x1, y1, z0, z1):
    lo, hi = np.array([x0, y0, z0]), np.array([x1, y1, z1])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - C) / d, (hi - C) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
    return np.where((tmax >= tmin) & (tmax > 0), np.maximum(tmin, 0), np.inf)


def synth_rays(C, n=120000, seed=0):
    d = np.random.default_rng(seed).normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d = d[d[:, 2] < 0.6]
    t = layout_depth(d, C, WALLS, ROOM["ceiling_m"])
    for b in (BED, TABLE, LAMP):
        t = np.minimum(t, box_hit(C, d, *b))
    return C, d.astype(np.float32), t.astype(np.float32)


def test_volume_bed_table_overhang_lamp_removed_and_mesh():
    cams = [np.array(c, np.float32) for c in ([2.3, 0.4, 1.3], [3.7, 0.3, 1.3], [2.3, 2.7, 1.3], [3.7, 2.7, 1.3], [0.2, 2.8, 1.3])]
    rays = [synth_rays(C, seed=i) for i, C in enumerate(cams)]
    vol, lo = room_volume(ROOM, rays, len(rays), [c[:2] for c in cams])

    def at(x, y, z):
        i = ((np.array([x, y, z]) - lo) / VOX).astype(int)
        return bool(vol[i[0], i[1], i[2]])

    assert at(1.1, 1.3, 0.3) and at(1.1, 1.3, 0.5)  # łóżko pełne (nie skorupa)
    assert not at(1.1, 1.3, 0.75)  # nad łóżkiem pusto
    assert at(3.1, 1.6, 0.73)  # blat stołu
    assert not at(3.1, 1.6, 0.35)  # pod blatem pusto (nawis)
    assert not at(2.05, 1.45, 1.85)  # lampa wisząca usunięta
    fp = vol.any(2).sum() * VOX * VOX
    expect = (BED[2] - BED[0]) * (BED[3] - BED[1]) + (TABLE[2] - TABLE[0]) * (TABLE[3] - TABLE[1])
    assert abs(fp - expect) / expect < 0.25, (fp, expect)
    v, t = volume_mesh(vol, lo)
    assert len(t) > 500 and t.max() < len(v)
    assert 0.45 < np.percentile(v[(v[:, 0] < 1.9) & (v[:, 1] < 2.3), 2], 99) < 0.65  # wierzch łóżka
    dm = camera_depth(cams[0], np.eye(3), WALLS, 2.6, [(vol, lo)])
    assert dm.shape == (128, 256) and np.isfinite(dm).all() and dm.min() > 0.05
