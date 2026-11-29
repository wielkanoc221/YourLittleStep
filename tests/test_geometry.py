"""Syntetyczna scena: znane pozy → „COLMAP” (dowolna similarność) → postprocess → porównanie."""
import math

import numpy as np

from yourlittlestep.geometry import CAM_FROM_PANO, heading_xy, yaw_pitch_in_pano
from yourlittlestep.sfm import postprocess


def R_wp(psi_deg):
    p = math.radians(psi_deg)
    fwd = np.array([math.sin(p), math.cos(p), 0])
    right = np.array([math.cos(p), -math.sin(p), 0])
    return np.column_stack([right, fwd, [0, 0, 1.0]])


def rand_rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def make_scene(rng, h=1.29):
    pos = np.array([[0, 0, h], [2.0, 0.5, h], [3.0, -1.5, h], [-1.0, 2.0, h]])
    yaws = [30.0, -75.0, 160.0, 5.0]
    floor = np.column_stack([rng.uniform(-3, 5, 3000), rng.uniform(-4, 4, 3000), np.zeros(3000)])
    wall = np.column_stack([np.full(500, 5.0), rng.uniform(-4, 4, 500), rng.uniform(0, 2.5, 500)])
    return pos, yaws, np.vstack([floor, wall])


def to_colmap(pos, yaws, pts, rng):
    Q, s0, t = rand_rot(rng), 3.7, rng.normal(size=3) * 10
    cams = {}
    for i, (p, y) in enumerate(zip(pos, yaws)):
        Rwc = Q @ R_wp(y) @ CAM_FROM_PANO.T
        cams[f"s{i}"] = (Rwc.T, s0 * Q @ p + t)
    return cams, (s0 * (Q @ pts.T)).T + t


def test_postprocess_recovers_metric_poses():
    rng = np.random.default_rng(1)
    pos, yaws, pts = make_scene(rng)
    cams, P = to_colmap(pos, yaws, pts, rng)
    out = postprocess(cams, P, ["s0", "s1", "s2", "s3"], camera_height_m=1.29)
    # Oczekiwane: obrót wokół Z tak, by s0 patrzyło na +Y; początek pod s0.
    a = math.radians(yaws[0])
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    for i in range(4):
        got = np.array(out["poses"][f"s{i}"]["position"])
        exp = Rz @ (pos[i] - [pos[0][0], pos[0][1], 0])
        assert np.allclose(got, exp, atol=0.02), (i, got, exp)
        R = np.array(out["poses"][f"s{i}"]["rotation"])
        assert np.allclose(R, Rz @ R_wp(yaws[i]), atol=1e-3)
    assert max(out["tilt_deg"]) < 0.1
    assert np.allclose(out["heights_m"], 1.29, atol=0.02)


def test_heading_and_yaw_to_target():
    R = R_wp(90.0)  # patrzy na +X
    assert np.allclose(heading_xy(R), [1, 0], atol=1e-9)
    yaw, pitch = yaw_pitch_in_pano(R, [0, 0, 1.3], [0, -2, 1.3])  # cel na -Y = 90° w prawo od +X
    assert abs(yaw - 90) < 1e-6 and abs(pitch) < 1e-6
    yaw, pitch = yaw_pitch_in_pano(R, [0, 0, 1.3], [1, 0, 0.3])  # na wprost, 45° w dół
    assert abs(yaw) < 1e-6 and abs(pitch + 45) < 1e-6


def test_outlier_height_rejected():
    from yourlittlestep.sfm import _reject_outliers

    eye = np.eye(3).tolist()
    pp = {"poses": {f"s{i}": {"position": [i, 0, z], "rotation": eye} for i, z in enumerate([1.29, 1.30, 1.28, 2759.0, 1.31])},
          "heights_m": [1.29, 1.30, 1.28, 2759.0, 1.31], "tilt_deg": [0.1] * 5}
    assert _reject_outliers(pp) == ["s3"]
    assert "s3" not in pp["poses"] and len(pp["heights_m"]) == 4 and max(pp["heights_m"]) < 1.4


def test_solve_center_known_rotation_with_outliers():
    from yourlittlestep.sfm import solve_center_known_rotation

    rng = np.random.default_rng(3)
    C = np.array([1.0, -2.0, 1.29])
    P = rng.uniform(-4, 4, (200, 3))
    rays = P - C
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    rays[:40] = rng.normal(size=(40, 3))  # 20% błędnych dopasowań
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    r = solve_center_known_rotation(P, rays)
    assert np.linalg.norm(r["position"] - C) < 1e-6 and r["inliers"] >= 160


def test_relocalize_translation_from_floor():
    """Para kamer na wys. 1.29 m, punkty podłogi i mebli → poprawna długość baseline."""
    from yourlittlestep.sfm import relocalize_translation

    rng = np.random.default_rng(5)
    Rn, Rx = R_wp(10.0), R_wp(-40.0)
    Cn, Cx = np.array([0.0, 0, 1.29]), np.array([0.7, 0.5, 1.29])
    floor = np.column_stack([rng.uniform(-2, 2, 150), rng.uniform(-2, 2, 150), np.zeros(150)])
    table = np.column_stack([rng.uniform(1, 2, 150), rng.uniform(-1, 0, 150), np.full(150, 0.75)])  # gęstszy poziom wyżej
    P = np.vstack([floor, table])

    def cam_rays(R, C):
        v = P - C
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v @ (R @ CAM_FROM_PANO.T)  # świat → kamera COLMAP

    r = relocalize_translation(Rn, Cn, Rx, cam_rays(Rn, Cn), cam_rays(Rx, Cx))
    assert "error" not in r, r
    assert np.linalg.norm(r["position"] - Cx) < 0.03, r["position"]
