"""Konwencje geometrii (jedno źródło prawdy).

Świat: metry, Z w górę, podłoga z=0, X/Y poziomo; początek = rzut pierwszej zarejestrowanej sceny,
oś +Y = kierunek „na wprost” (środek panoramy) tej sceny.
Ramka panoramy: x = w prawo (u=0.75), y = na wprost (u=0.5), z = w górę.
Viewer: yaw=0 → u=0.5, +yaw → w prawo; pitch + → w górę.
Kamera COLMAP (EQUIRECTANGULAR): +X prawo, +Y dół, +Z na wprost.
"""
import math

import numpy as np

# Kolumny: osie ramki panoramy wyrażone w układzie kamery COLMAP.
CAM_FROM_PANO = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


def yaw_pitch_in_pano(world_from_pano: np.ndarray, origin: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Kąty (°) we współrzędnych viewera, pod którymi z panoramy widać punkt `target`."""
    d = np.asarray(world_from_pano).T @ (np.asarray(target, float) - np.asarray(origin, float))
    yaw = math.degrees(math.atan2(d[0], d[1]))
    pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    return yaw, pitch


def heading_xy(world_from_pano: np.ndarray) -> np.ndarray:
    """Kierunek „na wprost” panoramy w rzucie z góry (wektor jednostkowy XY)."""
    f = np.asarray(world_from_pano) @ np.array([0, 1.0, 0])
    v = f[:2]
    return v / (np.linalg.norm(v) or 1.0)
