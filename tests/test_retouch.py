"""Retusz: geometria nadiru (ścianka w dół ↔ equirect), wklejanie łatki, rozmycie twarzy, ustawienia w projekcie."""
import numpy as np
from PIL import Image

from yourlittlestep import retouch as R


def floor_pano(w=1024):
    """Panorama z teksturą podłogi (paski) i czarnym „statywem” w nadirze."""
    h = w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = (120 + 60 * np.sin(xx / 9)).astype(np.uint8)
    img[..., 1] = 140
    img[..., 2] = (100 + 50 * np.cos(yy / 7)).astype(np.uint8)
    clean = img.copy()
    img[int(h * (1 - 8 / 180)):] = 0  # plama po statywie: 8° od nadiru
    return clean, img


def test_down_face_roundtrip_replaces_tripod_area():
    clean, dirty = floor_pano()
    cap = 12.0
    fov = R._down_fov(cap)
    patch = R.down_face(clean, fov)  # „idealny” inpainting = widok czystej panoramy
    out = R.paste_down(dirty, patch, fov, cap)
    h = out.shape[0]
    band = slice(int(h * (1 - 7 / 180)), h - 2)  # wewnątrz dawnej plamy
    assert out[band].mean() > 60  # plama zniknęła
    err = np.abs(out[band].astype(int) - clean[band].astype(int)).mean()
    assert err < 20, err  # zgodność geometrii łatki z equirect
    assert np.array_equal(out[: int(h * 0.7)], dirty[: int(h * 0.7)])  # reszta panoramy nietknięta


def test_blur_faces_only_inside_region():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (512, 1024, 3), dtype=np.uint8)
    face = {"yaw": 0.0, "pitch": 0.0, "r": 4.0}
    out = R.blur_faces(img, [face])
    c = (256, 512)
    win = (slice(c[0] - 4, c[0] + 4), slice(c[1] - 4, c[1] + 4))
    assert out[win].std() < 0.5 * img[win].std()  # środek twarzy rozmyty
    assert np.array_equal(out[:100], img[:100])  # z dala bez zmian


def test_apply_none_is_identity(tmp_path):
    img = Image.new("RGB", (256, 128), (10, 20, 30))
    assert R.apply(img, tmp_path / "x.jpg", tmp_path, None) is img


def test_project_retouch_defaults_and_migration(tmp_path):
    from yourlittlestep.project import Project, migrate

    p = Project()
    assert p.retouch["nadir"] == "inpaint" and p.retouch["faces"] is True
    d = migrate({"schema_version": 5, "name": "x", "equipment": {"name": "p", "camera_height_m": 1.3, "nadir_cap_deg": 12},
                 "scenes": []})
    assert d["retouch"]["nadir"] == "inpaint"
    p.retouch = {"nadir": "logo", "nadir_cap_deg": 15.0, "faces": False, "logo": None}
    p.save(tmp_path / "r.ylsproj")
    assert Project.load(tmp_path / "r.ylsproj").retouch["nadir"] == "logo"
