import os

import sys

if sys.platform != "win32":
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --ignore-gpu-blocklist --enable-unsafe-swiftshader")

import tempfile

os.environ.setdefault("YLS_CACHE_DIR", tempfile.mkdtemp(prefix="yls-test-cache-"))

import pytest
from PIL import Image, ImageDraw


def make_test_pano(path, w=2048, h=1024, taken=None):
    """Siatka 30° + kolorowe ćwiartki: łatwo ocenić orientację. taken: 'YYYY:MM:DD HH:MM:SS'."""
    im = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(im)
    cols = [(200, 60, 60), (60, 160, 60), (60, 90, 200), (200, 180, 50)]
    for i, c in enumerate(cols):
        d.rectangle([i * w // 4, 0, (i + 1) * w // 4, h], fill=c)
    for k in range(13):
        x = k * w // 12
        d.line([x, 0, x, h], fill=(255, 255, 255), width=3)
    for k in range(7):
        y = k * h // 6
        d.line([0, y, w, y], fill=(255, 255, 255), width=3)
    exif = Image.Exif()
    if taken:
        from PIL import ExifTags

        exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = taken
    im.save(path, "JPEG", quality=90, exif=exif)
    return path


@pytest.fixture
def pano_folder(tmp_path):
    """3 panoramy z datami w odwrotnej kolejności nazw + 1 plik nie-2:1."""
    d = tmp_path / "shots"
    d.mkdir()
    make_test_pano(d / "c.jpg", 256, 128, "2026:11:28 14:10:00")
    make_test_pano(d / "b.jpg", 256, 128, "2026:11:28 14:20:00")
    make_test_pano(d / "a.jpg", 256, 128, "2026:11:28 14:30:00")
    Image.new("RGB", (100, 100)).save(d / "square.jpg")
    (d / "notes.txt").write_text("x")
    return d


@pytest.fixture(scope="session")
def test_pano(tmp_path_factory):
    return make_test_pano(tmp_path_factory.mktemp("data") / "pano.jpg")


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    from yourlittlestep.scheme import register_scheme

    if QApplication.instance() is None:
        register_scheme()
    return QApplication.instance() or QApplication([])


def pump_until(cond, timeout_s=20.0):
    """Przetwarza zdarzenia Qt aż do spełnienia warunku (limit w czasie rzeczywistym)."""
    import time

    from PySide6.QtCore import QCoreApplication

    t = time.time()
    while time.time() - t < timeout_s:
        QCoreApplication.processEvents()
        r = cond()
        if r:
            return r
        time.sleep(0.01)
    return None


def js(view, expr: str, timeout_s=10.0):
    """Wynik wyrażenia JS (JSON) z ViewerWidget; czeka na gotowość strony."""
    import json as _json

    box = {}
    view.run_js(f"JSON.stringify({expr})", lambda v: box.update(v=v))
    pump_until(lambda: "v" in box, timeout_s)
    return _json.loads(box["v"]) if box.get("v") else None
