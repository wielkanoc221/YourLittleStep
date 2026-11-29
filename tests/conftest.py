import os

import sys

if sys.platform != "win32":
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --ignore-gpu-blocklist --enable-unsafe-swiftshader")

import pytest
from PIL import Image, ImageDraw


def make_test_pano(path, w=2048, h=1024):
    """Siatka 30° + kolorowe ćwiartki: łatwo ocenić orientację."""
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
    im.save(path, "JPEG", quality=90)
    return path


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
