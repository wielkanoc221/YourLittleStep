import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from yourlittlestep.app import create_window


def test_window_title():
    app = QApplication.instance() or QApplication([])
    win = create_window()
    assert win.windowTitle().startswith("YourLittleStep")
