import sys
from pathlib import Path

from PySide6.QtCore import QStandardPaths, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox

from yourlittlestep import __version__
from yourlittlestep import panorama
from yourlittlestep.scheme import register_scheme

IMG_FILTER = "Panoramy 360 (*.jpg *.jpeg)"


def cache_dir() -> Path:
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
    return Path(base or Path.home() / ".yourlittlestep") / "previews"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        from yourlittlestep.viewer_widget import ViewerWidget

        self.setWindowTitle(f"YourLittleStep {__version__}")
        self.resize(1280, 800)
        self.viewer = ViewerWidget(self)
        self.setCentralWidget(self.viewer)
        self.setAcceptDrops(True)

        m = self.menuBar().addMenu("&Plik")
        a = QAction("&Otwórz panoramę…", self, shortcut=QKeySequence.StandardKey.Open)
        a.triggered.connect(self.open_dialog)
        m.addAction(a)
        q = QAction("&Zakończ", self, shortcut=QKeySequence.StandardKey.Quit)
        q.triggered.connect(self.close)
        m.addAction(q)
        self.statusBar().showMessage("Plik → Otwórz panoramę (Ctrl+O) lub przeciągnij JPEG do okna")

    def open_dialog(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Otwórz panoramę", "", IMG_FILTER)
        if fn:
            self.open_panorama(Path(fn))

    def open_panorama(self, path) -> None:
        path = Path(path)
        try:
            info = panorama.inspect(path)
            preview = panorama.make_preview(path, cache_dir())
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Błąd", f"Nie można wczytać {path.name}:\n{e}")
            return
        self.viewer.show_panorama(preview)
        msg = f"{path.name} — {info.width}×{info.height}"
        if info.warnings:
            msg += " — ⚠ " + "; ".join(info.warnings)
        self.statusBar().showMessage(msg)

    def dragEnterEvent(self, e):  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):  # noqa: N802
        for u in e.mimeData().urls():
            p = Path(u.toLocalFile())
            if p.suffix.lower() in (".jpg", ".jpeg"):
                self.open_panorama(p)
                break


def main() -> int:
    register_scheme()
    app = QApplication(sys.argv)
    app.setApplicationName("YourLittleStep")
    win = MainWindow()
    win.show()
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    if files:
        win.open_panorama(Path(files[0]))
    if "--smoke" in sys.argv:  # CI: start i wyjście
        QTimer.singleShot(3000, app.quit)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
