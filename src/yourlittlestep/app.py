import sys

from PySide6.QtWidgets import QApplication, QLabel, QMainWindow

from yourlittlestep import __version__


def create_window() -> QMainWindow:
    win = QMainWindow()
    win.setWindowTitle(f"YourLittleStep {__version__}")
    win.setCentralWidget(QLabel("YourLittleStep — krok 0"))
    win.resize(1280, 800)
    return win


def main() -> int:
    app = QApplication(sys.argv)
    win = create_window()
    win.show()
    if "--smoke" in sys.argv:  # CI: start i natychmiastowe wyjście
        from PySide6.QtCore import QTimer
        QTimer.singleShot(500, app.quit)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
