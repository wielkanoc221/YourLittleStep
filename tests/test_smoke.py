from yourlittlestep.app import MainWindow


def test_window_title(qapp):
    win = MainWindow()
    assert win.windowTitle().startswith("YourLittleStep")
