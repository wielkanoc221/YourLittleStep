import time

from PySide6.QtCore import QCoreApplication

from yourlittlestep.app import MainWindow
from yourlittlestep.project import Project


def pump(cond, timeout=10):
    t = time.time()
    while not cond() and time.time() - t < timeout:
        QCoreApplication.processEvents()
        time.sleep(0.01)


def test_window_title(qapp):
    from yourlittlestep import __version__

    win = MainWindow()
    assert "YourLittleStep" in win.windowTitle() and __version__ in win.windowTitle()


def test_menu_has_single_help_after_processing_end(qapp):
    """Regresja: koniec przetwarzania nie może dokładać kolejnego menu Pomoc."""
    win = MainWindow()
    win._sfm_end("x")
    win._sfm_end("y")
    titles = [a.text() for a in win.menuBar().actions()]
    assert titles.count("Pomo&c") == 1, titles


def test_import_folder_edit_save_reopen(qapp, pano_folder, tmp_path):
    win = MainWindow()
    win.import_paths([pano_folder])
    assert win.scene_list.count() == 4 and win.dirty
    pump(lambda: win.jobs.active == 0)
    assert not win.scene_list.item(0).icon().isNull()  # miniatura z wątku tła
    win.scene_list.select(win.project.scenes[1].id)
    win.panel.add_op("exposure")
    win.panel.floor.setValue(2)
    path = tmp_path / "x.ylsproj"
    win.project.save(path)
    win.set_dirty(False)
    q = Project.load(path)
    assert q.scenes[1].floor == 2 and q.scenes[1].ops[0].op == "exposure"
    # miniatury przetrwają przebudowę listy (np. po przetworzeniu)
    win.scene_list.set_scenes(win.project.scenes, True)
    assert not win.scene_list.item(0).icon().isNull() and "pozycji" in win.scene_list.item(0).text()
    win2 = MainWindow()
    win2.open_project(path)
    assert win2.scene_list.count() == 4 and not win2.dirty
    pump(lambda: win.jobs.active == 0 and win2.jobs.active == 0)
