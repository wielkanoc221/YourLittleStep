import multiprocessing
import os
import sys
import time
from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QToolButton,
)

from yourlittlestep import __version__, panorama
from yourlittlestep.build_info import full_version, info
from yourlittlestep.jobs import JobQueue
from yourlittlestep.project import IMAGE_SUFFIXES, PROJECT_SUFFIX, Project
from yourlittlestep.scheme import register_scheme

IMG_FILTER = "Panoramy 360 (*.jpg *.jpeg)"
PROJ_FILTER = f"Projekt YourLittleStep (*{PROJECT_SUFFIX})"


def cache_root() -> Path:
    if env := os.environ.get("YLS_CACHE_DIR"):
        return Path(env)
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
    return Path(base or Path.home() / ".yourlittlestep")


def cache_dir() -> Path:
    return cache_root() / "previews"


def sfm_work_dir(signature: str) -> Path:
    return cache_root() / "sfm" / signature


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        from yourlittlestep.plan_view import PlanView
        from yourlittlestep.sfm_runner import SfmRunner
        from yourlittlestep.ui_panels import AnnotationsPanel, EquipmentDialog, ScenePanel, SceneList
        from yourlittlestep.viewer_widget import ViewerWidget

        self._EquipmentDialog = EquipmentDialog
        self.resize(1400, 850)
        self.jobs = JobQueue(self)
        from yourlittlestep import devices

        devices.CURRENT["device"] = QSettings("YourLittleStep", "YourLittleStep").value("device", "cpu")
        self.bg_jobs = JobQueue(self, max_threads=1)  # praca „na zapas” (retusz) — nie blokuje bieżącej sceny
        self.jobs.error.connect(lambda e: self.statusBar().showMessage("Błąd zadania: " + e.splitlines()[-1], 8000))
        self.project = Project()
        self.dirty = False

        self.viewer = ViewerWidget(self)
        self.viewer.scene_changed.connect(self._viewer_scene)
        self.viewer.url_needed.connect(self._need_url)
        self.viewer.dh_needed.connect(self._need_dh)
        self.viewer.picked.connect(self._picked)
        self.viewer.measured.connect(self._measured)
        self.setCentralWidget(self.viewer)
        self._syncing = False
        self._sent_urls: dict[str, str] = {}
        self._sent_w: dict[str, int] = {}
        self._dh_sent: set[str] = set()
        self.setAcceptDrops(True)

        self.scene_list = SceneList()
        self.scene_list.scene_selected.connect(self.show_scene)
        d = QDockWidget("Sceny", self)
        d.setObjectName("scenes")
        d.setWidget(self.scene_list)
        d.setMinimumWidth(260)
        self.addDockWidget(Qt.LeftDockWidgetArea, d)

        self.panel = ScenePanel()
        self.panel.edited.connect(self._scene_edited)
        self.panel.room_renamed.connect(self._room_renamed)
        self.ann_panel = AnnotationsPanel()
        self.ann_panel.add_point.connect(self._start_point)
        self.ann_panel.add_measure.connect(self._start_measure)
        self.ann_panel.remove.connect(self._remove_annotation)
        self.ann_panel.activate.connect(self._goto_annotation)
        from PySide6.QtWidgets import QVBoxLayout, QWidget

        props = QWidget()
        pv = QVBoxLayout(props)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.addWidget(self.panel)
        pv.addWidget(self.ann_panel)
        d2 = QDockWidget("Właściwości", self)
        d2.setObjectName("props")
        d2.setWidget(props)
        d2.setMinimumWidth(280)
        self.addDockWidget(Qt.RightDockWidgetArea, d2)

        self.plan = PlanView()
        self.plan.scene_clicked.connect(self.scene_list.select)
        d3 = QDockWidget("Rzut", self)
        d3.setObjectName("plan")
        d3.setWidget(self.plan)
        self.addDockWidget(Qt.RightDockWidgetArea, d3)
        self.splitDockWidget(d2, d3, Qt.Vertical)
        self.resizeDocks([d2, d3], [300, 520], Qt.Vertical)
        self.resizeDocks([d2], [340], Qt.Horizontal)

        self.runner = SfmRunner(self)
        self.runner.progress.connect(self._sfm_progress)
        self.runner.finished.connect(self._sfm_done)
        self.runner.failed.connect(self._sfm_failed)
        self.runner.cancelled.connect(lambda: self._sfm_end("Przetwarzanie anulowane"))
        self._yaw_timer = QTimer(self, interval=150)
        self._yaw_timer.timeout.connect(self._poll_view)
        self._yaw_timer.start()

        self._render_timer = QTimer(self, singleShot=True, interval=250)
        self._render_timer.timeout.connect(self._render_current)

        self.busy = QProgressBar(maximumWidth=120, maximum=0, visible=False)
        self.busy_lbl = QLabel()
        self.statusBar().addPermanentWidget(self.busy_lbl)
        self.statusBar().addPermanentWidget(self.busy)
        self.sfm_lbl = QLabel(visible=False)
        self.sfm_bar = QProgressBar(maximumWidth=220, maximum=1000, visible=False, textVisible=False)
        self.sfm_cancel = QToolButton(text="Anuluj", visible=False)
        self.sfm_cancel.clicked.connect(self.cancel_processing)
        for w in (self.sfm_lbl, self.sfm_bar, self.sfm_cancel):
            self.statusBar().addPermanentWidget(w)
        self.jobs.busy_changed.connect(self._busy)

        self._build_menu()
        self._update_title()
        self.statusBar().showMessage("Plik → Importuj zdjęcia (Ctrl+I) lub przeciągnij JPEG/folder do okna")

    # --- menu ---
    def _act(self, menu, text, slot, shortcut=None):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(shortcut)
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    def _build_menu(self):
        m = self.menuBar().addMenu("&Plik")
        self._act(m, "&Nowy projekt", self.new_project, QKeySequence.StandardKey.New)
        self._act(m, "&Otwórz projekt…", self.open_project_dialog, QKeySequence.StandardKey.Open)
        self._act(m, "&Zapisz", self.save, QKeySequence.StandardKey.Save)
        self._act(m, "Zapisz &jako…", self.save_as, QKeySequence.StandardKey.SaveAs)
        m.addSeparator()
        self._act(m, "&Importuj zdjęcia…", self.import_files_dialog, "Ctrl+I")
        self._act(m, "Importuj &folder…", self.import_folder_dialog, "Ctrl+Shift+I")
        m.addSeparator()
        self._act(m, "Za&kończ", self.close, QKeySequence.StandardKey.Quit)
        p = self.menuBar().addMenu("P&rojekt")
        self._act(p, "Profil &sprzętu…", self.edit_equipment)
        self._act(p, "&Retusz…", self.edit_retouch)
        v = self.menuBar().addMenu("&Widok")
        self._act(v, "&Spacer", lambda: self.viewer.set_mode("pano"), "1")
        self._act(v, "&Dollhouse", lambda: self.viewer.set_mode("dollhouse"), "2")
        r = self.menuBar().addMenu("Prze&twarzanie")
        self.act_process = self._act(r, "&Przetwórz (pozycje zdjęć)", self.start_processing, "F5")
        self.act_cancel = self._act(r, "&Anuluj", self.cancel_processing, "Esc")
        self.act_cancel.setEnabled(False)
        r.addSeparator()
        self._act(r, "Test gęstego 3D: rozdzielczość…", self.start_dense_test)
        h_menu = self.menuBar().addMenu("Pomo&c")
        self._act(h_menu, "&Diagnostyka GPU…", self.show_gpu_diag)
        self._act(h_menu, "&O programie", self.show_about)

    def start_dense_test(self):
        """Diagnostyka: 1 pokój, 4 widoki, patch match w 1024 i 2048 px → pokrycie mebli punktami."""
        import threading

        from yourlittlestep import dense

        ok, why = dense.available()
        if not ok:
            QMessageBox.information(self, "Test gęstego 3D", f"Niedostępny: {why}")
            return
        if not self.project.layout or getattr(self, "_dense_test", None):
            QMessageBox.information(self, "Test gęstego 3D", "Najpierw przetwórz projekt (F5)." if not self.project.layout
                                    else "Test już trwa.")
            return
        if QMessageBox.question(self, "Test gęstego 3D",
                                "Porównam, ile punktów na meblach daje MVS przy 1024 i 2048 px (1 pokój, 4 widoki).\n"
                                "Na słabszej karcie może to potrwać ok. 1–2 h. Program można w tym czasie używać.\n\nZacząć?") \
                != QMessageBox.Yes:
            return
        poses = {s.id: s.pose for s in self.project.scenes if s.pose}
        paths = dict(self.project.sfm_inputs())
        dups = (self.project.tour or {}).get("duplicates") or {}
        work = cache_root() / "dense_test" / time.strftime("%Y%m%d_%H%M%S")
        work.mkdir(parents=True, exist_ok=True)
        state = self._dense_test = {"msg": "Test gęstego 3D: start", "res": None, "err": None, "work": work}

        def run():
            try:
                state["res"] = dense.resolution_test(work, poses, self.project.layout, dups, paths,
                                                     self.project.equipment.nadir_cap_deg,
                                                     lambda f, m="": state.update(msg=f"Test gęstego 3D · {f * 100:.0f}% · {m}"))
            except Exception as e:  # noqa: BLE001
                state["err"] = str(e)

        threading.Thread(target=run, daemon=True).start()
        self._dense_timer = QTimer(self)
        self._dense_timer.timeout.connect(self._dense_test_tick)
        self._dense_timer.start(1000)

    def _dense_test_tick(self):
        st = self._dense_test
        if st["res"] is None and st["err"] is None:
            self.statusBar().showMessage(st["msg"])
            return
        self._dense_timer.stop()
        self._dense_test = None
        self.statusBar().clearMessage()
        if st["err"]:
            QMessageBox.warning(self, "Test gęstego 3D", f"Nie powiódł się: {st['err'][:600]}")
            return
        r = st["res"]
        rows = [f"{n} px: na meblach {v['furniture'] * 100:.1f}% pikseli, ogółem {v['all'] * 100:.1f}%, czas {v['seconds'] // 60} min"
                for n, v in r["sizes"].items()]
        a, b = (r["sizes"].get(k, {}).get("furniture", 0) for k in ("1024", "2048"))
        verdict = (f"2048 px daje {b / a:.1f}× więcej punktów na meblach." if a > 0 else "")
        box = QMessageBox(QMessageBox.Information, "Test gęstego 3D — wynik",
                          "\n".join(rows) + ("\n\n" + verdict if verdict else ""), parent=self)
        import json

        box.setDetailedText(json.dumps(r, ensure_ascii=False, indent=1) + f"\n\nFolder: {st['work']}")
        box.exec()

    def show_gpu_diag(self):
        import json

        from yourlittlestep import devices

        d = devices.diagnose()
        nv = d["nvidia"]
        lines = [f"Karta NVIDIA: {nv.get('name', '—')} (sterownik {nv.get('driver', '—')}, {nv.get('memory_mb', 0)} MB)"
                 if nv["available"] else f"Karta NVIDIA: brak — {nv['reason']}",
                 f"Sieci neuronowe na GPU (DirectML): {'tak' if 'DmlExecutionProvider' in d['onnxruntime'].get('providers', []) else 'nie'}"
                 f" · próba: {d.get('probe_session', '—')}",
                 f"Gęste 3D (COLMAP CUDA): {'tak' if d['dense_available'] else 'nie — ' + d['dense_reason']}"]
        box = QMessageBox(QMessageBox.Information, "Diagnostyka GPU", "\n".join(lines), parent=self)
        box.setDetailedText(json.dumps(d, ensure_ascii=False, indent=1))
        box.exec()

    def show_about(self):
        i = info()
        QMessageBox.about(self, "O programie",
            f"<h3>YourLittleStep {i['version']}</h3>"
            f"<p>Build: {i['build']}<br>Commit: {i['commit'] or '—'}<br>Data buildu: {i['date'] or '—'}</p>"
            "<p>Spacery 360, automatyczny rzut, dollhouse i meble 3D z panoram.</p>"
            "<p><small>Modele: HorizonNet (kod MIT, wagi ZInD — użycie niekomercyjne), "
            "Depth Anything V2 Small (Apache-2.0). COLMAP (BSD), Qt/PySide6 (LGPL), Three.js (MIT).</small></p>")

    # --- stan ---
    def _update_title(self):
        name = self.project.path.name if self.project.path else "bez nazwy"
        self.setWindowTitle(f"{'*' if self.dirty else ''}{name} — YourLittleStep {full_version()}")

    def set_dirty(self, v=True):
        self.dirty = v
        self._update_title()

    def _busy(self, n: int):
        self.busy.setVisible(n > 0)
        self.busy_lbl.setText(f"Zadania w tle: {n}" if n else "")

    def confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        r = QMessageBox.question(
            self, "Niezapisane zmiany", "Zapisać zmiany w projekcie?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
        )
        if r == QMessageBox.Save:
            return self.save()
        return r == QMessageBox.Discard

    def closeEvent(self, e):  # noqa: N802
        if self.confirm_discard():
            if self.runner.running:
                self.runner.cancel()
            e.accept()
        else:
            e.ignore()

    # --- projekt ---
    def _refresh_list(self):
        names = {s.id: s.name for s in self.project.scenes}
        dups = {d: names.get(r, r) for d, r in ((self.project.tour or {}).get("duplicates") or {}).items()}
        self.scene_list.set_scenes(self.project.scenes, self.project.reconstruction is not None, dups)

    def _push_tour(self):
        self._sent_urls.clear()
        self._sent_w.clear()
        self.ann_panel.set_items(self.project.annotations)
        self.viewer.set_tour(self.project.viewer_tour())
        self.viewer.set_furniture(self.project.furniture)
        self.plan.set_edges((self.project.tour or {}).get("edges"))
        self.plan.set_layout(self.project.layout, {r["id"]: self.project.room_name(r["id"]) for r in (self.project.layout or {}).get("rooms", [])})

    def set_project(self, p: Project):
        self.project = p
        self._refresh_list()
        self._push_tour()
        self._refresh_plan()
        self.panel.set_scene(None)
        self.set_dirty(False)
        self._thumbnails(p.scenes)
        if p.scenes:
            self.scene_list.select(p.scenes[0].id)

    def new_project(self):
        if self.confirm_discard():
            self.set_project(Project())

    def open_project_dialog(self):
        if not self.confirm_discard():
            return
        fn, _ = QFileDialog.getOpenFileName(self, "Otwórz projekt", "", PROJ_FILTER)
        if fn:
            self.open_project(Path(fn))

    def open_project(self, path: Path):
        try:
            p = Project.load(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Błąd", f"Nie można otworzyć projektu:\n{e}")
            return
        missing = [s.name for s in p.scenes if not p.abs_file(s).exists()]
        self.set_project(p)
        if missing:
            QMessageBox.warning(self, "Brakujące pliki", "Nie znaleziono zdjęć:\n" + "\n".join(missing[:20]))

    def save(self) -> bool:
        if not self.project.path:
            return self.save_as()
        self.project.save()
        self.set_dirty(False)
        self.statusBar().showMessage(f"Zapisano {self.project.path}", 4000)
        return True

    def save_as(self) -> bool:
        fn, _ = QFileDialog.getSaveFileName(self, "Zapisz projekt", f"{self.project.name}{PROJECT_SUFFIX}", PROJ_FILTER)
        if not fn:
            return False
        path = Path(fn)
        if path.suffix != PROJECT_SUFFIX:
            path = path.with_suffix(PROJECT_SUFFIX)
        self.project.name = path.stem
        self.project.save(path)
        self.set_dirty(False)
        return True

    def edit_equipment(self):
        dlg = self._EquipmentDialog(self.project.equipment, self)
        if dlg.exec():
            old = self.project.equipment.camera_height_m
            self.project.equipment = dlg.result_profile()
            self.set_dirty()
            if self.project.reconstruction and abs(old - self.project.equipment.camera_height_m) > 1e-6:
                self.statusBar().showMessage("Zmieniono wysokość kamery: Przetwarzanie → Przetwórz (F5) przeliczy skalę w kilka sekund", 10000)

    def edit_retouch(self):
        from yourlittlestep.ui_panels import RetouchDialog

        dlg = RetouchDialog(self.project.retouch, self)
        if dlg.exec():
            self.project.retouch = dlg.result_settings()
            self.set_dirty()
            # nowe podglądy (panorama + tekstury dollhouse) z nowym retuszem
            self._sent_urls.clear()
            self._sent_w.clear()
            self._render_current()
            for sid in list(self._dh_sent):
                self._need_dh(sid)
            self._warm_retouch()

    def _warm_retouch(self):
        """Retusz liczony raz na zdjęcie (łatka statywu, twarze) — rozgrzewamy cache w tle."""
        from yourlittlestep import retouch as R

        rt = {**R.DEFAULTS, **(self.project.retouch or {})}
        for s in self.project.scenes:
            src = self.project.abs_file(s)
            if not src.exists():
                continue
            if rt["nadir"] == "inpaint":
                self.bg_jobs.submit(R.nadir_patch, (src, cache_dir() / "retouch", float(rt["nadir_cap_deg"])))
            if rt["faces"]:
                self.bg_jobs.submit(R.detect_faces, (src, cache_dir() / "retouch"))

    # --- import ---
    def import_files_dialog(self):
        fns, _ = QFileDialog.getOpenFileNames(self, "Importuj zdjęcia 360", "", IMG_FILTER)
        if fns:
            self.import_paths([Path(f) for f in fns])

    def import_folder_dialog(self):
        d = QFileDialog.getExistingDirectory(self, "Importuj folder ze zdjęciami 360")
        if d:
            self.import_paths([Path(d)])

    def import_paths(self, paths: list[Path]):
        files = []
        for p in paths:
            if p.is_dir():
                files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
            elif p.suffix.lower() in IMAGE_SUFFIXES:
                files.append(p)
        new = self.project.add_images(files)
        if not new:
            self.statusBar().showMessage("Brak nowych zdjęć do importu", 4000)
            return
        self._refresh_list()
        self._push_tour()
        self._thumbnails(new)
        self.set_dirty()
        warn = sum(1 for s in new if s.warnings)
        self.statusBar().showMessage(f"Zaimportowano {len(new)} zdjęć" + (f", {warn} z ostrzeżeniami" if warn else ""), 6000)
        if not self.scene_list.current_id():
            self.scene_list.select(new[0].id)

    def _thumbnails(self, scenes):
        for s in scenes:
            src = self.project.abs_file(s)
            if src.exists():
                self.jobs.submit(panorama.make_thumbnail, (src, cache_dir()),
                                 lambda path, sid=s.id: self.scene_list.set_thumbnail(sid, path))

    # --- scena / viewer ---
    def show_scene(self, scene_id: str):
        s = self.project.scene(scene_id)
        self.panel.set_scene(s)
        rid = (s.pose or {}).get("room")
        self.panel.set_room(rid, self.project.room_name(rid) if rid else "")
        self.plan.set_selected(scene_id)
        if not self._syncing:
            self.viewer.show_scene(scene_id)
        self._render_current()

    # --- adnotacje ---
    def _push_annotations(self):
        ann = self.project.annotations
        self.viewer.set_annotations({"points": ann.get("points", []), "measures": ann.get("measures", [])})
        self.ann_panel.set_items(ann)

    def _room_renamed(self, room_id: str, name: str):
        self.project.set_room_name(room_id, name)
        self.set_dirty()
        self.viewer.set_tour(self.project.viewer_tour())
        self._refresh_plan()

    def _start_point(self):
        self.ann_panel.show_hint("Kliknij miejsce w widoku, w którym ma stać punkt (Esc — anuluj).")
        self.viewer.setFocus()
        self.viewer.set_tool("pick")

    def _start_measure(self):
        self.ann_panel.show_hint("Kliknij pierwszy, potem drugi punkt pomiaru (Esc — anuluj).")
        self.viewer.setFocus()
        self.viewer.set_tool("measure")

    def _picked(self, e: dict):
        from yourlittlestep.ui_panels import PointDialog

        self.ann_panel.show_hint(None)
        dlg = PointDialog(self)
        if dlg.exec():
            self.project.add_point(e["p"], dlg.title.text(), dlg.text.toPlainText(), e.get("scene"))
            self.set_dirty()
            self._push_annotations()

    def _measured(self, e: dict):
        self.ann_panel.show_hint(None)
        m = self.project.add_measure(e["a"], e["b"])
        self.set_dirty()
        self._push_annotations()
        self.statusBar().showMessage(f"Pomiar: {m['length_m']:.2f} m".replace(".", ","), 6000)

    def _remove_annotation(self, ann_id: str):
        if self.project.remove_annotation(ann_id):
            self.set_dirty()
            self._push_annotations()

    def _goto_annotation(self, ann_id: str):
        p = next((x for x in self.project.annotations.get("points", []) if x["id"] == ann_id), None)
        if p and p.get("scene"):
            self.scene_list.select(p["scene"])

    def _viewer_scene(self, scene_id: str):
        """Przejście hotspotem w viewerze → synchronizacja listy, panelu i rzutu."""
        if scene_id not in {s.id for s in self.project.scenes} or scene_id == self.scene_list.current_id():
            return
        self._syncing = True
        try:
            self.scene_list.select(scene_id)
        finally:
            self._syncing = False

    def _need_url(self, scene_id: str):
        """Viewer prosi o panoramę (np. sąsiad do wczytania wstępnego) → szybki podgląd 4096."""
        if scene_id in self._sent_urls:
            self.viewer.set_scene_url(scene_id, self._sent_urls[scene_id])
            return
        self._render(scene_id, 4096, key=f"pv4:{scene_id}")

    def _need_dh(self, scene_id: str):
        """Tekstura dollhouse: podgląd 2048 (z operacjami sceny)."""
        try:
            s = self.project.scene(scene_id)
        except StopIteration:
            return
        src = self.project.abs_file(s)
        if src.exists():
            ops = [type(o)(**vars(o)) for o in s.ops]
            self._dh_sent.add(scene_id)
            self.jobs.submit(panorama.make_preview, (src, cache_dir(), 2048, ops, dict(self.project.retouch)),
                             lambda path, sid=scene_id: self.viewer.set_scene_dh_url(sid, path), key=f"dh:{scene_id}")

    def _render(self, scene_id: str, width: int, key: str):
        try:
            s = self.project.scene(scene_id)
        except StopIteration:
            return
        src = self.project.abs_file(s)
        if not src.exists():
            return
        ops = [type(o)(**vars(o)) for o in s.ops]

        def done(path, sid=scene_id, w=width):
            # nie cofamy jakości: 4096 nie zastępuje już wysłanego 8192
            if w < self._sent_w.get(sid, 0):
                return
            self._sent_urls[sid] = str(path)
            self._sent_w[sid] = w
            self.viewer.set_scene_url(sid, path)

        self.jobs.submit(panorama.make_preview, (src, cache_dir(), width, ops, dict(self.project.retouch)), done, key=key)

    def _poll_view(self):
        if self.plan.isVisible() and self.plan.selected:
            self.viewer.run_js("window.ylsViewer && window.ylsViewer.getView()",
                               lambda v: self.plan.set_view_yaw(v["yaw"]) if v else None)

    # --- przetwarzanie (SfM) ---
    def start_processing(self):
        from yourlittlestep.sfm import SfmParams, signature

        if self.runner.running:
            return
        scenes = self.project.sfm_inputs()
        if len(scenes) < 2:
            QMessageBox.information(self, "Przetwarzanie", "Potrzebne są co najmniej 2 zdjęcia.")
            return
        device = self.ask_device()
        if device is None:
            return
        eq = self.project.equipment
        params = SfmParams(nadir_cap_deg=eq.nadir_cap_deg, camera_height_m=eq.camera_height_m, device=device,
                           dense_quality=getattr(self, "_dense_quality", "auto"))
        self._sfm_started = time.time()
        self.runner.start(scenes, sfm_work_dir(signature(scenes, params)), params)
        self.act_process.setEnabled(False)
        self.act_cancel.setEnabled(True)
        for w in (self.sfm_lbl, self.sfm_bar, self.sfm_cancel):
            w.setVisible(True)

    def ask_device(self) -> str | None:
        """Okno wyboru GPU / CPU; zapamiętuje wybór (także dla retuszu w aplikacji)."""
        from yourlittlestep import devices
        from yourlittlestep.ui_panels import DeviceDialog

        st = QSettings("YourLittleStep", "YourLittleStep")
        from yourlittlestep import dense

        nv = devices.detect_nvidia()
        rate = float(st.value("dense_rate_s", 0) or 0)
        n_sc = len(self.project.sfm_inputs())
        n_rooms = len((self.project.layout or {}).get("rooms", [])) or max(1, round(n_sc / 6))
        est = {k: dense.estimate_minutes(k, n_sc, n_rooms, rate) for k in dense.TIERS} if rate else None
        dlg = DeviceDialog(nv, devices.gpu_runtime_available(), st.value("device", "gpu"), self,
                           dense=dense.available(), auto_tier=dense.auto_tier(nv),
                           last_quality=st.value("dense_quality", "auto"), estimates=est)
        self._device_dialog = dlg  # dla testów
        if dlg.exec() != DeviceDialog.Accepted:
            return None
        dev = dlg.device()
        st.setValue("device", dev)
        st.setValue("dense_quality", dlg.dense_quality())
        self._dense_quality = dlg.dense_quality()
        devices.CURRENT["device"] = dev
        return dev

    def cancel_processing(self):
        if self.runner.running:
            self.runner.cancel()

    def _sfm_progress(self, frac: float, msg: str):
        self.sfm_bar.setValue(int(frac * 1000))
        el = int(time.time() - self._sfm_started)
        self.sfm_lbl.setText(f"{msg} · {frac*100:.0f}% · {el // 60}:{el % 60:02d}")

    def _sfm_end(self, msg: str):
        for w in (self.sfm_lbl, self.sfm_bar, self.sfm_cancel):
            w.setVisible(False)
        self.act_process.setEnabled(True)
        self.act_cancel.setEnabled(False)
        self.statusBar().showMessage(msg, 10000)

    def _sfm_done(self, result: dict):
        if result.get("stats", {}).get("dense_rate_s"):  # tempo karty → szacunek czasu następnym razem
            QSettings("YourLittleStep", "YourLittleStep").setValue("dense_rate_s", result["stats"]["dense_rate_s"])
        self.project.apply_reconstruction(result)
        self.set_dirty()
        self._refresh_list()
        self._push_tour()
        self._refresh_plan()
        cur = self.scene_list.current_id()
        if cur:
            self.viewer.show_scene(cur)
            self._render_current()
        self._warm_retouch()
        st = result["stats"]
        rooms = f" · rzut: {st['rooms']} pomieszczeń, {st['area_m2']:.1f} m²".replace(".", ",") if st.get("rooms") else ""
        self._sfm_end(f"Pozycje: {st['registered']}/{st['total']} zdjęć w {st['duration_s']:.0f} s · "
                      f"spacer: {st.get('tour_links', 0)} przejść, {st.get('tour_duplicates', 0)} duplikatów pominiętych{rooms}"
                      f" · {st.get('device', 'CPU')}" + (f" · gęste 3D: {st['dense_rooms']} pokoje ({st.get('dense_tier', '')})" if st.get("dense_rooms") else ""))
        if result["warnings"]:
            names = [self.project.scene(i).name for i in result["missing"]]
            extra = ("\n\nBez pozycji: " + ", ".join(names)) if names else ""
            QMessageBox.warning(self, "Przetwarzanie zakończone z uwagami", "\n".join(result["warnings"]) + extra)

    def _sfm_failed(self, err: str):
        self._sfm_end("Przetwarzanie nie powiodło się")
        QMessageBox.critical(self, "Przetwarzanie nie powiodło się", err.split("\n\n")[0][:600])

    def _refresh_plan(self):
        import numpy as np

        pts = None
        rec = self.project.reconstruction
        if rec and rec.get("points_file") and Path(rec["points_file"]).exists():
            pts = np.load(rec["points_file"])["xyz"]
        self.plan.set_data(self.project.scenes, pts)
        if self.project.layout:
            self.plan.set_layout(self.project.layout, {r["id"]: self.project.room_name(r["id"]) for r in self.project.layout.get("rooms", [])})
        self.plan.set_selected(self.scene_list.current_id())

    def _scene_edited(self, scene_id: str, affects_render: bool):
        self.set_dirty()
        self.scene_list.refresh(self.project.scene(scene_id))
        if not affects_render:  # zmiana nazwy → etykiety hotspotów
            self.viewer.set_tour(self.project.viewer_tour())
        if affects_render:
            self._render_timer.start()

    def _render_current(self):
        """Bieżąca scena: najpierw 4096 (szybko), potem pełne 8192 (ostrość przy zoomie)."""
        sid = self.scene_list.current_id()
        if not sid:
            return
        s = self.project.scene(sid)
        if not self.project.abs_file(s).exists():
            self.statusBar().showMessage(f"Brak pliku: {self.project.abs_file(s)}", 6000)
            return
        self._sent_urls.pop(sid, None)  # zmiana operacji → nowe podglądy
        self._sent_w.pop(sid, None)
        self._render(sid, 4096, key="pv4:current")
        self._render(sid, panorama.PREVIEW_MAX_W, key="pv8:current")

    # --- drag & drop ---
    def dragEnterEvent(self, e):  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):  # noqa: N802
        paths = [Path(u.toLocalFile()) for u in e.mimeData().urls()]
        proj = [p for p in paths if p.suffix == PROJECT_SUFFIX]
        if proj:
            if self.confirm_discard():
                self.open_project(proj[0])
        else:
            self.import_paths(paths)


def main() -> int:
    multiprocessing.freeze_support()  # proces SfM w zamrożonym .exe
    if "--sfm-cli" in sys.argv:  # tryb wsadowy (CI/test .exe): --sfm-cli <folder> <out.json> [--height H]
        from yourlittlestep.sfm import cli

        i = sys.argv.index("--sfm-cli")
        return cli(sys.argv[i + 1:])
    if "--diag" in sys.argv:  # stan GPU do pliku JSON (CI / wsparcie)
        import json

        from yourlittlestep import devices

        i = sys.argv.index("--diag")
        Path(sys.argv[i + 1]).write_text(json.dumps(devices.diagnose(), ensure_ascii=False, indent=1), encoding="utf-8")
        return 0
    register_scheme()
    app = QApplication(sys.argv)
    app.setApplicationName("YourLittleStep")
    win = MainWindow()
    win.show()
    args = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    if args and args[0].suffix == PROJECT_SUFFIX:
        win.open_project(args[0])
    elif args:
        win.import_paths(args)
    if "--smoke" in sys.argv:  # CI: start i wyjście
        win.dirty = False
        QTimer.singleShot(3000, app.quit)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
