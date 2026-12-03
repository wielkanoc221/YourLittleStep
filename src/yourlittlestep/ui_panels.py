"""Panele boczne: lista scen, właściwości sceny, stos operacji, profil sprzętu."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from yourlittlestep import ops as ops_mod
from yourlittlestep.project import EquipmentProfile, OpEntry, Scene


def scene_label(s: Scene, has_reconstruction: bool = False, duplicate_of_name: str | None = None) -> str:
    t = s.captured_at[11:16] if s.captured_at else "--:--"
    warn = " ⚠" if s.warnings else ""
    if not has_reconstruction:
        pos = ""
    elif not s.pose:
        pos = "\n⚠ brak pozycji"
    elif duplicate_of_name:
        pos = f"\n⧉ duplikat {duplicate_of_name} (poza spacerem)"
    elif s.pose.get("confidence") == "przybliżona":
        pos = "\n≈ pozycja przybliżona"
    else:
        pos = "\n✓ pozycja"
    return f"{s.name}{warn}\n{t} · piętro {s.floor}{pos}"


class SceneList(QListWidget):
    scene_selected = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setIconSize(QSize(160, 80))
        self.setSpacing(2)
        self.setWordWrap(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._thumbs = {}
        self.currentItemChanged.connect(lambda cur, _prev: cur and self.scene_selected.emit(cur.data(Qt.UserRole)))

    has_reconstruction = False
    _thumbs: dict  # id → ścieżka miniatury (przetrwa przebudowę listy)

    dup_names: dict = {}

    def set_scenes(self, scenes: list[Scene], has_reconstruction: bool = False, dup_names: dict | None = None) -> None:
        self.has_reconstruction = has_reconstruction
        self.dup_names = dup_names or {}
        cur = self.current_id()
        self.blockSignals(True)
        self.clear()
        for s in scenes:
            it = QListWidgetItem(scene_label(s, has_reconstruction, self.dup_names.get(s.id)))
            it.setData(Qt.UserRole, s.id)
            if s.id in self._thumbs:
                it.setIcon(QIcon(QPixmap(str(self._thumbs[s.id]))))
            if s.warnings:
                it.setToolTip("\n".join(s.warnings))
            self.addItem(it)
        self.blockSignals(False)
        if cur:
            self.select(cur)

    def item_for(self, scene_id: str) -> QListWidgetItem | None:
        for i in range(self.count()):
            if self.item(i).data(Qt.UserRole) == scene_id:
                return self.item(i)
        return None

    def set_thumbnail(self, scene_id: str, path) -> None:
        self._thumbs[scene_id] = path
        it = self.item_for(scene_id)
        if it:
            it.setIcon(QIcon(QPixmap(str(path))))

    def refresh(self, s: Scene) -> None:
        it = self.item_for(s.id)
        if it:
            it.setText(scene_label(s, self.has_reconstruction, self.dup_names.get(s.id)))

    def current_id(self) -> str | None:
        it = self.currentItem()
        return it.data(Qt.UserRole) if it else None

    def select(self, scene_id: str) -> None:
        it = self.item_for(scene_id)
        if it:
            self.setCurrentItem(it)


class ParamForm(QWidget):
    """Formularz generowany z params_schema operacji."""

    changed = Signal(dict)

    def __init__(self, schema: dict, values: dict, parent=None):
        super().__init__(parent)
        lay = QFormLayout(self)
        self._values = dict(values)
        for key, spec in schema.items():
            if spec["type"] == "float":
                w = QDoubleSpinBox()
                w.setRange(spec["min"], spec["max"])
                w.setSingleStep(spec.get("step", 0.1))
                w.setDecimals(2)
                w.setValue(float(values.get(key, spec["default"])))
                w.valueChanged.connect(lambda v, k=key: self._set(k, v))
            elif spec["type"] == "int":
                w = QSpinBox()
                w.setRange(spec["min"], spec["max"])
                w.setValue(int(values.get(key, spec["default"])))
                w.valueChanged.connect(lambda v, k=key: self._set(k, v))
            else:
                w = QLabel(f"(typ {spec['type']} nieobsługiwany)")
            lay.addRow(spec.get("label", key), w)

    def _set(self, k, v):
        self._values[k] = v
        self.changed.emit(dict(self._values))


class ScenePanel(QWidget):
    """Właściwości sceny + stos operacji. Emituje `edited` po każdej zmianie."""

    edited = Signal(str, bool)  # scene_id, czy zmienia render
    room_renamed = Signal(str, str)  # room_id, nowa nazwa

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene: Scene | None = None
        v = QVBoxLayout(self)

        g = QGroupBox("Scena")
        f = QFormLayout(g)
        self.name = QLineEdit()
        self.name.editingFinished.connect(self._name_changed)
        self.floor = QSpinBox()
        self.floor.setRange(-3, 20)
        self.floor.valueChanged.connect(self._floor_changed)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.room = QLineEdit()
        self.room.setPlaceholderText("np. Salon")
        self.room.editingFinished.connect(self._room_changed)
        self._room_id = None
        f.addRow("Nazwa", self.name)
        f.addRow("Pomieszczenie", self.room)
        f.addRow("Piętro", self.floor)
        f.addRow(self.info)
        v.addWidget(g)

        g2 = QGroupBox("Operacje (niedestrukcyjne)")
        v2 = QVBoxLayout(g2)
        self.op_list = QListWidget()
        self.op_list.setMaximumHeight(120)
        self.op_list.itemChanged.connect(self._op_toggled)
        self.op_list.currentRowChanged.connect(self._show_params)
        v2.addWidget(self.op_list)
        row = QHBoxLayout()
        self.add_btn = QPushButton("+ Dodaj")
        m = QMenu(self.add_btn)
        for op_id, cls in ops_mod.REGISTRY.items():
            m.addAction(cls.label, lambda o=op_id: self.add_op(o))
        self.add_btn.setMenu(m)
        self.del_btn = QPushButton("Usuń")
        self.del_btn.clicked.connect(self.remove_op)
        row.addWidget(self.add_btn)
        row.addWidget(self.del_btn)
        v2.addLayout(row)
        self.params_box = QVBoxLayout()
        v2.addLayout(self.params_box)
        v.addWidget(g2)
        v.addStretch(1)
        self.setEnabled(False)

    def set_room(self, room_id: str | None, name: str = "") -> None:
        self._room_id = room_id
        self.room.setEnabled(room_id is not None)
        self.room.setText(name if room_id else "")

    def _room_changed(self):
        if self._room_id and self.room.text().strip():
            self.room_renamed.emit(self._room_id, self.room.text().strip())

    def set_scene(self, s: Scene | None) -> None:
        self.scene = s
        self.setEnabled(s is not None)
        if not s:
            return
        self.name.setText(s.name)
        self.floor.blockSignals(True)
        self.floor.setValue(s.floor)
        self.floor.blockSignals(False)
        t = s.captured_at.replace("T", " ") if s.captured_at else "brak daty"
        if s.pose:
            x, y, z = s.pose["position"]
            t += f"<br>pozycja: x {x:.2f} m, y {y:.2f} m, wys. {z:.2f} m"
            if s.pose.get("room"):
                t += f"<br>pomieszczenie: {s.pose['room']} · sufit {s.pose.get('ceiling', 0):.2f} m".replace(".", ",")
            if s.pose.get("source"):
                t += f"<br><small>{s.pose.get('confidence', '')}: {s.pose['source']}</small>"
        warn = "<br><b>⚠ " + "<br>⚠ ".join(s.warnings) + "</b>" if s.warnings else ""
        self.info.setText(f"{s.width}×{s.height} · {t}<br><small>{s.file}</small>{warn}")
        self.info.setToolTip(s.file)
        self._fill_ops()

    def _fill_ops(self, select: int = -1):
        self.op_list.blockSignals(True)
        self.op_list.clear()
        for o in self.scene.ops:
            cls = ops_mod.REGISTRY.get(o.op)
            it = QListWidgetItem(cls.label if cls else f"{o.op} (brak wtyczki)")
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if o.enabled else Qt.Unchecked)
            self.op_list.addItem(it)
        self.op_list.blockSignals(False)
        self.op_list.setCurrentRow(select if select >= 0 else self.op_list.count() - 1)
        self._show_params(self.op_list.currentRow())

    def _clear_params(self):
        while self.params_box.count():
            w = self.params_box.takeAt(0).widget()
            if w:
                w.deleteLater()

    def _show_params(self, row: int):
        self._clear_params()
        if not self.scene or not (0 <= row < len(self.scene.ops)):
            return
        o = self.scene.ops[row]
        cls = ops_mod.REGISTRY.get(o.op)
        if cls:
            form = ParamForm(cls.params_schema, {**cls.defaults(), **o.params})
            form.changed.connect(lambda vals, o=o: self._params_changed(o, vals))
            self.params_box.addWidget(form)

    def _params_changed(self, o: OpEntry, vals: dict):
        o.params = vals
        self.edited.emit(self.scene.id, True)

    def add_op(self, op_id: str):
        cls = ops_mod.REGISTRY[op_id]
        self.scene.ops.append(OpEntry(op=op_id, params=cls.defaults()))
        self._fill_ops()
        self.edited.emit(self.scene.id, True)

    def remove_op(self):
        row = self.op_list.currentRow()
        if self.scene and 0 <= row < len(self.scene.ops):
            del self.scene.ops[row]
            self._fill_ops()
            self.edited.emit(self.scene.id, True)

    def _op_toggled(self, it: QListWidgetItem):
        row = self.op_list.row(it)
        self.scene.ops[row].enabled = it.checkState() == Qt.Checked
        self.edited.emit(self.scene.id, True)

    def _name_changed(self):
        if self.scene and self.name.text().strip() and self.name.text() != self.scene.name:
            self.scene.name = self.name.text().strip()
            self.edited.emit(self.scene.id, False)

    def _floor_changed(self, v: int):
        if self.scene and v != self.scene.floor:
            self.scene.floor = v
            self.edited.emit(self.scene.id, False)


class AnnotationsPanel(QWidget):
    """Punkty informacyjne i pomiary: dodawanie (narzędzia viewera), lista, usuwanie, przejście do miejsca."""

    add_point = Signal()
    add_measure = Signal()
    remove = Signal(str)
    activate = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        g = QGroupBox("Adnotacje")
        gv = QVBoxLayout(g)
        row = QHBoxLayout()
        self.btn_point = QPushButton("+ Punkt informacyjny")
        self.btn_point.setToolTip("Kliknij miejsce w panoramie lub dollhouse, potem wpisz opis (Esc — anuluj)")
        self.btn_measure = QPushButton("+ Pomiar")
        self.btn_measure.setToolTip("Kliknij dwa punkty — wymiar w metrach (Esc — anuluj)")
        self.btn_point.clicked.connect(self.add_point.emit)
        self.btn_measure.clicked.connect(self.add_measure.emit)
        row.addWidget(self.btn_point)
        row.addWidget(self.btn_measure)
        gv.addLayout(row)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setVisible(False)
        gv.addWidget(self.hint)
        self.list = QListWidget()
        self.list.setMaximumHeight(140)
        self.list.itemDoubleClicked.connect(lambda it: self.activate.emit(it.data(Qt.UserRole)))
        gv.addWidget(self.list)
        self.btn_del = QPushButton("Usuń zaznaczone")
        self.btn_del.clicked.connect(lambda: self.list.currentItem() and self.remove.emit(self.list.currentItem().data(Qt.UserRole)))
        gv.addWidget(self.btn_del)
        v.addWidget(g)

    def show_hint(self, text: str | None):
        self.hint.setText(f"<i>{text}</i>" if text else "")
        self.hint.setVisible(bool(text))

    def set_items(self, ann: dict):
        self.list.clear()
        for p in ann.get("points", []):
            it = QListWidgetItem(f"ⓘ {p['title']}")
            it.setData(Qt.UserRole, p["id"])
            it.setToolTip(p.get("text") or "")
            self.list.addItem(it)
        for m in ann.get("measures", []):
            it = QListWidgetItem(f"↔ {m['length_m']:.2f} m".replace(".", ","))
            it.setData(Qt.UserRole, m["id"])
            self.list.addItem(it)


class PointDialog(QDialog):
    def __init__(self, parent=None, title: str = "", text: str = ""):
        from PySide6.QtWidgets import QPlainTextEdit

        super().__init__(parent)
        self.setWindowTitle("Punkt informacyjny")
        f = QFormLayout(self)
        self.title = QLineEdit(title)
        self.title.setPlaceholderText("np. Nowe okna (2024)")
        self.text = QPlainTextEdit(text)
        self.text.setPlaceholderText("Opis widoczny po kliknięciu punktu")
        self.text.setFixedHeight(90)
        f.addRow("Tytuł", self.title)
        f.addRow("Opis", self.text)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(lambda: self.title.text().strip() and self.accept())
        bb.rejected.connect(self.reject)
        f.addRow(bb)


class RetouchDialog(QDialog):
    """Retusz całego projektu: statyw (usuń / logo / bez zmian), rozmycie twarzy."""

    MODES = [("inpaint", "Usuń statyw (wypełnij podłogą)"), ("logo", "Logo w miejscu statywu"), ("none", "Bez zmian")]

    def __init__(self, settings: dict, parent=None):
        from PySide6.QtWidgets import QCheckBox, QComboBox, QFileDialog

        super().__init__(parent)
        self.setWindowTitle("Retusz")
        self._logo = settings.get("logo")
        f = QFormLayout(self)
        self.mode = QComboBox()
        for k, label in self.MODES:
            self.mode.addItem(label, k)
        self.mode.setCurrentIndex(max(0, [k for k, _ in self.MODES].index(settings.get("nadir", "inpaint"))))
        self.cap = QDoubleSpinBox()
        self.cap.setRange(5.0, 30.0)
        self.cap.setSuffix(" °")
        self.cap.setValue(float(settings.get("nadir_cap_deg", 14.0)))
        self.logo_btn = QPushButton(Path(self._logo).name if self._logo else "Wybierz logo (PNG)…")
        self.logo_btn.clicked.connect(lambda: self._pick_logo(QFileDialog))
        self.faces = QCheckBox("Rozmywaj twarze (zdjęcia, ludzie)")
        self.faces.setChecked(bool(settings.get("faces", True)))
        f.addRow("Statyw", self.mode)
        f.addRow("Zasięg od nadiru", self.cap)
        f.addRow("Logo", self.logo_btn)
        f.addRow("Prywatność", self.faces)
        note = QLabel("<small>Oryginalne zdjęcia nie są zmieniane — retusz dotyczy podglądu, dollhouse i eksportu.</small>")
        note.setWordWrap(True)
        f.addRow(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _pick_logo(self, QFileDialog):
        fn, _ = QFileDialog.getOpenFileName(self, "Logo do nadiru", "", "Obrazy (*.png *.jpg)")
        if fn:
            self._logo = fn
            self.logo_btn.setText(Path(fn).name)

    def result_settings(self) -> dict:
        return {"nadir": self.mode.currentData(), "nadir_cap_deg": self.cap.value(), "faces": self.faces.isChecked(),
                "logo": self._logo}


class EquipmentDialog(QDialog):
    def __init__(self, eq: EquipmentProfile, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Profil sprzętu")
        f = QFormLayout(self)
        self.name = QLineEdit(eq.name)
        self.height = QDoubleSpinBox()
        self.height.setRange(0.2, 3.0)
        self.height.setDecimals(2)
        self.height.setSingleStep(0.01)
        self.height.setSuffix(" m")
        self.height.setValue(eq.camera_height_m)
        self.nadir = QDoubleSpinBox()
        self.nadir.setRange(0.0, 45.0)
        self.nadir.setSuffix(" °")
        self.nadir.setValue(eq.nadir_cap_deg)
        f.addRow("Nazwa", self.name)
        f.addRow("Wysokość obiektywu nad podłogą", self.height)
        f.addRow("Maska nadiru (statyw)", self.nadir)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def result_profile(self) -> EquipmentProfile:
        return EquipmentProfile(self.name.text().strip() or "Profil", self.height.value(), self.nadir.value())


class DeviceDialog(QDialog):
    """Wybór urządzenia przed przetwarzaniem: karta NVIDIA (wyszarzona, gdy brak) albo procesor."""

    def __init__(self, nvidia: dict, gpu_runtime: bool, last: str = "gpu", parent=None, dense=(False, ""),
                 auto_tier: str = "standard", last_quality: str = "auto", estimates: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle("Przetwarzanie — urządzenie")
        from PySide6.QtWidgets import QButtonGroup, QComboBox, QLabel, QRadioButton, QVBoxLayout

        from yourlittlestep.dense import TIERS

        v = QVBoxLayout(self)
        ok_gpu = bool(nvidia.get("available")) and (gpu_runtime or dense[0])
        gname = nvidia.get("name", "")
        self.gpu = QRadioButton(f"Karta graficzna NVIDIA — {gname}" if gname else "Karta graficzna NVIDIA")
        self.cpu = QRadioButton("Procesor")
        self.gpu.setEnabled(ok_gpu)
        if not ok_gpu:
            self.gpu.setToolTip(nvidia.get("reason") or "Brak obsługi GPU w tej instalacji.")
        grp = QButtonGroup(self)
        grp.addButton(self.gpu)
        grp.addButton(self.cpu)
        (self.gpu if ok_gpu and last == "gpu" else self.cpu).setChecked(True)
        v.addWidget(self.gpu)
        self.quality = QComboBox()
        est = estimates or {}

        def lab(k):
            m = est.get(k)
            return TIERS[k]["label"] + (f" — ok. {m // 60} h {m % 60:02d} min" if m and m >= 60 else f" — ok. {m} min" if m else "")

        self.quality.addItem(f"Automatycznie ({lab(auto_tier)})", "auto")
        for k in TIERS:
            self.quality.addItem(lab(k), k)
        i = self.quality.findData(last_quality)
        self.quality.setCurrentIndex(max(i, 0))
        if not ok_gpu:
            why = QLabel(nvidia.get("reason") or "Brak obsługi GPU (DirectML) w tej instalacji.")
            why.setStyleSheet("color: gray; margin-left: 22px;")
            v.addWidget(why)
        else:
            txt = ("Gęste 3D: meble i przedmioty odtworzone przestrzennie ze zdjęć (CUDA). Dłużej, znacznie lepszy dollhouse."
                   if dense[0] else f"Gęste 3D niedostępne ({dense[1]}) — GPU tylko przyspieszy sieci neuronowe.")
            info = QLabel(txt)
            info.setWordWrap(True)
            info.setStyleSheet("margin-left: 22px;")
            v.addWidget(info)
            if dense[0]:
                from PySide6.QtWidgets import QHBoxLayout

                row = QHBoxLayout()
                row.setContentsMargins(22, 0, 0, 0)
                row.addWidget(QLabel("Jakość gęstego 3D:"))
                row.addWidget(self.quality, 1)
                v.addLayout(row)
                if not est:
                    hint = QLabel("Czas zależy od karty — po pierwszym przetworzeniu pokażę szacunek.")
                    hint.setStyleSheet("color: gray; margin-left: 22px;")
                    v.addWidget(hint)
        self.quality.setEnabled(ok_gpu and dense[0])
        self.gpu.toggled.connect(lambda on: self.quality.setEnabled(on and dense[0]))
        v.addWidget(self.cpu)
        note = QLabel("Procesor: tryb uniwersalny (meble jako bryły z map głębi). Działa na każdym komputerze.")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        v.addWidget(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Przetwórz")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def dense_quality(self) -> str:
        return self.quality.currentData() or "auto"

    def device(self) -> str:
        return "gpu" if self.gpu.isChecked() and self.gpu.isEnabled() else "cpu"
