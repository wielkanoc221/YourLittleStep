"""QWebEngineView z viewerem Three.js. Zdarzenia z JS: console.log("YLS:{json}")."""
import json

from PySide6.QtCore import QUrl, Signal
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
from PySide6.QtWebEngineWidgets import QWebEngineView

from yourlittlestep.scheme import SCHEME, SchemeHandler


class _Page(QWebEnginePage):
    event = Signal(dict)

    def javaScriptConsoleMessage(self, level, message, line, source):  # noqa: N802
        if message.startswith("YLS:"):
            try:
                self.event.emit(json.loads(message[4:]))
            except ValueError:
                pass


class ViewerWidget(QWebEngineView):
    ready = Signal()
    scene_changed = Signal(str)  # użytkownik przeszedł hotspotem
    url_needed = Signal(str)  # viewer potrzebuje panoramy sceny
    dh_needed = Signal(str)  # dollhouse potrzebuje tekstury sceny (niska rozdzielczość)
    mode_changed = Signal(str)  # "pano" | "dollhouse"
    picked = Signal(dict)  # {"p": [x,y,z], "scene"} — narzędzie „wskaż punkt”
    measured = Signal(dict)  # {"a": [...], "b": [...], "scene"} — narzędzie „pomiar”

    def __init__(self, parent=None):
        super().__init__(parent)
        profile = QWebEngineProfile.defaultProfile()
        self.handler = profile.urlSchemeHandler(SCHEME) or SchemeHandler(profile)
        if profile.urlSchemeHandler(SCHEME) is None:
            profile.installUrlSchemeHandler(SCHEME, self.handler)
        self.setPage(_Page(profile, self))
        self.page().event.connect(self._on_event)
        self._ready = False
        self._pending: list[str] = []
        self.loadFinished.connect(self._on_loaded)
        self.load(QUrl("yls://viewer/index.html"))

    def _on_event(self, e: dict):
        if e.get("type") == "scene":
            self.scene_changed.emit(e["id"])
        elif e.get("type") == "need":
            self.url_needed.emit(e["id"])
        elif e.get("type") == "need_dh":
            self.dh_needed.emit(e["id"])
        elif e.get("type") == "mode":
            self.mode_changed.emit(e["mode"])
        elif e.get("type") == "pick":
            self.picked.emit(e)
        elif e.get("type") == "measure":
            self.measured.emit(e)

    def _on_loaded(self, ok: bool) -> None:
        self._ready = ok
        if ok:
            for js in self._pending:
                self.page().runJavaScript(js)
            self._pending.clear()
            self.ready.emit()

    def run_js(self, js: str, callback=None) -> None:
        if not self._ready:
            self._pending.append(js)
        elif callback:
            self.page().runJavaScript(js, 0, callback)
        else:
            self.page().runJavaScript(js)

    # --- API spaceru ---
    def set_tour(self, tour: dict) -> None:
        self.run_js(f"window.ylsViewer.setTour({json.dumps(tour)})")

    def set_scene_url(self, scene_id: str, file_path) -> None:
        url = self.handler.add_media(file_path)
        self.run_js(f"window.ylsViewer.setSceneUrl({json.dumps(scene_id)}, {json.dumps(url)})")

    def set_scene_dh_url(self, scene_id: str, file_path) -> None:
        url = self.handler.add_media(file_path)
        self.run_js(f"window.ylsViewer.setSceneDhUrl({json.dumps(scene_id)}, {json.dumps(url)})")

    def set_furniture(self, furniture: dict | None) -> None:
        """Pliki mebli (siatki, mapy głębi) → adresy yls://media dla viewera."""
        if not furniture:
            return
        from pathlib import Path

        rooms = {rid: {"mesh": self.handler.add_media(Path(r["mesh"]))} for rid, r in furniture["rooms"].items()
                 if Path(r["mesh"]).exists()}
        depth = {sid: self.handler.add_media(Path(p)) for sid, p in furniture["depth"].items() if Path(p).exists()}
        self.run_js(f"window.ylsViewer.setFurniture({json.dumps({'rooms': rooms, 'depth': depth, 'depth_size': furniture['depth_size']})})")

    def set_tool(self, tool: str) -> None:
        self.run_js(f"window.ylsViewer.setTool({json.dumps(tool)})")

    def set_annotations(self, ann: dict) -> None:
        self.run_js(f"window.ylsViewer.setAnnotations({json.dumps(ann)})")

    def set_mode(self, mode: str) -> None:
        self.run_js(f"window.ylsViewer.setMode({json.dumps(mode)})")

    def show_scene(self, scene_id: str) -> None:
        self.run_js(f"window.ylsViewer.showScene({json.dumps(scene_id)}, {{keepView: true}})")

    def show_panorama(self, file_path) -> str:
        """Pojedyncza panorama bez spaceru."""
        url = self.handler.add_media(file_path)
        self.run_js(f"window.ylsViewer.load({json.dumps(url)})")
        return url
