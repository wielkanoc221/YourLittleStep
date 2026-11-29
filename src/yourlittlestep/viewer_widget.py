"""QWebEngineView z viewerem Three.js."""
import json

from PySide6.QtCore import QUrl, Signal
from PySide6.QtWebEngineCore import QWebEngineProfile
from PySide6.QtWebEngineWidgets import QWebEngineView

from yourlittlestep.scheme import SCHEME, SchemeHandler


class ViewerWidget(QWebEngineView):
    ready = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        profile = QWebEngineProfile.defaultProfile()
        self.handler = profile.urlSchemeHandler(SCHEME) or SchemeHandler(profile)
        if profile.urlSchemeHandler(SCHEME) is None:
            profile.installUrlSchemeHandler(SCHEME, self.handler)
        self._ready = False
        self._pending: list[str] = []
        self.loadFinished.connect(self._on_loaded)
        self.load(QUrl("yls://viewer/index.html"))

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

    def show_panorama(self, file_path) -> str:
        url = self.handler.add_media(file_path)
        self.run_js(f"window.ylsViewer.load({json.dumps(url)})")
        return url
