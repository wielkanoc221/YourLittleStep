"""Schemat yls:// — serwuje viewer (yls://viewer/...) i pliki mediów (yls://media/<token>)."""
import mimetypes
import secrets
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice
from PySide6.QtWebEngineCore import (
    QWebEngineUrlRequestJob,
    QWebEngineUrlScheme,
    QWebEngineUrlSchemeHandler,
)

SCHEME = b"yls"
VIEWER_DIR = Path(__file__).parent / "viewer_dist"


def register_scheme() -> None:
    """Wywołać PRZED utworzeniem QApplication."""
    s = QWebEngineUrlScheme(SCHEME)
    s.setSyntax(QWebEngineUrlScheme.Syntax.Host)
    s.setFlags(
        QWebEngineUrlScheme.Flag.SecureScheme
        | QWebEngineUrlScheme.Flag.LocalAccessAllowed
        | QWebEngineUrlScheme.Flag.CorsEnabled
        | QWebEngineUrlScheme.Flag.FetchApiAllowed  # fetch() plików binarnych (meble, mapy głębi)
    )
    QWebEngineUrlScheme.registerScheme(s)


class SchemeHandler(QWebEngineUrlSchemeHandler):
    def __init__(self, parent=None, viewer_dir: Path = VIEWER_DIR):
        super().__init__(parent)
        self.viewer_dir = viewer_dir.resolve()
        self._media: dict[str, Path] = {}
        self._by_path: dict[Path, str] = {}

    def add_media(self, path: Path) -> str:
        path = Path(path)
        token = self._by_path.get(path)
        if token is None:
            token = self._by_path[path] = secrets.token_hex(8) + path.suffix.lower()
            self._media[token] = path
        return f"yls://media/{token}"

    def _resolve(self, host: str, rel: str) -> Path | None:
        if host == "viewer":
            p = (self.viewer_dir / (rel or "index.html")).resolve()
            return p if p.is_relative_to(self.viewer_dir) and p.is_file() else None
        if host == "media":
            return self._media.get(rel)
        return None

    def requestStarted(self, job: QWebEngineUrlRequestJob) -> None:  # noqa: N802
        url = job.requestUrl()
        path = self._resolve(url.host(), url.path().lstrip("/"))
        if path is None or not path.is_file():
            job.fail(QWebEngineUrlRequestJob.Error.UrlNotFound)
            return
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"  # .bin → dane binarne (meble)
        buf = QBuffer(parent=job)
        buf.setData(QByteArray(path.read_bytes()))
        buf.open(QIODevice.OpenModeFlag.ReadOnly)
        job.reply(mime.encode(), buf)
