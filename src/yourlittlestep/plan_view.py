"""Rzut z góry: punkty 3D (pasmo nad podłogą), pozycje kamer, kierunek widoku. Klik → wybór sceny."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from yourlittlestep.geometry import heading_xy

BG = QColor("#16181d")
GRID = QColor("#24272e")
PTS = QColor(150, 156, 168, 140)
CAM = QColor("#e5e7eb")
CAM_SEL = QColor("#3b82f6")
CAM_APPROX = QColor("#f59e0b")
TXT = QColor("#9ca3af")
ROOM_FILL = QColor(59, 130, 246, 28)
ROOM_FILL_SEL = QColor(59, 130, 246, 60)
WALL = QColor("#e5e7eb")
DOOR = QColor("#f59e0b")


class PlanView(QWidget):
    scene_clicked = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(200, 160)
        self.setMouseTracking(True)
        self.cams: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}  # id → (xy, heading, etykieta)
        self.approx: set[str] = set()
        self.edges: list[tuple[str, str]] = []
        self.layout: dict | None = None
        self.names: dict = {}
        self.points = np.zeros((0, 2), np.float32)
        self.selected: str | None = None
        self.view_yaw: float | None = None  # bieżący yaw viewera (°) dla wybranej sceny
        self._scale = 50.0  # px / m
        self._center = np.zeros(2)
        self._drag = None
        self._hover: str | None = None

    # --- dane ---
    def set_data(self, scenes, points_xyz: np.ndarray | None) -> None:
        self.cams = {}
        self.approx = {s.id for s in scenes if s.pose and s.pose.get("confidence") == "przybliżona"}
        for s in scenes:
            if s.pose:
                R = np.array(s.pose["rotation"])
                self.cams[s.id] = (np.array(s.pose["position"][:2]), heading_xy(R), s.name)
        if points_xyz is not None and len(points_xyz):
            z = points_xyz[:, 2]
            band = points_xyz[(z > 0.3) & (z < 2.0)][:, :2]
            if len(band) > 30000:
                band = band[np.random.default_rng(0).choice(len(band), 30000, replace=False)]
            self.points = band
        else:
            self.points = np.zeros((0, 2), np.float32)
        self.fit()

    def set_layout(self, layout: dict | None, names: dict | None = None) -> None:
        self.layout = layout
        self.names = names or {}
        self.fit()

    def set_edges(self, edges) -> None:
        self.edges = [tuple(e) for e in (edges or [])]
        self.update()

    def set_selected(self, scene_id: str | None) -> None:
        self.selected = scene_id
        self.update()

    def set_view_yaw(self, yaw_deg: float | None) -> None:
        self.view_yaw = yaw_deg
        self.update()

    def fit(self) -> None:
        xy = [c[0] for c in self.cams.values()]
        if not xy:
            self.update()
            return
        extra = [self.points] if len(self.points) else []
        if self.layout and self.layout.get("rooms"):
            extra = [np.vstack([np.array(r["polygon"]) for r in self.layout["rooms"]])]  # rzut wyznacza kadr
        pts = np.vstack([np.array(xy)] + extra)
        lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
        lo, hi = np.minimum(lo, np.min(xy, 0)), np.maximum(hi, np.max(xy, 0))
        self._center = (lo + hi) / 2
        span = np.maximum(hi - lo, 1.0)
        self._scale = 0.9 * min(self.width() / span[0], self.height() / span[1])
        self.update()

    # --- transformacje ---
    def to_px(self, xy) -> QPointF:
        d = (np.asarray(xy) - self._center) * self._scale
        return QPointF(self.width() / 2 + d[0], self.height() / 2 - d[1])

    def to_world(self, p: QPointF) -> np.ndarray:
        return self._center + np.array([p.x() - self.width() / 2, self.height() / 2 - p.y()]) / self._scale

    def _cam_at(self, p: QPointF, radius=12) -> str | None:
        best, bd = None, radius
        for sid, (xy, _, _) in self.cams.items():
            q = self.to_px(xy)
            d = math.hypot(q.x() - p.x(), q.y() - p.y())
            if d < bd:
                best, bd = sid, d
        return best

    # --- rysowanie ---
    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), BG)
        if not self.cams:
            p.setPen(TXT)
            p.drawText(self.rect(), Qt.AlignCenter, "Brak pozycji zdjęć.\nPrzetwarzanie → Przetwórz (F5)")
            return
        # siatka 1 m
        p.setPen(QPen(GRID, 1))
        tl, br = self.to_world(QPointF(0, 0)), self.to_world(QPointF(self.width(), self.height()))
        step = 1.0 if self._scale > 15 else 5.0
        for x in np.arange(math.floor(tl[0]), br[0] + 1, step):
            a = self.to_px((x, 0)).x()
            p.drawLine(QPointF(a, 0), QPointF(a, self.height()))
        for y in np.arange(math.floor(br[1]), tl[1] + 1, step):
            b = self.to_px((0, y)).y()
            p.drawLine(QPointF(0, b), QPointF(self.width(), b))
        if self.layout and self.layout.get("rooms"):
            self._draw_layout(p)
        else:
            # punkty (gdy brak rzutu)
            p.setPen(Qt.NoPen)
            p.setBrush(PTS)
            r = max(0.8, min(1.6, self._scale / 60))
            for xy in self.points:
                q = self.to_px(xy)
                p.drawEllipse(q, r, r)
        # przejścia spaceru
        for a, b in self.edges:
            if a in self.cams and b in self.cams:
                hl = self.selected in (a, b)
                c = QColor(CAM_SEL if hl else CAM)
                c.setAlpha(200 if hl else 70)
                p.setPen(QPen(c, 2.0 if hl else 1.2))
                p.drawLine(self.to_px(self.cams[a][0]), self.to_px(self.cams[b][0]))
        # kamery
        f = QFont(self.font())
        f.setPointSizeF(8.5)
        p.setFont(f)
        for sid, (xy, head, name) in self.cams.items():
            q = self.to_px(xy)
            sel = sid == self.selected
            if sel:
                self._draw_fov(p, q, head)
            if sid in self.approx and not sel:
                p.setPen(QPen(CAM_APPROX, 2))
                p.setBrush(BG)
            else:
                p.setPen(QPen(BG, 2))
                p.setBrush(CAM_SEL if sel else CAM)
            rad = 6.5 if sel else (5.5 if sid == self._hover else 4.5)
            p.drawEllipse(q, rad, rad)
            # przy rzucie: numer tylko wybranej / wskazanej sceny (mniej szumu wokół nazw pokoi)
            if sel or sid == self._hover or not (self.layout and self.layout.get("rooms")) or self._scale > 70:
                p.setPen(CAM_SEL if sel else TXT)
                p.drawText(q + QPointF(7, -6), name)
        # skala
        p.setPen(QPen(TXT, 1.5))
        px1 = self._scale
        y0 = self.height() - 14
        p.drawLine(QPointF(12, y0), QPointF(12 + px1, y0))
        p.drawText(QPointF(16 + px1, y0 + 4), "1 m")

    def _draw_layout(self, p: QPainter):
        from PySide6.QtGui import QPolygonF

        sel_room = (self.layout.get("room_of") or {}).get(self.selected)
        for r in self.layout["rooms"]:
            poly = QPolygonF([self.to_px(v) for v in r["polygon"]])
            p.setPen(Qt.NoPen)
            p.setBrush(ROOM_FILL_SEL if r["id"] == sel_room else ROOM_FILL)
            p.drawPolygon(poly)
        p.setPen(QPen(WALL, max(2.0, self._scale * 0.08), Qt.SolidLine, Qt.FlatCap))
        for w in self.layout.get("walls", []):
            p.drawLine(self.to_px(w[:2]), self.to_px(w[2:4]))
        for o in self.layout.get("openings", []):
            q = self.to_px(o["p"])
            p.setPen(QPen(DOOR, 2))
            p.setBrush(BG)
            p.drawEllipse(q, 3.5, 3.5)
        f = QFont(self.font())
        f.setPointSizeF(8)
        p.setFont(f)
        p.setPen(TXT)
        for r in self.layout["rooms"]:
            c = np.array(r["polygon"]).mean(0)
            q = self.to_px(c)
            label = f"{self.names.get(r['id']) or r.get('name') or r['id']}\n{r['area_m2']:.1f} m²".replace(".", ",")
            p.drawText(QRectF(q.x() - 60, q.y() + 8, 120, 34), Qt.AlignHCenter | Qt.AlignTop, label)

        # długości ścian (krawędzie wielokątów ≥ 0,6 m), opis po wewnętrznej stronie
        if self._scale > 35:
            f2 = QFont(self.font())
            f2.setPointSizeF(7.5)
            p.setFont(f2)
            p.setPen(QColor(180, 186, 196))
            for r in self.layout["rooms"]:
                P = np.array(r["polygon"])
                for i in range(len(P)):
                    a, b = P[i], P[(i + 1) % len(P)]
                    L = float(np.linalg.norm(b - a))
                    if L < 0.6:
                        continue
                    d = (b - a) / L
                    inward = np.array([-d[1], d[0]])  # CCW → wnętrze po lewej
                    mid = (a + b) / 2 + inward * (11 / self._scale)
                    q = self.to_px(mid)
                    p.drawText(QRectF(q.x() - 30, q.y() - 7, 60, 14), Qt.AlignCenter, f"{L:.2f}".replace(".", ","))

    def _draw_fov(self, p: QPainter, q: QPointF, head: np.ndarray):
        base = math.degrees(math.atan2(head[0], head[1]))  # azymut „na wprost” (od +Y, zgodnie z zegarem)
        yaw = base + (self.view_yaw or 0.0)
        path = QPainterPath(q)
        L = 36
        for a in (yaw - 35, yaw + 35):
            rad = math.radians(a)
            path.lineTo(q + QPointF(L * math.sin(rad), -L * math.cos(rad)))
        path.closeSubpath()
        c = QColor(CAM_SEL)
        c.setAlpha(70)
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawPath(path)

    # --- interakcja ---
    def mousePressEvent(self, e):  # noqa: N802
        sid = self._cam_at(e.position())
        if sid and e.button() == Qt.LeftButton:
            self.scene_clicked.emit(sid)
        else:
            self._drag = e.position()

    def mouseMoveEvent(self, e):  # noqa: N802
        if self._drag is not None:
            d = e.position() - self._drag
            self._center -= np.array([d.x(), -d.y()]) / self._scale
            self._drag = e.position()
            self.update()
        else:
            h = self._cam_at(e.position())
            if h != self._hover:
                self._hover = h
                self.setCursor(Qt.PointingHandCursor if h else Qt.ArrowCursor)
                self.update()

    def mouseReleaseEvent(self, _e):  # noqa: N802
        self._drag = None

    def mouseDoubleClickEvent(self, _e):  # noqa: N802
        self.fit()

    def wheelEvent(self, e):  # noqa: N802
        k = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        before = self.to_world(e.position())
        self._scale = float(np.clip(self._scale * k, 5, 2000))
        after = self.to_world(e.position())
        self._center += before - after
        self.update()

    def resizeEvent(self, _e):  # noqa: N802
        self.fit()
