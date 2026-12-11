"""Frosted-glass look: an aurora backdrop and cards that show a blurred crop of it behind a translucent,
light-edged surface. Everything is painted with Qt only (no platform blur APIs), so it looks the same on
every Windows version and in the offscreen test renderer."""
from __future__ import annotations

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap,
                           QRadialGradient)
from PySide6.QtWidgets import QFrame, QVBoxLayout, QWidget

from . import theme

RADIUS = 22


def _glow(p: QPainter, cx: float, cy: float, r: float, color: str, alpha: float) -> None:
    g = QRadialGradient(QPointF(cx, cy), r)
    c = QColor(color); c.setAlphaF(alpha)
    g.setColorAt(0.0, c)
    c2 = QColor(color); c2.setAlphaF(0.0)
    g.setColorAt(1.0, c2)
    p.setBrush(QBrush(g)); p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(QPointF(cx, cy), r, r)


def render_backdrop(w: int, h: int) -> QImage:
    img = QImage(max(1, w), max(1, h), QImage.Format.Format_ARGB32_Premultiplied)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    base = QLinearGradient(0, 0, w, h)
    base.setColorAt(0.0, QColor("#050A14")); base.setColorAt(0.55, QColor("#0A1424")); base.setColorAt(1.0, QColor("#07101C"))
    p.fillRect(0, 0, w, h, base)
    m = max(w, h)
    _glow(p, w * 0.12, h * 0.18, m * 0.50, theme.CYAN, 0.55)
    _glow(p, w * 0.88, h * 0.82, m * 0.55, theme.GREEN, 0.42)
    _glow(p, w * 0.62, h * 0.05, m * 0.38, "#7C5CFF", 0.40)
    # crisp floating discs and rings: they get frosted where a card sits on top of them
    for cx, cy, r, col, a in ((0.20, 0.72, 0.17, theme.CYAN, 0.22), (0.78, 0.30, 0.20, theme.GREEN, 0.18),
                              (0.52, 0.55, 0.12, "#7C5CFF", 0.20), (0.92, 0.08, 0.10, theme.CYAN, 0.25)):
        g = QLinearGradient(QPointF(w * (cx - r), h * (cy - r)), QPointF(w * (cx + r), h * (cy + r)))
        c1, c2 = QColor(col), QColor(col)
        c1.setAlphaF(a * 1.6); c2.setAlphaF(a * 0.15)
        g.setColorAt(0, c1); g.setColorAt(1, c2)
        p.setBrush(QBrush(g)); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(w * cx, h * cy), m * r, m * r)
    pen = QPen(QColor(255, 255, 255, 26)); pen.setWidthF(1.5)
    p.setPen(pen); p.setBrush(Qt.BrushStyle.NoBrush)
    for cx, cy, r in ((0.30, 0.30, 0.26), (0.70, 0.78, 0.22)):
        p.drawEllipse(QPointF(w * cx, h * cy), m * r, m * r)
    p.end()
    return img


def blur(img: QImage, strength: int = 14) -> QImage:
    """Cheap, dependency-free blur: shrink then smooth-enlarge (twice for a softer result)."""
    w, h = img.width(), img.height()
    small = img.scaled(max(2, w // strength), max(2, h // strength), Qt.AspectRatioMode.IgnoreAspectRatio,
                       Qt.TransformationMode.SmoothTransformation)
    mid = small.scaled(max(2, w // (strength // 2 + 1)), max(2, h // (strength // 2 + 1)),
                       Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    return mid.scaled(w, h, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)


class Aurora(QWidget):
    """Window background; owns the sharp and the blurred backdrop images that cards sample from."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("root")
        self._size = (0, 0)
        self.sharp = QPixmap(); self.blurred = QPixmap()

    def _ensure(self) -> None:
        s = (self.width(), self.height())
        if s != self._size and s[0] > 0 and s[1] > 0:
            img = render_backdrop(*s)
            self.sharp, self.blurred = QPixmap.fromImage(img), QPixmap.fromImage(blur(img))
            self._size = s

    def resizeEvent(self, event) -> None:
        self._ensure()
        super().resizeEvent(event)

    def paintEvent(self, _event) -> None:
        self._ensure()
        p = QPainter(self)
        p.drawPixmap(0, 0, self.sharp)


class GlassCard(QFrame):
    """Translucent panel: blurred backdrop + white tint + top-left sheen + hairline light border."""

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("glass")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 16, 18, 18)
        self.body.setSpacing(10)
        if title:
            from PySide6.QtWidgets import QLabel
            t = QLabel(title.upper()); t.setObjectName("sectionTitle")
            self.body.addWidget(t)

    def _aurora(self):
        w = self.parentWidget()
        while w is not None and not isinstance(w, Aurora):
            w = w.parentWidget()
        return w

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath(); path.addRoundedRect(r, RADIUS, RADIUS)
        a = self._aurora()
        p.save(); p.setClipPath(path)
        if a is not None and not a.blurred.isNull():
            origin = self.mapTo(a, QPoint(0, 0))
            p.drawPixmap(self.rect(), a.blurred, QRect(origin, self.size()))
        else:
            p.fillPath(path, QColor(20, 30, 46))
        p.fillPath(path, QColor(255, 255, 255, 20))                       # frosted tint
        sheen = QLinearGradient(r.topLeft(), r.bottomRight())
        sheen.setColorAt(0.0, QColor(255, 255, 255, 46)); sheen.setColorAt(0.45, QColor(255, 255, 255, 6))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.fillPath(path, QBrush(sheen))
        p.restore()
        edge = QLinearGradient(r.topLeft(), r.bottomRight())
        edge.setColorAt(0.0, QColor(255, 255, 255, 120)); edge.setColorAt(0.5, QColor(255, 255, 255, 34))
        edge.setColorAt(1.0, QColor(255, 255, 255, 70))
        pen = QPen(QBrush(edge), 1.2)
        p.setPen(pen); p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
