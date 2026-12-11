from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QRectF, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from . import theme


from .glass import GlassCard as Card  # noqa: E402,F401  (glass panel used throughout the UI)


class StatusPill(QLabel):
    """Rounded status badge whose colour fades smoothly between states."""

    def __init__(self, parent=None):
        super().__init__("Stopped", parent)
        self._color = QColor(theme.GREY)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(34)
        self._anim = QVariantAnimation(self, duration=220)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutQuad)
        self._anim.valueChanged.connect(self._apply)
        self._apply(self._color)

    def set_state(self, text: str, color: str) -> None:
        self.setText(text)
        target = QColor(color)
        if target == self._color and self._anim.state() != QVariantAnimation.State.Running:
            return
        self._anim.stop()
        self._anim.setStartValue(self._color)
        self._anim.setEndValue(target)
        self._anim.start()

    def _apply(self, value) -> None:
        c = QColor(value)
        self._color = c
        self.setStyleSheet(
            f"background: rgba({c.red()},{c.green()},{c.blue()},0.16); color: {c.name()};"
            f"border: 1px solid rgba({c.red()},{c.green()},{c.blue()},0.55);"
            "border-radius: 17px; padding: 4px 14px; font-weight: 700; letter-spacing: 0.6px;")


class ConfidenceBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(10)
        self._value = 0.0
        self._anim = QVariantAnimation(self, duration=120)
        self._anim.valueChanged.connect(self._set)

    def set_value(self, v: float) -> None:
        v = max(0.0, min(1.0, float(v)))
        self._anim.stop()
        self._anim.setStartValue(self._value)
        self._anim.setEndValue(v)
        self._anim.start()

    def value(self) -> float:
        return self._anim.endValue() if self._anim.endValue() is not None else self._value

    def _set(self, v) -> None:
        self._value = float(v)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.BORDER))
        p.drawRoundedRect(r, 5, 5)
        if self._value > 0.001:
            g = QLinearGradient(r.topLeft(), r.topRight())
            g.setColorAt(0, QColor(theme.CYAN))
            g.setColorAt(1, QColor(theme.GREEN))
            p.setBrush(g)
            p.drawRoundedRect(QRectF(r.x(), r.y(), r.width() * self._value, r.height()), 5, 5)


class LabeledSlider(QWidget):
    def __init__(self, label: str, minimum: int, maximum: int, value: int, fmt, parent=None):
        super().__init__(parent)
        self._fmt = fmt
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        row.addStretch()
        self.readout = QLabel()
        self.readout.setObjectName("value")
        row.addWidget(self.readout)
        lay.addLayout(row)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(minimum, maximum)
        self.slider.setValue(value)
        self.slider.valueChanged.connect(self._update)
        lay.addWidget(self.slider)
        self._update(value)

    def _update(self, v: int) -> None:
        self.readout.setText(self._fmt(v))

    def value(self) -> int:
        return self.slider.value()

    def set_value(self, v: int) -> None:
        self.slider.setValue(v)


class CameraView(QWidget):
    """Rounded preview panel with a LIVE badge (the visible active-session indicator)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 360)
        self._pix: QPixmap | None = None
        self._live = False
        self._message = "Camera is off"
        self._pulse = 1.0
        self._anim = QVariantAnimation(self, duration=1200, startValue=0.35, endValue=1.0)
        self._anim.setLoopCount(-1)
        self._anim.valueChanged.connect(self._on_pulse)

    def set_live(self, live: bool) -> None:
        self._live = live
        if live:
            self._anim.start()
        else:
            self._anim.stop()
            self._pix = None
            self._message = "Camera is off"
        self.update()

    def set_message(self, text: str) -> None:
        self._message = text
        self.update()

    def set_frame(self, image: QImage) -> None:
        self._pix = QPixmap.fromImage(image)
        self.update()

    def _on_pulse(self, v) -> None:
        self._pulse = float(v)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        clip = QPainterPath()
        clip.addRoundedRect(r, 16, 16)
        p.fillPath(clip, QColor(255, 255, 255, 14))
        p.fillPath(clip, QColor(8, 14, 24, 150))
        if self._pix is not None and not self._pix.isNull():
            p.setClipPath(clip)
            scaled = self._pix.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding)
            x = (self.width() - scaled.width()) / 2
            y = (self.height() - scaled.height()) / 2
            p.drawPixmap(QRectF(x, y, scaled.width(), scaled.height()).toRect(), self._pix)
            p.setClipping(False)
        else:
            p.setPen(QColor(theme.MUTED))
            f = QFont(self.font()); f.setPointSize(11)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._message)
        if self._live:                                              # soft cyan glow around the live preview
            for i, a in enumerate((26, 16, 8)):
                glow = QColor(theme.CYAN); glow.setAlpha(a)
                p.setPen(QPen(glow, 3 + 3 * i)); p.setBrush(Qt.BrushStyle.NoBrush); p.drawPath(clip)
        p.setPen(QPen(QColor(theme.CYAN if self._live else QColor(255, 255, 255, 70)), 1.6 if self._live else 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(clip)
        if self._live:
            badge = QRectF(16, 16, 150, 30)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(10, 14, 19, 200))
            p.drawRoundedRect(badge, 15, 15)
            dot = QColor(theme.GREEN); dot.setAlphaF(self._pulse)
            p.setBrush(dot)
            p.drawEllipse(QRectF(28, 25, 12, 12))
            p.setPen(QColor(theme.TEXT))
            f = QFont(self.font()); f.setBold(True); f.setPointSize(9)
            p.setFont(f)
            p.drawText(QRectF(48, 16, 112, 30), Qt.AlignmentFlag.AlignVCenter, "LIVE · LOCAL ONLY")
