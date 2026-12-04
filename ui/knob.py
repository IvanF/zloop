# Copyright (c) 2024 Ivan Feofilaktov <ivan@feofilaktov.ru>
# SPDX-License-Identifier: MIT

"""Custom rotary-encoder knob widget (dark retro-electronic style)."""

from __future__ import annotations

import math

from PyQt6.QtCore import Qt, QRectF, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QWidget


class Knob(QWidget):
    """Circular knob emitting valueChanged(float in [0,1]).

    Drag vertically to change value, wheel to fine-tune, double-click /
    right-click to reset to neutral.  Paints an arc + indicator line +
    center dot in an accent color on a dark panel.
    """

    valueChanged = pyqtSignal(float)

    def __init__(
        self,
        parent=None,
        minimum: float = 0.0,
        maximum: float = 1.0,
        value: float = 0.5,
        neutral: float = 0.5,
        size: int = 64,
        accent: str = "#00e5ff",
    ) -> None:
        super().__init__(parent)
        self._min = float(minimum)
        self._max = float(maximum)
        self._neutral = float(neutral)
        self._value = float(value)
        self._accent = QColor(accent)
        self._dragging = False
        self._last_y: int | None = None
        self.setFixedSize(size, size)
        self.setMouseTracking(True)

    # -- value API --
    def value(self) -> float:
        return self._value

    def setValue(self, value: float) -> None:
        value = max(self._min, min(self._max, float(value)))
        if abs(value - self._value) > 1e-6:
            self._value = value
            self.valueChanged.emit(value)
            self.update()

    def setNeutral(self, neutral: float) -> None:
        self._neutral = float(neutral)

    # -- angle mapping --
    def _value_to_angle(self) -> float:
        # arc from 200 deg (lower-left, ~7:30) clockwise to -40 deg (~4:30),
        # passing through 80 deg (top) at mid.  Sweep 240 deg.
        frac = (self._value - self._min) / (self._max - self._min) if self._max > self._min else 0.0
        frac = max(0.0, min(1.0, frac))
        return 200.0 - frac * 240.0

    # -- painting --
    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        h = self.height()
        cx, cy = w / 2.0, h / 2.0
        radius = min(w, h) / 2.0 - 6

        # base disc
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#1a1a1a"))
        p.drawEllipse(QRectF(cx - radius, cy - radius, radius * 2, radius * 2))

        # outer ring
        ring = QRectF(cx - radius, cy - radius, radius * 2, radius * 2)
        pen = QPen(QColor("#3a3a3a"), 4)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(ring, int(200 * 16), int(-240 * 16))  # start 200, span -240 (clockwise)

        # value arc (filled portion of the ring)
        angle = self._value_to_angle()
        span_deg = 200.0 - angle  # clockwise from 200 to current
        pen2 = QPen(self._accent, 5)
        pen2.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen2)
        p.drawArc(ring, int(200 * 16), int(-span_deg * 16))

        # indicator line from center at current angle
        rad = math.radians(angle)
        lx = cx + math.cos(rad) * radius * 0.62
        ly = cy - math.sin(rad) * radius * 0.62
        pen3 = QPen(self._accent, 3)
        p.setPen(pen3)
        p.drawLine(int(cx), int(cy), int(lx), int(ly))

        # center dot
        p.setBrush(self._accent)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QRectF(cx - 5, cy - 5, 10, 10))

    # -- interaction --
    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._last_y = event.position().y()
            event.accept()
        elif event.button() == Qt.MouseButton.RightButton:
            self._reset_to_neutral()

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if not self._dragging or self._last_y is None:
            return
        dy = event.position().y() - self._last_y
        self._last_y = event.position().y()
        # vertical drag: up increases value
        step = (self._max - self._min) / 200.0
        self.setValue(self._value - dy * step)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self._last_y = None
            event.accept()

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        delta = event.angleDelta().y()
        step = (self._max - self._min) / 100.0
        self.setValue(self._value + (delta / 120.0) * step)
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # type: ignore[override]
        self._reset_to_neutral()
        event.accept()

    def _reset_to_neutral(self) -> None:
        self.setValue(self._neutral)

    # expose neutral read
    def neutral(self) -> float:
        return self._neutral
