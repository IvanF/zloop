# Copyright (c) 2024 Ivan Feofilaktov <ivan@feofilaktov.ru>
# SPDX-License-Identifier: MIT

"""TB-303 synthesizer control panel.

Dark metallic theme (#1e1e22, accent LEDs #ff3b30 / #ff9500).
Shows parameters and 16-step pattern for a single TB-303 track source.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from tb303_engine import Step303, TB303Params
from ui.knob import Knob

LED_ON = "#00e5ff"
LED_OFF = "#232323"
LED_ACCENT = "#ff3b30"
LED_SLIDE = "#ff9500"


class StepButton(QPushButton):
    """One 303 pattern step: active / accent / slide state, note number."""

    def __init__(self, step_index: int, on_change, parent=None) -> None:
        super().__init__(parent)
        self.step_index = step_index
        self._on_change = on_change
        self.note = 36
        self.active = False
        self.accent = False
        self.slide = False
        self.setFixedSize(44, 52)
        self.setCheckable(True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu)
        self.clicked.connect(self._on_clicked)
        self._refresh()

    # ------------------------------------------------------------------ state --
    def _on_clicked(self) -> None:
        self.active = self.isChecked()
        if not self.active:
            self.accent = False
            self.slide = False
        self._refresh()
        self._emit_pattern()

    def _on_context_menu(self, pos) -> None:
        from PyQt6.QtWidgets import QMenu

        menu = QMenu(self)
        menu.addAction("Accent", lambda: self._toggle("accent"))
        menu.addAction("Slide", lambda: self._toggle("slide"))
        menu.addAction("Clear", lambda: self._clear())
        menu.exec(self.mapToGlobal(pos))

    def _toggle(self, flag: str) -> None:
        if not self.active:
            return
        if flag == "accent":
            self.accent = not self.accent
        elif flag == "slide":
            self.slide = not self.slide
        self.setChecked(self.active)
        self._refresh()
        self._emit_pattern()

    def _clear(self) -> None:
        self.active = False
        self.accent = False
        self.slide = False
        self.setChecked(False)
        self._refresh()
        self._emit_pattern()

    def _refresh(self) -> None:
        text = str(self.note) if self.active else "–"
        self.setText(text)

        if not self.active:
            base = "#1a1a1a"
            color = "#555"
            border = "#333"
        else:
            base = "#00e5ff" if not (self.accent or self.slide) else "#00aa00"
            color = "#000"
            border = "#00ff00" if self.accent else "#00ff00"

        accent_led = "2px solid #ff3b30" if self.accent else "1px solid #333"
        slide_led = "2px solid #ff9500" if self.slide else "1px solid #333"

        self.setStyleSheet(
            f"QPushButton {{ background:{base}; color:{color}; border:1px solid {border}; "
            f"border-top:{accent_led}; border-bottom:{slide_led}; border-radius:3px; "
            f"font-weight:bold; font-size:10px; }}"
            f"QPushButton:checked {{ background:{base}; color:{color}; }}"
        )

    def to_step(self) -> Step303:
        return Step303(
            active=self.active,
            note=self.note,
            accent=self.accent,
            slide=self.slide,
        )

    def from_step(self, step: Step303) -> None:
        self.active = step.active
        self.note = step.note
        self.accent = step.accent
        self.slide = step.slide
        self.setChecked(self.active)
        self._refresh()

    def _emit_pattern(self) -> None:
        if self._on_change is not None:
            self._on_change()

    def note_up(self) -> None:
        self.note = min(72, self.note + 1)
        if self.active:
            self._refresh()
        self._emit_pattern()

    def note_down(self) -> None:
        self.note = max(24, self.note - 1)
        if self.active:
            self._refresh()
        self._emit_pattern()

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        delta = event.angleDelta().y()
        if delta > 0:
            self.note_up()
        else:
            self.note_down()
        event.accept()

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        key = event.key()
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.note_up()
        elif key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            self.note_down()
        event.accept()


class TB303Panel(QWidget):
    """TB-303 control panel for one track source."""

    paramsChanged = pyqtSignal(TB303Params)
    patternChanged = pyqtSignal(int, list)  # track_index, [Step303]
    trackChanged = pyqtSignal(int)  # newly selected track index

    def __init__(self, steps: int = 16, parent=None) -> None:
        super().__init__(parent)
        self._steps = max(1, steps)
        self._track_index: int = -1
        self._step_buttons: list[StepButton] = []
        self._params = TB303Params()
        self._building = False
        self._pattern_group: Optional[QGroupBox] = None
        self._pattern_grid: Optional[QHBoxLayout] = None
        self._build_ui()
        self._apply_theme()

    def set_steps(self, steps: int) -> None:
        """Изменить количество шагов в сетке паттерна (пересоздать кнопки)."""
        steps = max(1, steps)
        if steps == self._steps:
            return
        self._steps = steps
        if self._pattern_grid is None or self._pattern_group is None:
            return
        # Удалить старые кнопки
        while self._pattern_grid.count():
            item = self._pattern_grid.takeAt(0)
            if item is not None and item.widget() is not None:
                item.widget().deleteLater()
        self._step_buttons = []
        # Создать новые кнопки
        for s in range(self._steps):
            btn = StepButton(s, on_change=self._on_step_changed)
            self._step_buttons.append(btn)
            self._pattern_grid.insertWidget(self._pattern_grid.count() - 1, btn)
        # Обновить заголовок группы
        self._pattern_group.setTitle(f"{self._steps}-STEP PATTERN")
        # Если есть активный трек, синхронизировать паттерн
        if self._track_index >= 0:
            self._on_step_changed()

    # ------------------------------------------------------------------ build --
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # Header: track selector + waveform
        header = QHBoxLayout()
        header.setSpacing(10)

        self.combo_track = QComboBox()
        self.combo_track.setFixedWidth(100)
        self.combo_track.currentIndexChanged.connect(self._on_track_selected)
        header.addWidget(QLabel("Track:"))
        header.addWidget(self.combo_track)

        header.addStretch(1)

        self.btn_wave = QPushButton("SAW")
        self.btn_wave.setCheckable(True)
        self.btn_wave.setChecked(True)
        self.btn_wave.setFixedWidth(64)
        self.btn_wave.setStyleSheet(_btn_style("#00e5ff", checkable=True))
        self.btn_wave.toggled.connect(self._on_wave_toggled)
        header.addWidget(QLabel("VCO:"))
        header.addWidget(self.btn_wave)

        root.addLayout(header)

        # Knobs group
        knobs = QGroupBox("PARAMETERS")
        knobs.setStyleSheet(_group_style())
        kgrid = QGridLayout(knobs)
        kgrid.setSpacing(8)

        self.knobs: dict[str, Knob] = {}

        def add_knob(name: str, lo: float, hi: float, val: float, accent: str, row: int, col: int) -> None:
            lab = QLabel(name)
            lab.setStyleSheet("color:#c0c0c0; font-size:10px;")
            k = Knob(minimum=lo, maximum=hi, value=val, neutral=val, size=48, accent=accent)
            k.valueChanged.connect(lambda v, n=name: self._on_knob(n, v))
            kgrid.addWidget(lab, row, col * 2)
            kgrid.addWidget(k, row, col * 2 + 1)
            self.knobs[name] = k

        add_knob("TUNING", -12.0, 12.0, 0.0, "#00e5ff", 0, 0)
        add_knob("CUTOFF", 20.0, 18000.0, 400.0, "#00ff88", 0, 1)
        add_knob("RESONANCE", 0.0, 0.98, 0.5, "#ff6b6b", 0, 2)
        add_knob("ENV MOD", 0.0, 1.0, 0.5, "#ffd700", 1, 0)
        add_knob("DECAY", 0.03, 2.0, 0.3, "#ffd700", 1, 1)
        add_knob("ACCENT", 0.0, 1.0, 0.5, "#ff3b30", 1, 2)
        add_knob("DISTORTION", 0.0, 1.0, 0.0, "#ff9500", 2, 0)

        root.addWidget(knobs)

        # Pattern grid
        self._pattern_group = QGroupBox(f"{self._steps}-STEP PATTERN")
        self._pattern_group.setStyleSheet(_group_style())
        pl = QVBoxLayout(self._pattern_group)

        self._pattern_grid = QHBoxLayout()
        self._pattern_grid.setSpacing(4)
        for s in range(self._steps):
            btn = StepButton(s, on_change=self._on_step_changed)
            self._step_buttons.append(btn)
            self._pattern_grid.addWidget(btn)
        self._pattern_grid.addStretch(1)
        pl.addLayout(self._pattern_grid)

        # Note navigation hint
        hint = QLabel("Click step to toggle · Right-click: Accent/Slide · Wheel/± on step: note")
        hint.setStyleSheet("color:#666; font-size:9px;")
        pl.addWidget(hint)

        root.addWidget(self._pattern_group)

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            "QWidget { background:#1e1e22; color:#e0e0e0; font-size:11px; }"
            "QComboBox { background:#2a2a2a; color:#e0e0e0; border:1px solid #444; padding:2px; }"
        )

    # ------------------------------------------------------------------ slots --
    def _on_track_selected(self, idx: int) -> None:
        if idx < 0:
            return
        track_index = self.combo_track.itemData(idx)
        if track_index is None:
            return
        self._track_index = int(track_index)
        self.trackChanged.emit(self._track_index)

    def _on_step_changed(self) -> None:
        if self._track_index >= 0:
            self.patternChanged.emit(self._track_index, self.current_steps())

    def _on_wave_toggled(self, checked: bool) -> None:
        self._params.waveform = "square" if checked else "saw"
        self.btn_wave.setText("SQR" if checked else "SAW")
        self.paramsChanged.emit(self._params)

    def _on_knob(self, name: str, value: float) -> None:
        # Map display name ("CUTOFF", "ENV MOD") to dataclass field
        # ("cutoff", "env_mod")
        field_name = name.lower().replace(" ", "_")
        setattr(self._params, field_name, float(value))
        self.paramsChanged.emit(self._params)

    # ------------------------------------------------------------------ public --
    def set_tracks(self, track_indices: list[int]) -> None:
        self.combo_track.blockSignals(True)
        self.combo_track.clear()
        for ti in track_indices:
            self.combo_track.addItem(f"Track {ti + 1}", ti)
        self.combo_track.blockSignals(False)
        if track_indices:
            self.combo_track.setCurrentIndex(0)
            self._track_index = track_indices[0]

    def track_index(self) -> int:
        return self._track_index

    def set_params(self, params: TB303Params) -> None:
        self._params = params
        self._building = True
        self.btn_wave.setChecked(params.waveform == "square")
        self.btn_wave.setText("SQR" if params.waveform == "square" else "SAW")
        self.knobs["TUNING"].setValue(params.tuning)
        self.knobs["CUTOFF"].setValue(params.cutoff)
        self.knobs["RESONANCE"].setValue(params.resonance)
        self.knobs["ENV MOD"].setValue(params.env_mod)
        self.knobs["DECAY"].setValue(params.decay)
        self.knobs["ACCENT"].setValue(params.accent)
        self.knobs["DISTORTION"].setValue(params.distortion)
        self._building = False

    def set_pattern(self, steps: list[Step303]) -> None:
        self._building = True
        for i, btn in enumerate(self._step_buttons):
            if i < len(steps):
                btn.from_step(steps[i])
        self._building = False

    def current_steps(self) -> list[Step303]:
        return [btn.to_step() for btn in self._step_buttons]


def _btn_style(accent: str, checkable: bool = False) -> str:
    base = (
        f"QPushButton {{ background:#222; color:{accent}; border:1px solid {accent}; "
        f"border-radius:4px; padding:4px 8px; font-weight:bold; }}"
        f"QPushButton:hover {{ background:#333; }}"
    )
    if checkable:
        base += f"QPushButton:checked {{ background:{accent}; color:#000; }}"
    return base


def _group_style() -> str:
    return (
        "QGroupBox { background:#252525; border:1px solid #444; border-radius:6px; "
        "margin-top:12px; font-weight:bold; color:#00e5ff; }"
        "QGroupBox::title { subcontrol-origin: margin; left:10px; padding:0 4px; }"
    )
