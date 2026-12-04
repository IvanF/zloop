# Copyright (c) 2024 Ivan Feofilaktov <ivan@feofilaktov.ru>
# SPDX-License-Identifier: MIT

"""A single track row: load WAV, name, mute/solo, volume/pan knobs, preview,
and a 16-step toggle grid.  Emits high-level signals the main window handles."""

from __future__ import annotations

import os
from typing import Callable

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.knob import Knob

DEFAULT_STEP_COUNT = 16
LED_ON = "#00e5ff"
LED_OFF = "#232323"
LED_SOLO = "#ff9900"
STRONG_BEAT_BG = "#242424"  # лёгкий тон для сильной доли (начало такта)
WEAK_BEAT_BG = "#1a1a1a"    # фон для слабой доли


class TrackRow(QWidget):
    """One track control row."""

    # signals: (track_index, payload)
    loadRequested = pyqtSignal(int)  # user clicked load -> main picks a file
    sampleLoaded = pyqtSignal(int, str)  # track index, file name
    sampleCleared = pyqtSignal(int)  # track index, user cleared sample
    volumeChanged = pyqtSignal(int, float)
    panChanged = pyqtSignal(int, float)
    muteToggled = pyqtSignal(int, bool)
    soloToggled = pyqtSignal(int, bool)
    previewRequested = pyqtSignal(int)
    stepToggled = pyqtSignal(int, int, bool)  # track, step, active
    sourceTypeChanged = pyqtSignal(int, str)  # track index, "wav" | "tb303"
    nameChanged = pyqtSignal(int, str)

    def __init__(self, track_index: int, steps: int = DEFAULT_STEP_COUNT,
                 parent=None) -> None:
        super().__init__(parent)
        self.track_index = track_index
        self._file_path: str = ""
        self._step_buttons: list[QPushButton] = []
        self._solo_active = False
        self._mute_active = False
        self._steps = max(1, steps)
        self._build_ui()

    # ------------------------------------------------------------------ UI --
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(2)

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(6)

        self.btn_load = QPushButton("Load WAV")
        self.btn_load.setFixedWidth(86)
        self.btn_load.clicked.connect(lambda: self.loadRequested.emit(self.track_index))
        self.btn_load.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.btn_load.customContextMenuRequested.connect(self._on_load_context_menu)
        bar.addWidget(self.btn_load)

        self.lbl_name = QLabel(f"Track {self.track_index + 1}")
        self.lbl_name.setMinimumWidth(110)
        self.lbl_name.setStyleSheet("color:#e0e0e0; font-weight:bold;")
        bar.addWidget(self.lbl_name)

        self.btn_mute = QPushButton("Mute")
        self.btn_mute.setCheckable(True)
        self.btn_mute.setFixedWidth(56)
        self.btn_mute.toggled.connect(self._on_mute)
        bar.addWidget(self.btn_mute)

        self.btn_solo = QPushButton("Solo")
        self.btn_solo.setCheckable(True)
        self.btn_solo.setFixedWidth(56)
        self.btn_solo.toggled.connect(self._on_solo)
        bar.addWidget(self.btn_solo)

        self.btn_mode = QPushButton("WAV")
        self.btn_mode.setCheckable(True)
        self.btn_mode.setFixedWidth(56)
        self.btn_mode.toggled.connect(self._on_mode_toggled)
        bar.addWidget(self.btn_mode)

        self.knob_vol = Knob(minimum=0.0, maximum=1.0, value=1.0, neutral=1.0, size=52, accent="#00ff88")
        self.knob_vol.setToolTip("Volume (logarithmic)")
        self.knob_vol.valueChanged.connect(lambda v: self.volumeChanged.emit(self.track_index, v))
        bar.addWidget(self.knob_vol)

        self.knob_pan = Knob(minimum=-1.0, maximum=1.0, value=0.0, neutral=0.0, size=52, accent="#ff6b6b")
        self.knob_pan.setToolTip("Pan (equal power)")
        self.knob_pan.valueChanged.connect(lambda v: self.panChanged.emit(self.track_index, v))
        bar.addWidget(self.knob_pan)

        self.btn_prev = QPushButton("Prev")
        self.btn_prev.setFixedWidth(56)
        self.btn_prev.clicked.connect(lambda: self.previewRequested.emit(self.track_index))
        bar.addWidget(self.btn_prev)

        bar.addStretch(1)
        root.addLayout(bar)

        # step grid
        self._step_grid = QHBoxLayout()
        self._step_grid.setContentsMargins(0, 0, 0, 0)
        self._step_grid.setSpacing(3)
        self._step_grid.addStretch(0)
        for s in range(self._steps):
            btn = QPushButton(str(s + 1))
            btn.setFixedSize(24, 24)
            btn.setCheckable(True)
            btn.setStyleSheet(_step_style(False, strong_beat=(s % 4 == 0)))
            btn.clicked.connect(lambda checked, st=s: self._on_step(st, checked))
            self._step_buttons.append(btn)
            self._step_grid.addWidget(btn)
        self._step_grid.addStretch(1)
        root.addLayout(self._step_grid)

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(92)
        self._apply_style()

    def _apply_style(self) -> None:
        self.setStyleSheet(
            "QPushButton { background:#2a2a2a; color:#c0c0c0; border:1px solid #444; "
            "border-radius:4px; padding:2px; font-size:11px; }"
            "QPushButton:checked { background:#3a3a3a; color:#00e5ff; border-color:#00e5ff; }"
            "QPushButton:checked#solo { background:#3a2a1a; color:#ff9900; border-color:#ff9900; }"
            "QPushButton:hover { border-color:#666; }"
        )
        self.btn_solo.setObjectName("solo")

    # ----------------------------------------------------------------- steps --
    def _on_step(self, step: int, checked: bool) -> None:
        btn = self._step_buttons[step]
        is_strong = (step % 4 == 0)
        btn.setStyleSheet(_step_style(btn.isChecked(), playhead=False, strong_beat=is_strong))
        self.stepToggled.emit(self.track_index, step, bool(checked))

    def set_step_lit(self, step: int, playhead: bool) -> None:
        """Подсветить текущий шаг проигрывания, не трогая разметку пользователя."""
        if 0 <= step < len(self._step_buttons):
            btn = self._step_buttons[step]
            is_strong = (step % 4 == 0)
            btn.setStyleSheet(_step_style(btn.isChecked(), playhead=playhead, strong_beat=is_strong))

    def clear_steps(self) -> None:
        for i, btn in enumerate(self._step_buttons):
            is_strong = (i % 4 == 0)
            btn.setStyleSheet(_step_style(btn.isChecked(), playhead=False, strong_beat=is_strong))

    def add_steps(self, count: int = 1) -> None:
        """Добавить count шагов (столбцов кнопок) в конец сетки."""
        for _ in range(max(0, count)):
            s = self._steps
            self._steps += 1
            btn = QPushButton(str(self._steps))
            btn.setFixedSize(24, 24)
            btn.setCheckable(True)
            btn.setStyleSheet(_step_style(False, strong_beat=(s % 4 == 0)))
            btn.clicked.connect(lambda checked, st=s: self._on_step(st, checked))
            self._step_buttons.append(btn)
            # вставить перед stretch (stretch — последний элемент layout)
            self._step_grid.insertWidget(self._step_grid.count() - 1, btn)

    def remove_steps(self, count: int = 1) -> None:
        """Убрать count шагов с конца сетки (оставить не менее 1)."""
        for _ in range(min(max(0, count), self._steps - 1)):
            self._steps -= 1
            btn = self._step_buttons.pop()
            self._step_grid.removeWidget(btn)
            btn.deleteLater()

    def _on_load_context_menu(self, pos) -> None:
        """Контекстное меню на кнопке Load WAV: правый клик очищает сэмпл."""
        from PyQt6.QtWidgets import QMenu
        menu = QMenu(self)
        clear_action = menu.addAction("Очистить сэмпл")
        action = menu.exec(self.btn_load.mapToGlobal(pos))
        if action == clear_action:
            self.engine_clear_sample()

    def engine_clear_sample(self) -> None:
        """Очистить загруженный сэмпл трека."""
        self.clear_sample()
        self.sampleCleared.emit(self.track_index)

    # ----------------------------------------------------------------- mute/solo
    def _on_mute(self, checked: bool) -> None:
        self._mute_active = bool(checked)
        self.btn_mute.setStyleSheet(
            "background:#3a1a1a; color:#ff5555; border-color:#ff5555;" if checked else ""
        )
        self.muteToggled.emit(self.track_index, self._mute_active)

    def _on_solo(self, checked: bool) -> None:
        self._solo_active = bool(checked)
        self.btn_solo.setChecked(self._solo_active)
        self.btn_solo.setStyleSheet(
            "background:#3a2a1a; color:#ff9900; border-color:#ff9900;"
            if self._solo_active else ""
        )
        self.soloToggled.emit(self.track_index, self._solo_active)

    def set_mute(self, mute: bool) -> None:
        if self._mute_active != mute:
            self.btn_mute.setChecked(mute)
            self._on_mute(mute)

    def set_solo(self, solo: bool) -> None:
        if self._solo_active != solo:
            self.btn_solo.setChecked(solo)
            self._on_solo(solo)

    # ----------------------------------------------------------------- source type --
    def _on_mode_toggled(self, checked: bool) -> None:
        source_type = "tb303" if checked else "wav"
        self.btn_mode.setText("TB-303" if checked else "WAV")
        self.sourceTypeChanged.emit(self.track_index, source_type)

    def set_source_type(self, source_type: str) -> None:
        is_tb303 = source_type == "tb303"
        if self.btn_mode.isChecked() != is_tb303:
            self.btn_mode.setChecked(is_tb303)
            self.btn_mode.setText("TB-303" if is_tb303 else "WAV")

    def source_type(self) -> str:
        return "tb303" if self.btn_mode.isChecked() else "wav"

    # ----------------------------------------------------------------- sample --
    def set_sample(self, path: str, name: str) -> None:
        self._file_path = path
        display = name if name else os.path.basename(path)
        self.lbl_name.setText(display)
        self.lbl_name.setToolTip(path)
        self.sampleLoaded.emit(self.track_index, display)

    def clear_sample(self) -> None:
        self._file_path = ""
        self.lbl_name.setText(f"Track {self.track_index + 1}")
        self.lbl_name.setToolTip("")

    # ----------------------------------------------------------------- preview flash
    def set_preview_lit(self, active: bool) -> None:
        """Green border around the Preview button when the track's sample fires."""
        if active:
            self.btn_prev.setStyleSheet(
                "QPushButton { background:#2a2a2a; color:#00ff00; border:2px solid #00ff00; "
                "border-radius:4px; padding:2px; font-size:11px; font-weight:bold; }"
                "QPushButton:hover { border-color:#66ff66; }"
            )
        else:
            self.btn_prev.setStyleSheet("")

    # ----------------------------------------------------------------- knobs --
    def set_volume(self, v: float) -> None:
        self.knob_vol.setValue(v)

    def set_pan(self, v: float) -> None:
        self.knob_pan.setValue(v)


def _step_style(programmed: bool, playhead: bool = False, strong_beat: bool = False) -> str:
    if playhead:
        # текущий шаг проигрывания — зелёный, рамка ярче
        return (
            "QPushButton { background:#00aa00; color:#000; border:2px solid #00ff00; "
            "border-radius:3px; font-weight:bold; font-size:10px; }"
        )
    if programmed:
        base_bg = STRONG_BEAT_BG if strong_beat else WEAK_BEAT_BG
        return (
            f"QPushButton {{ background:{base_bg}; color:#00e5ff; border:1px solid #00e5ff; "
            f"border-radius:3px; font-weight:bold; font-size:10px; }}"
            f"QPushButton:checked {{ background:{base_bg}; color:#00e5ff; border-color:#00e5ff; }}"
        )
    return (
        f"QPushButton {{ background:{STRONG_BEAT_BG if strong_beat else WEAK_BEAT_BG}; color:#555; "
        f"border:1px solid #333; border-radius:3px; font-size:10px; }}"
        f"QPushButton:checked {{ background:{STRONG_BEAT_BG if strong_beat else WEAK_BEAT_BG}; "
        f"color:#00e5ff; border-color:#00e5ff; }}"
    )
