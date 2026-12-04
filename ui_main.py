# Copyright (c) 2024 Ivan Feofilaktov <ivan@feofilaktov.ru>
# SPDX-License-Identifier: MIT

"""Main window: master control panel + scrollable track grid (dark industrial).

All sequencer-driven UI updates arrive via PyQt signals emitted from the
sequencer's timing thread and auto-queued to the GUI thread, so Qt widgets are
never touched from a non-GUI thread.  WAV loading is offloaded to a worker
thread so the GUI never blocks while decoding/resampling a file.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

from PyQt6.QtCore import QThread, QTimer, pyqtSignal, Qt
from PyQt6.QtGui import QPalette, QColor
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from audio_engine import AudioEngine
from sequencer import Sequencer
from tb303_engine import TB303Params
from ui.track_row import TrackRow, DEFAULT_STEP_COUNT
from ui.tb303_panel import TB303Panel

TRACK_COUNT = 32


class _StepIndicator(QLabel):
    """Lit LED showing the current sequencer step."""

    def __init__(self, steps: int, parent=None) -> None:
        super().__init__(parent)
        self.steps = steps
        self.current = -1
        self.setFixedSize(24, 24)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("color:#e0e0e0; font-size:11px; font-weight:bold;")
        self._update()

    def set_step(self, step: int) -> None:
        self.current = step
        self._update()

    def _update(self) -> None:
        if self.current >= 0:
            self.setText(str(self.current + 1))
            self.setStyleSheet(
                "background:#00e5ff; color:#000; border-radius:12px; "
                "font-weight:bold; font-size:11px;"
            )
        else:
            self.setText("–")
            self.setStyleSheet(
                "background:#232323; color:#555; border-radius:12px; "
                "font-size:11px;"
            )


class SampleLoader(QThread):
    """Worker thread that decodes/resamples a WAV into the engine without
    blocking the GUI."""

    loaded = pyqtSignal(int, str, str)   # track_index, path, display_name
    error = pyqtSignal(int, str)         # track_index, message

    def __init__(self, engine: AudioEngine, track_index: int, path: str,
                 parent=None) -> None:
        super().__init__(parent)
        self.engine = engine
        self.track_index = track_index
        self.path = path

    def run(self) -> None:
        try:
            self.engine.set_track_sample(
                self.track_index, self.path, os.path.basename(self.path)
            )
        except Exception as exc:  # noqa: BLE001
            self.error.emit(self.track_index, str(exc))
            return
        self.loaded.emit(self.track_index, self.path, os.path.basename(self.path))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("zloop v0.1")
        self.resize(1100, 700)

        self.engine = AudioEngine(sample_rate=44100, channels=2, block_frames=512)
        self.step_count = DEFAULT_STEP_COUNT
        self.sequencer = Sequencer(
            self.engine, num_tracks=TRACK_COUNT, steps=self.step_count, bpm=120.0,
            parent=self,
        )
        self.engine.set_sequencer(self.sequencer)
        self.engine.start()

        self.track_rows: list[TrackRow] = []
        self._loaders: list[SampleLoader] = []
        self._preview_flash: QTimer | None = None
        self._preview_flash_track: int = -1
        self.tb303_panel: Optional[TB303Panel] = None

        self._build_ui()
        self._apply_theme()
        self._wire_signals()

        if not self.engine.available:
            self.statusBar().showMessage(
                "ALSA/aplay not available -- running in silent mode "
                "(no audio output).", 0
            )

    # ------------------------------------------------------------------ build
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ---- master control ----
        master = QWidget()
        master.setFixedHeight(86)
        master.setStyleSheet(
            "QWidget#master { background:#252525; border:1px solid #444; border-radius:6px; }"
        )
        master.setObjectName("master")
        m = QHBoxLayout(master)
        m.setContentsMargins(12, 8, 12, 8)
        m.setSpacing(16)

        self.lbl_title = QLabel("ZLOOP v0.1")
        self.lbl_title.setStyleSheet(
            "color:#00e5ff; font-weight:bold; font-size:13px; letter-spacing:2px;"
        )
        m.addWidget(self.lbl_title)

        m.addSpacing(20)

        m.addWidget(QLabel("BPM"))
        self.spin_bpm = QSpinBox()
        self.spin_bpm.setRange(60, 200)
        self.spin_bpm.setValue(120)
        self.spin_bpm.setFixedWidth(64)
        self.spin_bpm.setStyleSheet(
            "QSpinBox { background:#1a1a1a; color:#e0e0e0; border:1px solid #555; padding:2px; }"
        )
        self.spin_bpm.valueChanged.connect(self._on_bpm)
        m.addWidget(self.spin_bpm)

        self.edit_bpm = QSpinBox()
        self.edit_bpm.setRange(60, 200)
        self.edit_bpm.setValue(120)
        self.edit_bpm.setFixedWidth(64)
        self.edit_bpm.setStyleSheet(self.spin_bpm.styleSheet())
        self.edit_bpm.editingFinished.connect(self._on_bpm_text)
        m.addWidget(self.edit_bpm)

        m.addSpacing(24)

        self.btn_play = QPushButton("Play")
        self.btn_play.setFixedWidth(72)
        self.btn_play.setStyleSheet(_btn_style("#00e5ff"))
        self.btn_play.clicked.connect(self._on_play)
        m.addWidget(self.btn_play)

        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setFixedWidth(72)
        self.btn_stop.setStyleSheet(_btn_style("#ff5555"))
        self.btn_stop.clicked.connect(self._on_stop)
        m.addWidget(self.btn_stop)

        self.btn_loop = QPushButton("Loop")
        self.btn_loop.setCheckable(True)
        self.btn_loop.setChecked(True)
        self.btn_loop.setFixedWidth(72)
        self.btn_loop.setStyleSheet(_btn_style("#00e5ff", checkable=True))
        self.btn_loop.toggled.connect(self._on_loop)
        m.addWidget(self.btn_loop)

        m.addSpacing(10)

        self.btn_test = QPushButton("Test")
        self.btn_test.setFixedWidth(62)
        self.btn_test.setStyleSheet(_btn_style("#ffd700"))
        self.btn_test.setToolTip("Play a test tone to verify audio output")
        self.btn_test.clicked.connect(self._on_test_tone)
        m.addWidget(self.btn_test)

        m.addSpacing(24)

        self.lbl_step = QLabel("STEP: –")
        self.lbl_step.setStyleSheet(
            "color:#e0e0e0; font-weight:bold; font-size:12px;"
        )
        m.addWidget(self.lbl_step)

        self.step_ind = _StepIndicator(self.step_count)
        m.addWidget(self.step_ind)

        m.addStretch(1)
        root.addWidget(master)

        # ---- track area (scrollable) ----
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet(
            "QScrollArea { background:#1a1a1a; border:1px solid #333; border-radius:4px; }"
        )

        track_container = QWidget()
        self.track_layout = QVBoxLayout(track_container)
        self.track_layout.setContentsMargins(6, 6, 6, 6)
        self.track_layout.setSpacing(2)

        for i in range(TRACK_COUNT):
            row = TrackRow(i, steps=self.step_count)
            self.track_rows.append(row)
            self.track_layout.addWidget(row)

        self.track_layout.addStretch(1)
        # ---- step count controls (+ / -) ----
        step_bar = QWidget()
        step_bar.setFixedHeight(32)
        step_lay = QHBoxLayout(step_bar)
        step_lay.setContentsMargins(6, 4, 6, 4)
        step_lay.setSpacing(6)

        self.btn_add_step = QPushButton("+")
        self.btn_add_step.setFixedSize(30, 24)
        self.btn_add_step.setStyleSheet(
            "QPushButton { background:#00e5ff; color:#000; border:1px solid #00e5ff; "
            "border-radius:4px; font-weight:bold; font-size:16px; }"
            "QPushButton:hover { background:#33ffff; }"
        )
        self.btn_add_step.clicked.connect(self._on_add_step)
        step_lay.addWidget(self.btn_add_step)

        self.btn_remove_step = QPushButton("−")
        self.btn_remove_step.setFixedSize(30, 24)
        self.btn_remove_step.setStyleSheet(
            "QPushButton { background:#ff5555; color:#fff; border:1px solid #ff5555; "
            "border-radius:4px; font-weight:bold; font-size:16px; }"
            "QPushButton:hover { background:#ff7777; }"
        )
        self.btn_remove_step.setVisible(False)
        self.btn_remove_step.clicked.connect(self._on_remove_step)
        step_lay.addWidget(self.btn_remove_step)

        step_lay.addStretch(1)
        root.addWidget(step_bar)

        self.scroll.setWidget(track_container)
        root.addWidget(self.scroll, stretch=1)

        # ---- TB-303 panel (collapsible, bottom) ----
        self.tb303_panel = TB303Panel(self.step_count)
        self.tb303_panel.setFixedHeight(230)
        self.tb303_panel.setVisible(False)
        self.tb303_panel.paramsChanged.connect(self._on_tb303_params_changed)
        self.tb303_panel.patternChanged.connect(self._on_tb303_pattern_changed)
        self.tb303_panel.trackChanged.connect(self._on_tb303_track_changed)
        root.addWidget(self.tb303_panel)

    def _apply_theme(self) -> None:
        pal = QPalette()
        pal.setColor(QPalette.ColorRole.Window, QColor("#1a1a1a"))
        pal.setColor(QPalette.ColorRole.WindowText, QColor("#e0e0e0"))
        pal.setColor(QPalette.ColorRole.Base, QColor("#121212"))
        pal.setColor(QPalette.ColorRole.Text, QColor("#e0e0e0"))
        self.setPalette(pal)
        self.setStyleSheet(
            "QMainWindow { background:#1a1a1a; }"
            "QScrollBar:vertical { background:#1a1a1a; width:12px; margin:0; }"
            "QScrollBar::handle:vertical { background:#444; border-radius:6px; min-height:40px; }"
            "QScrollBar::handle:vertical:hover { background:#5a5a5a; }"
        )

    def _wire_signals(self) -> None:
        # Sequencer lives in the GUI thread (created here); its timing loop runs
        # in a Python thread and emits these signals, which Qt auto-queues to
        # the GUI thread -- slots below run on the GUI thread.
        self.sequencer.stepChanged.connect(self._on_sequencer_step)
        self.sequencer.trackTriggered.connect(self._on_sequencer_trigger)
        for row in self.track_rows:
            row.loadRequested.connect(self._on_load_wav)
            row.volumeChanged.connect(self._on_volume)
            row.panChanged.connect(self._on_pan)
            row.muteToggled.connect(self._on_mute)
            row.soloToggled.connect(self._on_solo)
            row.previewRequested.connect(self.engine.trigger)
            row.stepToggled.connect(self.sequencer.set_step)
            row.sampleCleared.connect(self._on_sample_cleared)
            row.sourceTypeChanged.connect(self._on_source_type_changed)

    # ----------------------------------------------------------------- master
    def _on_bpm(self, value: int) -> None:
        self.edit_bpm.blockSignals(True)
        self.edit_bpm.setValue(value)
        self.edit_bpm.blockSignals(False)
        self.sequencer.set_bpm(float(value))

    def _on_bpm_text(self) -> None:
        val = self.edit_bpm.value()
        self.spin_bpm.blockSignals(True)
        self.spin_bpm.setValue(val)
        self.spin_bpm.blockSignals(False)
        self.sequencer.set_bpm(float(val))

    def _on_play(self) -> None:
        self.sequencer.start()

    def _on_stop(self) -> None:
        self.sequencer.stop()
        self._clear_preview_lit()

    def _on_loop(self, checked: bool) -> None:
        self.sequencer.loop = bool(checked)

    def _on_test_tone(self) -> None:
        ok = self.engine.play_test_tone()
        if ok:
            self.statusBar().showMessage("Test tone played (880 Hz)", 3000)
        else:
            self.statusBar().showMessage(
                "Test tone failed — ALSA/aplay may not be available", 3000
            )

    # ----------------------------------------------------------------- step count
    def _on_add_step(self) -> None:
        self._set_step_count(self.step_count + 1)

    def _on_remove_step(self) -> None:
        if self.step_count > 1:
            self._set_step_count(self.step_count - 1)

    def _set_step_count(self, new_count: int) -> None:
        """Изменить количество шагов у всех треков и в секвенсоре."""
        if new_count < 1:
            return
        delta = new_count - self.step_count
        if delta == 0:
            return
        if delta > 0:
            self.sequencer.add_step(delta)
            for row in self.track_rows:
                row.add_steps(delta)
        else:
            self.sequencer.remove_step(-delta)
            for row in self.track_rows:
                row.remove_steps(-delta)
        self.step_count = new_count
        self.btn_remove_step.setVisible(self.step_count > 16)
        self.engine.set_steps(self.step_count)
        self.tb303_panel.set_steps(self.step_count)
        # обновить подсветку текущего шага под новую сетку
        cur = self.sequencer.current_step
        self._on_sequencer_step(cur if cur >= 0 else -1)

    # ----------------------------------------------------------------- tracks
    def _on_load_wav(self, track_index: int) -> None:
        if self.track_rows[track_index].source_type() == "tb303":
            self.statusBar().showMessage(
                f"Track {track_index + 1}: switch to WAV mode first", 3000
            )
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Load WAV for Track {track_index + 1}",
            "",
            "WAV files (*.wav *.WAV);;All files (*)",
        )
        if not path:
            return
        row = self.track_rows[track_index]
        row.btn_load.setEnabled(False)
        loader = SampleLoader(self.engine, track_index, path, parent=self)
        loader.loaded.connect(self._on_loader_loaded)
        loader.error.connect(self._on_loader_error)
        loader.finished.connect(lambda: self._loader_finished(loader, track_index))
        self._loaders.append(loader)
        loader.start()

    def _on_loader_loaded(self, track_index: int, path: str, name: str) -> None:
        self.track_rows[track_index].set_sample(path, name)
        self.statusBar().showMessage(f"Track {track_index + 1}: {name} loaded", 3000)

    def _on_loader_error(self, track_index: int, message: str) -> None:
        self._show_error(f"Failed to load WAV for track {track_index + 1}:\n{message}")

    def _loader_finished(self, loader: SampleLoader, track_index: int) -> None:
        self.track_rows[track_index].btn_load.setEnabled(True)
        if loader in self._loaders:
            self._loaders.remove(loader)
        loader.deleteLater()

    def _on_sample_cleared(self, track_index: int) -> None:
        self.engine.clear_track(track_index)
        self.track_rows[track_index].clear_sample()
        self.statusBar().showMessage(f"Track {track_index + 1}: sample cleared", 3000)

    def _on_source_type_changed(self, track_index: int, source_type: str) -> None:
        self.engine.set_source_type(track_index, source_type)
        # Refresh TB-303 track list for the panel
        tb303_tracks = [
            i for i in range(TRACK_COUNT)
            if self.track_rows[i].source_type() == "tb303"
        ]
        self.tb303_panel.set_tracks(tb303_tracks)
        self.tb303_panel.setVisible(len(tb303_tracks) > 0)
        # When switching TO tb303, populate panel with the synth's current state
        if source_type == "tb303":
            src = self.engine.source(track_index)
            if hasattr(src, "synth"):
                self.tb303_panel.set_params(src.synth.params)
                self.tb303_panel.set_pattern(list(src.synth.pattern))
            self.statusBar().showMessage(
                f"Track {track_index + 1}: TB-303 synth mode", 3000
            )
        else:
            self.statusBar().showMessage(
                f"Track {track_index + 1}: WAV sampler mode", 3000
            )

    def _on_tb303_params_changed(self, params: TB303Params) -> None:
        ti = self.tb303_panel.track_index()
        if ti >= 0:
            src = self.engine.source(ti)
            if hasattr(src, "set_params"):
                src.set_params(params)

    def _on_tb303_pattern_changed(self, track_index: int, steps: list) -> None:
        ti = self.tb303_panel.track_index()
        if ti >= 0:
            src = self.engine.source(ti)
            if hasattr(src, "set_pattern"):
                for i, step in enumerate(steps):
                    src.set_pattern(i, step)

    def _on_tb303_track_changed(self, track_index: int) -> None:
        """Load the selected track's synth state into the panel."""
        if track_index >= 0:
            src = self.engine.source(track_index)
            if hasattr(src, "synth"):
                self.tb303_panel.set_params(src.synth.params)
                self.tb303_panel.set_pattern(list(src.synth.pattern))


    def _on_volume(self, track_index: int, value: float) -> None:
        self.engine.set_volume(track_index, value)

    def _on_pan(self, track_index: int, value: float) -> None:
        self.engine.set_pan(track_index, value)

    def _on_mute(self, track_index: int, mute: bool) -> None:
        self.engine.set_mute(track_index, mute)

    def _on_solo(self, track_index: int, solo: bool) -> None:
        if solo:
            # solo is exclusive: clear all other solos
            for i, row in enumerate(self.track_rows):
                if i != track_index:
                    row.set_solo(False)
                    self.engine.set_solo(i, False)
        self.engine.set_solo(track_index, solo)

    # ----------------------------------------------------------------- sequencer
    def _on_sequencer_step(self, step: int) -> None:
        """Runs on the GUI thread (queued connection)."""
        self.step_ind.set_step(step)
        self.lbl_step.setText(f"STEP: {step + 1}" if step >= 0 else "STEP: –")
        if step >= 0:
            for row in self.track_rows:
                for s in range(self.step_count):
                    programmed = self.sequencer.get_step(row.track_index, s)
                    row.set_step_lit(s, (s == step) and programmed)

    def _on_sequencer_trigger(self, track_index: int) -> None:
        """Runs on the GUI thread (queued connection). Flash the track's Preview
        button with a green border while its sample fires."""
        self._clear_preview_lit()
        row = self.track_rows[track_index]
        row.set_preview_lit(True)
        self._preview_flash_track = track_index
        if self._preview_flash is None:
            self._preview_flash = QTimer(self)
            self._preview_flash.setSingleShot(True)
            self._preview_flash.timeout.connect(self._clear_preview_lit)
        self._preview_flash.start(150)

    def _clear_preview_lit(self) -> None:
        if self._preview_flash_track >= 0:
            self.track_rows[self._preview_flash_track].set_preview_lit(False)
            self._preview_flash_track = -1
        if self._preview_flash is not None:
            self._preview_flash.stop()

    # ----------------------------------------------------------------- misc --
    def _show_error(self, message: str) -> None:
        QMessageBox.critical(self, "Error", message)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.sequencer.stop()
        self.engine.close()
        event.accept()


def _btn_style(accent: str, checkable: bool = False) -> str:
    base = (
        f"QPushButton {{ background:#222; color:{accent}; border:1px solid {accent}; "
        f"border-radius:4px; padding:4px 8px; font-weight:bold; }}"
        f"QPushButton:hover {{ background:#333; }}"
    )
    if checkable:
        base += f"QPushButton:checked {{ background:{accent}; color:#000; }}"
    return base


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
