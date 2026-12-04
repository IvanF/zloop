# Copyright (c) 2024 Ivan Feofilaktov <ivan@feofilaktov.ru>
# SPDX-License-Identifier: MIT

"""Step sequencer timing and track triggering.

Runs a high-resolution timing thread that steps through a pattern at the global
BPM and triggers tracks via the audio engine.

Timing formula (per requirement):
    interval_ms = (60 / BPM) * (4 / resolution)
  where resolution = steps per bar (default 16, i.e. 16th notes over 4 beats).

Threading
---------
The timing loop runs in a plain Python thread. Step changes and triggers are
emitted as PyQt signals so connected GUI slots run on the main (GUI) thread
via queued connections -- Qt widgets are never touched from this thread.
"""

from __future__ import annotations

import threading
import time

from PyQt6.QtCore import QObject, pyqtSignal

from audio_engine import AudioEngine


class Sequencer(QObject):
    stepChanged = pyqtSignal(int)        # emitted with the new step index (-1 on stop)
    trackTriggered = pyqtSignal(int)     # emitted with track index when a step fires

    def __init__(
        self,
        engine: AudioEngine,
        num_tracks: int = 32,
        steps: int = 16,
        bpm: float = 120.0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self.num_tracks = num_tracks
        self.steps = max(1, steps)
        self._bpm = max(1.0, min(300.0, float(bpm)))
        self._running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._current_step = -1
        self._step_tick = 0
        self.loop = True
        # pattern[track][step] -> bool
        self.pattern = [[False] * self.steps for _ in range(num_tracks)]

    # ---- BPM ----
    @property
    def bpm(self) -> float:
        with self._lock:
            return self._bpm

    def set_bpm(self, bpm: float) -> None:
        bpm = max(1.0, min(300.0, float(bpm)))
        with self._lock:
            self._bpm = bpm

    def interval_ms(self) -> float:
        with self._lock:
            bpm = self._bpm
        return (60.0 / bpm) * (4.0 / self.steps) * 1000.0

    @property
    def current_step(self) -> int:
        with self._lock:
            return self._current_step

    @property
    def step_tick(self) -> int:
        with self._lock:
            return self._step_tick

    def state(self) -> tuple[int, int, float]:
        """Atomic snapshot of (step_tick, current_step, bpm)."""
        with self._lock:
            return (self._step_tick, self._current_step, self._bpm)

    # ---- pattern ----
    def set_step(self, track: int, step: int, active: bool) -> None:
        with self._lock:
            self.pattern[track][step] = bool(active)

    def get_step(self, track: int, step: int) -> bool:
        with self._lock:
            return bool(self.pattern[track][step])

    def clear_pattern(self) -> None:
        with self._lock:
            for t in range(self.num_tracks):
                for s in range(self.steps):
                    self.pattern[t][s] = False

    def add_step(self, count: int = 1) -> None:
        """Добавить count шагов к паттерну всех треков (в конец)."""
        count = max(0, count)
        if count == 0:
            return
        self.steps += count
        with self._lock:
            for row in self.pattern:
                row.extend([False] * count)
            if self._current_step >= self.steps:
                self._current_step = self.steps - 1

    def remove_step(self, count: int = 1) -> None:
        """Убрать count шагов с конца паттерна (оставить не менее 1)."""
        count = max(0, count)
        if count == 0 or self.steps <= 1:
            return
        count = min(count, self.steps - 1)
        self.steps -= count
        with self._lock:
            for row in self.pattern:
                del row[-count:]
            if self._current_step >= self.steps:
                self._current_step = self.steps - 1

    # ---- transport ----
    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._current_step = -1
        self._thread = threading.Thread(target=self._run, name="sequencer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._lock:
            self._current_step = -1
        self.stepChanged.emit(-1)

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    # ---- timing loop ----
    def _run(self) -> None:
        while True:
            with self._lock:
                running = self._running
            if not running:
                break

            t0 = time.monotonic()
            with self._lock:
                if self._current_step < 0:
                    self._current_step = 0
                else:
                    if self.loop and self._current_step + 1 >= self.steps:
                        self._current_step = 0
                    elif self._current_step + 1 >= self.steps:
                        # Reached the end without looping: stop playback.
                        self._running = False
                        self._current_step = -1
                    else:
                        self._current_step = (self._current_step + 1) % self.steps
                step = self._current_step
                self._step_tick += 1
                tick = self._step_tick

            # fire triggers for this step
            with self._lock:
                pat = [row[:] for row in self.pattern]
            for track in range(self.num_tracks):
                if pat[track][step]:
                    src = self.engine.source(track)
                    # TB-303 sources need explicit trigger_step
                    if hasattr(src, "trigger_step"):
                        src.trigger_step(step)
                    else:
                        self.engine.trigger(track)
                    self.trackTriggered.emit(track)

            self.stepChanged.emit(step)

            interval = self.interval_ms() / 1000.0
            elapsed = time.monotonic() - t0
            remaining = interval - elapsed
            if remaining > 0:
                time.sleep(remaining)
            # if we fell behind, continue immediately (no catch-up skip)

    # ---- convenience for UI ----
    def toggle_step(self, track: int, step: int) -> bool:
        cur = self.get_step(track, step)
        self.set_step(track, step, not cur)
        return not cur
