# Copyright (c) 2024 Ivan Feofilaktov <ivan@feofilaktov.ru>
# SPDX-License-Identifier: MIT

"""Roland TB-303 bass synthesizer DSP engine.

Mono-phonic acid synth with:
* VCO: Saw / Square with PolyBLEP anti-aliasing
* VCF: 4-pole ZDF low-pass ladder with tanh feedback saturation
* VCA + Amp / Filter envelopes with Accent
* Slide (portamento, legato)
* Tanh overdrive / distortion

Block-oriented, real-time safe.  Mono float32 output; the mixer sums to stereo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Literal

import numpy as np


@dataclass
class Step303:
    active: bool = False
    note: int = 36  # MIDI note (36 = C2)
    accent: bool = False
    slide: bool = False


@dataclass
class TB303Params:
    waveform: Literal["saw", "square"] = "saw"
    tuning: float = 0.0  # Semitones (-12.0 .. +12.0)
    cutoff: float = 400.0  # Hz (20.0 .. 18000.0)
    resonance: float = 0.5  # 0.0 .. 0.98
    env_mod: float = 0.5  # 0.0 .. 1.0
    decay: float = 0.3  # Seconds (0.03 .. 2.0)
    accent: float = 0.5  # 0.0 .. 1.0
    distortion: float = 0.0  # 0.0 .. 1.0


class TB303Synthesizer:
    """DSP-движок эмулятора Roland TB-303.

    Оптимизирован для поблочной генерации аудио в реальном времени.
    """

    def __init__(self, sample_rate: int = 44100, steps: int = 16) -> None:
        self.sr = int(sample_rate)
        self.params = TB303Params()
        self.steps = max(1, steps)
        self.pattern: List[Step303] = [Step303() for _ in range(self.steps)]

        # Default acid bass pattern
        default_notes = [36, 36, 48, 36, 39, 36, 46, 36, 36, 36, 48, 36, 41, 43, 39, 38]
        default_accents = [1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1]
        default_slides = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0]
        for i in range(self.steps):
            self.pattern[i] = Step303(
                active=True,
                note=default_notes[i % len(default_notes)],
                accent=bool(default_accents[i % len(default_accents)]),
                slide=bool(default_slides[i % len(default_slides)]),
            )

        # DSP state
        self.phase: float = 0.0
        self.current_freq: float = 65.41
        self.target_freq: float = 65.41

        # 4-pole ladder filter state
        self.s0: float = 0.0
        self.s1: float = 0.0
        self.s2: float = 0.0
        self.s3: float = 0.0

        # Envelope state
        self.amp_env: float = 0.0
        self.filter_env: float = 0.0
        self.gate_open: bool = False
        self.current_accent_boost: float = 0.0

    # ------------------------------------------------------------------ util --
    @staticmethod
    def midi_to_freq(midi_note: float) -> float:
        return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))

    @staticmethod
    def poly_blep(t: float, dt: float) -> float:
        """Сглаживание разрывов волны для подавления алиасинга (одно сэмпл)."""
        if t < dt:
            t /= dt
            return t + t - t * t - 1.0
        if t > 1.0 - dt:
            t = (t - 1.0) / dt
            return t * t + t + t + 1.0
        return 0.0

    # -------------------------------------------------------------- sequencer --
    def trigger_step(self, step_index: int) -> None:
        """Вызывается секвенсором при переходе на новый 16-й шаг."""
        step = self.pattern[step_index % self.steps]
        if not step.active:
            self.gate_open = False
            return

        effective_note = step.note + self.params.tuning
        self.target_freq = self.midi_to_freq(effective_note)

        prev_step = self.pattern[(step_index - 1) % self.steps]
        if not (
            prev_step.active and prev_step.slide and self.gate_open
        ):
            # Новая артикуляция: сброс огибающих и прыжок на ноту
            self.current_freq = self.target_freq
            self.filter_env = 1.0
            self.amp_env = 1.0
            self.current_accent_boost = self.params.accent if step.accent else 0.0
        else:
            # Легато (slide): огибающая не перезапускается, обновляем только акцент
            if step.accent:
                self.current_accent_boost = max(
                    self.current_accent_boost, self.params.accent
                )

        self.gate_open = True

    # ------------------------------------------------------------- audio block --
    def process_block(self, num_frames: int) -> np.ndarray:
        """Генерирует блок аудиосемплов (mono float32, диапазон [-1, 1]).

        Vectorized with NumPy wherever possible.  Only the inherently-recursive
        4-pole ladder filter remains in a tight Python loop with local-variable
        caching for real-time safety.
        """
        out = np.zeros(num_frames, dtype=np.float32)
        if num_frames == 0:
            return out

        sr = float(self.sr)
        n = np.arange(num_frames, dtype=np.float64)

        # --- 1. Портаменто (экспоненциальное приближение к целевой частоте) ---
        slide_coeff = 1.0 - math.exp(-1.0 / (0.060 * self.sr))
        freq_diff = self.target_freq - self.current_freq
        freqs = self.target_freq - freq_diff * ((1.0 - slide_coeff) ** n)
        self.current_freq = float(freqs[-1])

        # --- 2. Накопление фазы (векторизовано) ---
        dt = np.clip(freqs / sr, 0.0, 0.45)
        phase_raw = np.cumsum(dt) + self.phase
        phases = np.mod(phase_raw, 1.0)
        self.phase = float(phases[-1])

        # --- 3. VCO с PolyBLEP (векторизовано) ---
        if self.params.waveform == "saw":
            osc = 2.0 * phases - 1.0
            osc = osc - self._poly_blep_block(phases, dt)
        else:  # square
            osc = np.where(phases < 0.5, 1.0, -1.0)
            osc = osc + self._poly_blep_block(phases, dt)
            p2 = np.mod(phases + 0.5, 1.0)
            osc = osc - self._poly_blep_block(p2, dt)

        # --- 4. Огибающие (замкнутая форма экспоненты) ---
        amp_release = math.exp(-1.0 / (0.015 * self.sr))
        if self.gate_open:
            # атака: amp_env += (1 - amp_env) * 0.05  ->  1 - (1-env) * 0.95^n
            amp_env = 1.0 - (1.0 - self.amp_env) * (0.95 ** n)
        else:
            amp_env = self.amp_env * (amp_release ** n)
        self.amp_env = float(amp_env[-1])

        effective_decay = max(
            0.02,
            self.params.decay * (1.0 - 0.5 * self.current_accent_boost),
        )
        filter_decay_coeff = math.exp(-1.0 / (effective_decay * self.sr))
        filter_env = self.filter_env * (filter_decay_coeff ** n)
        self.filter_env = float(filter_env[-1])

        # --- 5. 4-полюсный резонансный фильтр (лестница, рекурсивный цикл) ---
        res_feedback = self.params.resonance * 4.0
        drive = 1.0 + self.params.distortion * 8.0
        tanh_drive = math.tanh(drive)

        s0, s1, s2, s3 = self.s0, self.s1, self.s2, self.s3
        tanh = math.tanh
        sin = math.sin
        pi = math.pi
        env_mod = self.params.env_mod
        accent_boost = self.current_accent_boost
        cutoff_base = self.params.cutoff

        for i in range(num_frames):
            mod_amount = (env_mod + accent_boost * 0.6) * filter_env[i]
            cutoff_hz = cutoff_base * (2.0 ** (mod_amount * 4.5))
            if cutoff_hz < 20.0:
                cutoff_hz = 20.0
            elif cutoff_hz > sr * 0.42:
                cutoff_hz = sr * 0.42
            f = 2.0 * sin(pi * cutoff_hz / sr)
            if f > 0.95:
                f = 0.95

            fb = res_feedback * tanh(s3)
            inp = osc[i] - fb
            s0 += f * (tanh(inp) - s0)
            s1 += f * (s0 - s1)
            s2 += f * (s1 - s2)
            s3 += f * (s2 - s3)

            # Защита от денормалов / NaN
            if s0 != s0 or abs(s0) > 4.0:
                s0 = 0.0
            if s1 != s1 or abs(s1) > 4.0:
                s1 = 0.0
            if s2 != s2 or abs(s2) > 4.0:
                s2 = 0.0
            if s3 != s3 or abs(s3) > 4.0:
                s3 = 0.0

            # --- 6. VCA + Accent + Overdrive ---
            gain = amp_env[i] * (1.0 + accent_boost * 0.7)
            sample = s3 * gain
            if self.params.distortion > 0.001:
                sample = tanh(sample * drive) / tanh_drive
            out[i] = np.float32(sample * 0.6)

        self.s0, self.s1, self.s2, self.s3 = s0, s1, s2, s3
        return out

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _poly_blep_block(phases: np.ndarray, dt: np.ndarray) -> np.ndarray:
        """PolyBLEP анти-алиасинг для всего блока сразу."""
        blep = np.zeros_like(phases)

        mask_lt = phases < dt
        if np.any(mask_lt):
            t = phases[mask_lt] / dt[mask_lt]
            blep[mask_lt] = t + t - t * t - 1.0

        mask_gt = phases > 1.0 - dt
        if np.any(mask_gt):
            t = (phases[mask_gt] - 1.0) / dt[mask_gt]
            blep[mask_gt] = t * t + t + t + 1.0

        return blep
