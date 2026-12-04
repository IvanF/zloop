# Copyright (c) 2024 Ivan Feofilaktov <ivan@feofilaktov.ru>
# SPDX-License-Identifier: MIT

"""Low-latency real-time audio mixer engine.

Backend: ALSA via the ``aplay`` command-line player (raw PCM mode on stdin).

Architecture
------------
* Each of the 32 tracks owns an ``AudioSource`` (WAV sampler or TB-303 synth).
* A mix thread runs at real-time pacing (one block every
  ``block_frames / sample_rate`` seconds), computes the stereo mix, and pushes
  S16_LE blocks to a bounded queue via non-blocking put.
* A dedicated writer thread drains the queue and writes to ``aplay``'s stdin.
  If the queue is full the block is dropped -- at real-time pacing this should
  not happen unless aplay is genuinely slower than real time.
"""

from __future__ import annotations

import abc
import math
import queue
import subprocess
import threading
import time
import wave
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from tb303_engine import TB303Synthesizer, TB303Params, Step303


# ---------------------------------------------------------------------------
# WAV loading helpers
# ---------------------------------------------------------------------------
def load_wav(path: str) -> tuple[np.ndarray, int]:
    """Load a WAV file into a float32 numpy array (n_frames, n_channels).

    Supports 8/16/24/32-bit PCM, mono or stereo, any rate.  Returns
    (samples, sample_rate) with samples in [-1.0, 1.0] float32.
    """
    with wave.open(path, "rb") as w:
        n_channels = w.getnchannels()
        samp_width = w.getsampwidth()
        frame_rate = w.getframerate()
        raw = w.readframes(w.getnframes())

    data = np.frombuffer(raw, dtype=np.uint8)

    if samp_width == 1:
        samples = (data.astype(np.float32) - 128.0) / 128.0
        samples = samples.reshape(-1, n_channels)
    elif samp_width == 2:
        samples = data.view(np.int16).astype(np.float32) / 32768.0
        samples = samples.reshape(-1, n_channels)
    elif samp_width == 3:
        stride = n_channels * 3
        if data.size % stride != 0:
            data = data[: data.size - (data.size % stride)]
        b = data.reshape(-1, n_channels, 3).astype(np.int32)
        v = b[:, :, 0] | (b[:, :, 1] << 8) | (b[:, :, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        samples = (v / 8388608.0).astype(np.float32)
    elif samp_width == 4:
        samples = data.view(np.int32).astype(np.float32) / 2147483648.0
        samples = samples.reshape(-1, n_channels)
    else:
        raise ValueError(f"Unsupported sample width: {samp_width}")

    return np.ascontiguousarray(samples, dtype=np.float32), int(frame_rate)


def downmix_to_stereo(samples: np.ndarray) -> np.ndarray:
    """Ensure output is (n, 2) float32 stereo."""
    if samples.ndim == 1:
        samples = np.column_stack([samples, samples])
    elif samples.shape[1] == 1:
        samples = np.column_stack([samples[:, 0], samples[:, 0]])
    elif samples.shape[1] > 2:
        samples = samples[:, :2].copy()
        if samples.shape[1] < 2:
            samples = np.column_stack([samples[:, 0], samples[:, 0]])
    return np.ascontiguousarray(samples, dtype=np.float32)


def resample(samples: np.ndarray, in_rate: int, out_rate: int) -> np.ndarray:
    """Linear-interpolation resample to out_rate (per channel)."""
    if in_rate == out_rate:
        return samples
    n_in = samples.shape[0]
    n_out = max(1, int(round(n_in * out_rate / in_rate)))
    x_old = np.arange(n_in, dtype=np.float32)
    x_new = np.linspace(0.0, n_in - 1, n_out, dtype=np.float32)
    if samples.ndim == 1:
        out = np.interp(x_new, x_old, samples).astype(np.float32)
    else:
        out = np.empty((n_out, samples.shape[1]), dtype=np.float32)
        for c in range(samples.shape[1]):
            out[:, c] = np.interp(x_new, x_old, samples[:, c])
    return np.ascontiguousarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# Voice (a single playing instance of a WAV sample)
# ---------------------------------------------------------------------------
@dataclass
class Voice:
    track: int = -1
    order: int = 0
    sample: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float32))
    pos: int = 0
    active: bool = True


# ---------------------------------------------------------------------------
# AudioSource ABC
# ---------------------------------------------------------------------------
class AudioSource(abc.ABC):
    """Polymorphic source of sound for one track.

    process_block must return a stereo float32 array of shape (num_frames, 2)
    with values in [-1.0, 1.0].  The mixer applies volume and pan.
    """

    @abc.abstractmethod
    def process_block(
        self, num_frames: int, bpm: float, step_triggered: bool, step_index: int
    ) -> np.ndarray:
        ...

    @abc.abstractmethod
    def reset(self) -> None:
        ...


# ---------------------------------------------------------------------------
# WAV sampler source
# ---------------------------------------------------------------------------
class WAVSource(AudioSource):
    """One-shot WAV sampler.  Voices play to completion; up to 32 simultaneous."""

    def __init__(self, sample_rate: int, max_voices: int = 32) -> None:
        self.sample_rate = sample_rate
        self.max_voices = max_voices
        self.sample: Optional[np.ndarray] = None  # (n, 2) float32 stereo
        self._voices: list[Voice] = []
        self._lock = threading.RLock()

    def load(self, samples: np.ndarray) -> None:
        samples = downmix_to_stereo(samples)
        samples = np.ascontiguousarray(samples, dtype=np.float32)
        with self._lock:
            self.sample = samples
            self._voices.clear()

    def clear(self) -> None:
        with self._lock:
            self.sample = None
            self._voices.clear()

    def trigger(self, track_index: int = -1, order: int = 0) -> None:
        with self._lock:
            if self.sample is None or self.sample.shape[0] == 0:
                return
            self._voices.append(Voice(track=track_index, order=order, sample=self.sample))

    def process_block(
        self, num_frames: int, bpm: float, step_triggered: bool, step_index: int
    ) -> np.ndarray:
        out = np.zeros((num_frames, 2), dtype=np.float32)
        with self._lock:
            voices = list(self._voices)
            still_active: list[Voice] = []
            for v in voices:
                if not v.active:
                    continue
                n = min(num_frames, v.sample.shape[0] - v.pos)
                if n <= 0:
                    continue
                out[:n, 0] += v.sample[v.pos : v.pos + n, 0]
                out[:n, 1] += v.sample[v.pos : v.pos + n, 1]
                v.pos += n
                if v.pos < v.sample.shape[0]:
                    v.active = True
                    still_active.append(v)
                else:
                    v.active = False
            self._voices = still_active
        return out

    def reset(self) -> None:
        with self._lock:
            self._voices.clear()


# ---------------------------------------------------------------------------
# TB-303 synth source
# ---------------------------------------------------------------------------
class TB303Source(AudioSource):
    """TB-303 synth source.  Generates continuous audio based on step triggers."""

    def __init__(self, sample_rate: int, steps: int = 16) -> None:
        self.sample_rate = sample_rate
        self.steps = max(1, steps)
        self.synth = TB303Synthesizer(sample_rate=sample_rate, steps=self.steps)
        self._lock = threading.RLock()

    def set_steps(self, steps: int) -> None:
        """Change the pattern length, preserving existing steps where possible."""
        steps = max(1, steps)
        with self._lock:
            if steps == self.steps:
                return
            old = self.synth.pattern
            self.steps = steps
            self.synth = TB303Synthesizer(sample_rate=self.sample_rate, steps=steps)
            # Carry over steps that still fit.
            for i in range(min(len(old), steps)):
                self.synth.pattern[i] = old[i]

    def set_pattern(self, step_index: int, step: Step303) -> None:
        with self._lock:
            self.synth.pattern[step_index % len(self.synth.pattern)] = step

    def set_params(self, params: TB303Params) -> None:
        with self._lock:
            self.synth.params = params

    def trigger_step(self, step_index: int) -> None:
        with self._lock:
            self.synth.trigger_step(step_index)

    def process_block(
        self, num_frames: int, bpm: float, step_triggered: bool, step_index: int
    ) -> np.ndarray:
        with self._lock:
            if step_triggered:
                self.synth.trigger_step(step_index)
            mono = self.synth.process_block(num_frames)
        # Mono -> stereo (center)
        stereo = np.column_stack([mono, mono]).astype(np.float32)
        return np.ascontiguousarray(stereo, dtype=np.float32)

    def reset(self) -> None:
        with self._lock:
            self.synth = TB303Synthesizer(
                sample_rate=self.sample_rate, steps=self.steps
            )


# ---------------------------------------------------------------------------
# Track state
# ---------------------------------------------------------------------------
@dataclass
class TrackState:
    index: int
    name: str = ""
    source_type: str = "wav"  # "wav" or "tb303"
    loaded: bool = False
    sample: Optional[np.ndarray] = None  # last loaded WAV (for reference)
    volume: float = 1.0  # 0..1
    pan: float = 0.0  # -1 (L) .. 1 (R)
    mute: bool = False
    solo: bool = False


# ---------------------------------------------------------------------------
# Audio engine
# ---------------------------------------------------------------------------
class AudioEngine:
    def __init__(
        self,
        sample_rate: int = 44100,
        channels: int = 2,
        block_frames: int = 512,
        max_voices: int = 32,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_frames = block_frames
        self.max_voices = max_voices
        self._steps = 16

        self._lock = threading.RLock()
        self._tracks: dict[int, TrackState] = {
            i: TrackState(index=i) for i in range(32)
        }
        self._sources: dict[int, AudioSource] = {}
        for i in range(32):
            self._sources[i] = WAVSource(sample_rate, max_voices)

        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._writer: Optional[threading.Thread] = None
        self._running = False
        self._started = False
        self._available = False
        self._write_queue: queue.Queue[bytes] = queue.Queue(maxsize=4)
        self._voice_counter = 0
        self._test_voices: list[Voice] = []

        self._sequencer = None  # set externally
        self._open_stream()

    # ---- sequencer link ----
    def set_sequencer(self, sequencer) -> None:
        self._sequencer = sequencer

    # ---- aplay stream ----
    def _open_stream(self) -> None:
        try:
            self._proc = subprocess.Popen(
                [
                    "aplay",
                    "-t", "raw",
                    "-f", "S16_LE",
                    "-c", str(self.channels),
                    "-r", str(self.sample_rate),
                    "--buffer-size=2048",
                    "--period-size=512",
                    "-",
                ],
                stdin=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            self._proc = None
        self._available = self._proc is not None and self._proc.stdin is not None

    @property
    def available(self) -> bool:
        return self._available

    def close(self) -> None:
        self.stop()
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    self._proc.kill()
                except OSError:
                    pass
            self._proc = None

    # ---- track / source management ----
    def set_source_type(self, index: int, source_type: str) -> None:
        with self._lock:
            self._tracks[index].source_type = source_type
            if source_type == "tb303":
                self._sources[index] = TB303Source(self.sample_rate, self._steps)
            else:
                self._sources[index] = WAVSource(self.sample_rate, self.max_voices)

    def set_steps(self, steps: int) -> None:
        """Change the step count for all TB-303 sources and record it."""
        steps = max(1, steps)
        with self._lock:
            if steps == self._steps:
                return
            self._steps = steps
            for src in self._sources.values():
                if isinstance(src, TB303Source):
                    src.set_steps(steps)

    def set_track_sample(self, index: int, path: str, name: str) -> None:
        samples, rate = load_wav(path)
        samples = downmix_to_stereo(samples)
        samples = resample(samples, rate, self.sample_rate)
        samples = np.ascontiguousarray(samples, dtype=np.float32)

        # Consistent lock order: engine lock first, then source lock
        with self._lock:
            src = self._sources[index]
            if isinstance(src, WAVSource):
                src.load(samples)
            self._tracks[index].sample = samples
            self._tracks[index].loaded = True
            self._tracks[index].name = name
            self._tracks[index].source_type = "wav"

    def clear_track(self, index: int) -> None:
        # Consistent lock order: engine lock first, then source lock
        with self._lock:
            src = self._sources[index]
            src.clear()
            self._tracks[index].sample = None
            self._tracks[index].loaded = False
            self._tracks[index].name = ""
            self._tracks[index].source_type = "wav"

    def set_volume(self, index: int, volume: float) -> None:
        with self._lock:
            self._tracks[index].volume = max(0.0, min(1.0, volume))

    def set_pan(self, index: int, pan: float) -> None:
        with self._lock:
            self._tracks[index].pan = max(-1.0, min(1.0, pan))

    def set_mute(self, index: int, mute: bool) -> None:
        with self._lock:
            self._tracks[index].mute = bool(mute)

    def set_solo(self, index: int, solo: bool) -> None:
        with self._lock:
            self._tracks[index].solo = bool(solo)

    def track(self, index: int) -> TrackState:
        with self._lock:
            return self._tracks[index]

    def source(self, index: int) -> AudioSource:
        with self._lock:
            return self._sources[index]

    @property
    def _voices(self) -> list:
        """Aggregate all voices across all WAV sources in insertion order (for test compatibility)."""
        voices = []
        with self._lock:
            for src in self._sources.values():
                if isinstance(src, WAVSource):
                    voices.extend(src._voices)
        voices.sort(key=lambda v: v.order)
        return voices

    def play_test_tone(self, duration: float = 0.35,
                       frequency: float = 880.0, gain: float = 0.35) -> bool:
        """Play a short sine tone through this engine's existing aplay stream.

        Useful to verify audio output independently of WAV files /
        sequencer programming.  Returns True if the tone voice was queued."""
        if not self._available or self._proc is None:
            return False
        n_frames = int(self.sample_rate * duration)
        t = np.linspace(0, duration, n_frames, endpoint=False,
                        dtype=np.float32)
        mono = (gain * np.sin(2.0 * np.pi * frequency * t)).astype(np.float32)
        stereo = np.ascontiguousarray(
            np.column_stack([mono, mono]), dtype=np.float32)
        # Voice with track=-1 so it's not confused with track voices
        voice = Voice(track=-1, order=self._next_voice_order(),
                      sample=stereo)
        with self._lock:
            self._test_voices.append(voice)
        return True

    def _next_voice_order(self) -> int:
        self._voice_counter += 1
        return self._voice_counter

    def all_solo_off(self) -> None:
        with self._lock:
            for t in self._tracks.values():
                t.solo = False

    # ---- triggering (legacy preview support) ----
    def trigger(self, index: int) -> None:
        src = self._sources[index]
        if isinstance(src, WAVSource):
            # Global voice cap: drop oldest voices across all sources
            with self._lock:
                total = sum(len(s._voices) for s in self._sources.values() if isinstance(s, WAVSource))
                if total >= self.max_voices:
                    # Drop oldest voice (lowest order) from any source
                    oldest = None
                    oldest_src = None
                    for s in self._sources.values():
                        if isinstance(s, WAVSource) and s._voices:
                            cand = min(s._voices, key=lambda v: v.order)
                            if oldest is None or cand.order < oldest.order:
                                oldest = cand
                                oldest_src = s
                    if oldest_src is not None and oldest is not None:
                        oldest_src._voices.remove(oldest)
                self._voice_counter += 1
                order = self._voice_counter
            src.trigger(index, order)

    # ---- real-time mix thread ----
    def start(self) -> None:
        if self._started:
            return
        self._running = True
        self._write_queue = queue.Queue(maxsize=4)
        self._thread = threading.Thread(target=self._mix_loop, name="audio-mix", daemon=True)
        self._writer = threading.Thread(target=self._writer_loop, name="audio-write", daemon=True)
        self._thread.start()
        self._writer.start()
        self._started = True

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._writer is not None:
            self._writer.join(timeout=2.0)
            self._writer = None
        with self._lock:
            for src in self._sources.values():
                src.reset()

    def _mix_loop(self) -> None:
        block = self.block_frames
        out = np.zeros((block, self.channels), dtype=np.float32)
        s16 = np.zeros((block, self.channels), dtype=np.int16)
        last_step_tick = -1
        last_step_index = -1

        # Real-time pacing: one block every block_frames / sample_rate seconds.
        # This keeps the mix thread locked to audio clock time regardless of
        # how fast the writer thread drains the queue.  Blocks that can't be
        # queued (queue full) are dropped rather than blocking -- at real-time
        # pacing the queue should never fill unless aplay is genuinely slower
        # than real time, which should not happen.
        block_sec = block / float(self.sample_rate)
        next_tick = time.monotonic()

        while self._running:
            try:
                if not self._available or self._proc is None or self._proc.stdin is None:
                    time.sleep(0.005)
                    next_tick = time.monotonic()
                    continue

                # Read sequencer state atomically
                step_tick = -1
                step_index = -1
                bpm = 120.0
                if self._sequencer is not None:
                    step_tick, step_index, bpm = self._sequencer.state()

                step_triggered = step_tick != last_step_tick
                trigger_step_index = step_index if step_triggered else -1

                out[:] = 0.0

                with self._lock:
                    tracks = dict(self._tracks)
                    sources = dict(self._sources)

                for idx in range(32):
                    tr = tracks[idx]
                    if tr.mute:
                        continue
                    # Solo logic: if any track soloed, only soloed tracks play
                    any_solo = any(t.solo for t in tracks.values())
                    if any_solo and not tr.solo:
                        continue

                    src = sources[idx]
                    buffer = src.process_block(
                        block, bpm, step_triggered, trigger_step_index
                    )

                    # Volume: logarithmic dB mapping (0 -> -60 dB, 1 -> 0 dB)
                    vol = tr.volume
                    gain = (
                        10.0 ** ((vol * 60.0 - 60.0) / 20.0) if vol > 0 else 0.001
                    )
                    buffer = buffer * gain

                    # Pan: equal-power law
                    pan = tr.pan
                    theta = (pan + 1.0) * (math.pi / 4.0)
                    g_l = math.cos(theta)
                    g_r = math.sin(theta)
                    buffer[:, 0] *= g_l
                    buffer[:, 1] *= g_r

                    out += buffer

                # Mix test tones (play_test_tone)
                with self._lock:
                    test_voices = list(self._test_voices)
                    still_active: list[Voice] = []
                    for v in test_voices:
                        if not v.active:
                            continue
                        n = min(block, v.sample.shape[0] - v.pos)
                        if n <= 0:
                            continue
                        out[:n, 0] += v.sample[v.pos : v.pos + n, 0]
                        out[:n, 1] += v.sample[v.pos : v.pos + n, 1]
                        v.pos += n
                        if v.pos < v.sample.shape[0]:
                            v.active = True
                            still_active.append(v)
                        else:
                            v.active = False
                    self._test_voices = still_active

                # Soft-clip
                out = np.tanh(out)

                s16[:] = np.clip(out * 32767.0, -32768.0, 32767.0).astype(np.int16)
                data = s16.tobytes()

                # Non-blocking put: drop block if queue full rather than blocking.
                # Only advance step trigger state after a block was queued; a
                # dropped block must not consume its trigger.
                try:
                    self._write_queue.put_nowait(data)
                except queue.Full:
                    pass
                else:
                    if step_triggered:
                        last_step_tick = step_tick
                        last_step_index = step_index

                # Pace to real-time: sleep until the next block is due.
                next_tick += block_sec
                sleep_time = next_tick - time.monotonic()
                if sleep_time > 0:
                    time.sleep(sleep_time)
                else:
                    # Fell behind: reset the deadline to avoid accumulating drift.
                    next_tick = time.monotonic()

            except Exception:  # noqa: BLE001
                # Keep the mix thread alive; mark unavailable so GUI reflects it
                self._available = False
                time.sleep(0.01)
                next_tick = time.monotonic()

    def _writer_loop(self) -> None:
        """Drains the write queue and pushes blocks to aplay's stdin.

        Runs in its own thread so a blocking write to aplay never stalls the
        mix thread.  On pipe errors the engine is marked unavailable.
        """
        while self._running:
            try:
                data = self._write_queue.get(timeout=0.01)
            except queue.Empty:
                continue
            if self._proc is None or self._proc.stdin is None:
                continue
            try:
                self._proc.stdin.write(data)
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError):
                self._available = False
