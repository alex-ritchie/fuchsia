"""The producer: generate audio and push it into the ring buffer.

Runs on its own thread (T-generate). Reads one ControlSnapshot per chunk, so
control changes land at chunk boundaries -- this is the structural source of
the ~200 ms control granularity (DESIGN §5), and also what keeps the model's
streaming state coherent.

The blocking write into the ring is the rate limiter: once the buffer is full
this thread parks until the audio callback drains it, which pins generation to
wall-clock without any explicit sleeping or clock arithmetic.
"""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from .backend import FRAME_SECONDS, MagentaBackend
from .health import SilenceWatchdog, soft_limit
from .ring import RingBuffer
from .state import ControlBus, ControlSnapshot


class GeneratorLoop:
    def __init__(self, backend: MagentaBackend, ring: RingBuffer,
                 bus: ControlBus, frames_per_call: int = 5,
                 style_resolver=None, limit_output: bool = True,
                 silence_timeout_s: float = 6.0) -> None:
        self.backend = backend
        self.ring = ring
        self.bus = bus
        self.frames_per_call = frames_per_call
        # Maps a ControlSnapshot to the style the model should condition on.
        # Injected so control/style.py owns blending policy, not the engine.
        self.style_resolver = style_resolver or (lambda snap: snap.style)
        self.limit_output = limit_output
        # The model can collapse to silence under sustained conditioning and
        # will not recover on its own (measured: 280 s during a 30 min soak).
        self.watchdog = SilenceWatchdog(timeout_seconds=silence_timeout_s)

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._started = threading.Event()

        # metrics (read by OSC /metrics and the status line)
        self.chunks = 0
        self.gen_ms = deque(maxlen=256)
        self.last_error: str | None = None
        self.oom_retries = 0
        self.panics = 0
        self._applied_seq = -1
        self._applied_style = None
        self._applied_notes: tuple[int, ...] = ()
        self._applied_temp = -1.0
        self._style_cache = None
        self._style_cache_seq = -1
        self.style_engine = None

    # -- lifecycle --------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="fuchsia-gen",
                                        daemon=True)
        self._thread.start()
        self._started.wait(timeout=120)

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    @property
    def rtf(self) -> float:
        """Steady-state real-time factor over the recent window."""
        if not self.gen_ms:
            return 0.0
        audio_ms = self.frames_per_call * FRAME_SECONDS * 1000
        return audio_ms / (sum(self.gen_ms) / len(self.gen_ms))

    def metrics(self) -> dict:
        g = np.array(self.gen_ms) if self.gen_ms else np.array([0.0])
        return {
            "chunks": self.chunks,
            "rtf": round(self.rtf, 3),
            "gen_ms_median": round(float(np.median(g)), 1),
            "gen_ms_p95": round(float(np.percentile(g, 95)), 1),
            "ring_fill": round(self.ring.available / max(self.ring.capacity, 1), 3),
            "underruns": self.ring.underruns,
            "write_stalls": self.ring.write_stalls,
            "oom_retries": self.oom_retries,
            "panics": self.panics,
            "collapses": self.watchdog.collapses,
            "out_rms": round(self.watchdog.last_rms, 5),
            "last_error": self.last_error,
        }

    # -- the loop ---------------------------------------------------------

    def _resolve_style(self, snap: ControlSnapshot):
        """Style tokens for this chunk, computed at most once per chunk.

        `style_resolver` runs MusicCoCa tokenisation on the GPU, so calling it
        twice per chunk (once to steer, once to generate) is real contention
        with the generator -- and base has only ~6% of real-time headroom.
        """
        if self._style_cache_seq == snap.seq and not self._style_morphing():
            return self._style_cache
        self._style_cache = self.style_resolver(snap)
        self._style_cache_seq = snap.seq
        return self._style_cache

    def _style_morphing(self) -> bool:
        se = getattr(self, "style_engine", None)
        return bool(se.morphing) if se is not None else True

    def _apply_control(self, snap: ControlSnapshot, style) -> None:
        """Push control changes into the backend. Cheap when nothing changed."""
        notes_changed = snap.notes != self._applied_notes
        if style != self._applied_style or notes_changed:
            self.backend.set_style(
                style,
                notes=_note_vector(snap.notes, self.backend),
                drums=_drum_vector(snap.drums, self.backend))
            self._applied_style = style
            self._applied_notes = snap.notes
        if abs(snap.params.temperature - self._applied_temp) > 1e-4:
            self.backend.set_temperature(snap.params.temperature)
            self._applied_temp = snap.params.temperature

    def _run(self) -> None:
        snap = self.bus.snapshot()
        style = self.style_resolver(snap)
        self.backend.start_stream(
            style,
            notes=_note_vector(snap.notes, self.backend),
            drums=_drum_vector(snap.drums, self.backend),
            temperature=snap.params.temperature,
        )
        self._applied_style = style
        self._applied_seq = snap.seq
        self._started.set()

        chunk_seconds = self.frames_per_call * FRAME_SECONDS

        while not self._stop.is_set():
            snap = self.bus.snapshot()

            if snap.panic:
                st = self.style_resolver(snap)
                self.ring.clear()
                # Prefer the cheap path: keeping the captured graph turns a
                # ~3 s hole in the performance into a prebuffer refill.
                if not self.backend.soft_reset(st):
                    self.backend.reset()
                    self.backend.start_stream(
                        st, temperature=snap.params.temperature)
                self._applied_style = st
                self.panics += 1
                self.bus.clear_panic()
                continue

            style = self._resolve_style(snap)
            self._apply_control(snap, style)

            t0 = time.perf_counter()
            try:
                audio = self.backend.generate(
                    frames=self.frames_per_call,
                    style=style,
                    temperature=snap.params.temperature,
                )
            except Exception as exc:                      # noqa: BLE001
                # Never die mid-set (DESIGN §10). Degrade and keep the graph up.
                self.last_error = f"{type(exc).__name__}: {exc}"
                if "out of memory" in str(exc).lower():
                    self.oom_retries += 1
                    import torch
                    torch.cuda.empty_cache()
                    self.backend.reset()
                    self.backend.start_stream(self.style_resolver(snap))
                    continue
                time.sleep(0.05)
                continue

            self.gen_ms.append((time.perf_counter() - t0) * 1000)
            self.chunks += 1

            if self.limit_output:
                soft_limit(audio)

            # Content health, not transport health: a collapsed generator
            # produces perfect silence through a perfectly healthy audio path.
            if self.watchdog.observe(audio, chunk_seconds):
                if self.backend.soft_reset(style,
                                           notes=_note_vector(snap.notes, self.backend)):
                    self._applied_style = style
                else:
                    self.backend.reset()
                    self.backend.start_stream(style,
                                              temperature=snap.params.temperature)
                    self._applied_style = style

            self._write_blocking(audio, timeout=chunk_seconds * 8)

    def _write_blocking(self, audio: np.ndarray, timeout: float) -> None:
        """Park until the consumer makes room. This is the rate limiter."""
        off = 0
        deadline = time.perf_counter() + timeout
        while off < len(audio) and not self._stop.is_set():
            off += self.ring.write(audio[off:])
            if off < len(audio):
                if time.perf_counter() > deadline:
                    return                      # consumer stalled; drop the tail
                time.sleep(0.002)


# -- conditioning vectors --------------------------------------------------
# The model takes `notes` as a per-pitch vector of length num_notes (128),
# not a list of held pitches: -1 means "not sounding". Same shape story for
# drums. Building them here keeps that detail out of the control layer.

def _note_vector(held: tuple[int, ...], backend) -> list[int] | None:
    if not held:
        return None
    n = getattr(backend.model, "num_notes", 128)
    vec = [-1] * n
    for pitch in held:
        if 0 <= pitch < n:
            vec[pitch] = 9          # max level; velocity mapping is Phase 3
    return vec


def _drum_vector(on: bool, backend) -> list[int] | None:
    if on:
        return None                 # None = model default
    n = getattr(backend.model, "num_drums", 1)
    return [0] * n
