"""Lock-free single-producer/single-consumer ring buffer for audio.

The consumer side runs inside a real-time audio callback, so `read_into` must
never allocate, never take a lock, and never raise. All it does is compute
indices and memcpy.

Correctness rests on a single-producer/single-consumer discipline:
  * only the producer thread mutates `_w` (write cursor)
  * only the consumer thread mutates `_r` (read cursor)
Each cursor is a monotonically increasing Python int, published *after* the
data it describes has been written. Under CPython the interpreter lock makes
the int rebinding atomic with respect to the other thread; we never need the
two threads to agree on anything except "how far has the other one got".

Cursors are absolute (never wrapped) so `_w - _r` is always the true fill
level and the empty/full ambiguity of wrapped cursors does not arise.
"""

from __future__ import annotations

import numpy as np


class RingBuffer:
    """SPSC ring of interleaved float32 audio frames.

    A "frame" is one sample across all channels, matching JACK/sounddevice
    terminology (not a model frame -- those are 40 ms and live in the engine).
    """

    __slots__ = ("_buf", "_cap", "_ch", "_w", "_r", "_write_stalls", "_underruns")

    def __init__(self, capacity_frames: int, channels: int = 2) -> None:
        if capacity_frames <= 0:
            raise ValueError("capacity_frames must be positive")
        if channels <= 0:
            raise ValueError("channels must be positive")
        # Preallocated once, never resized, never reallocated.
        self._buf = np.zeros((capacity_frames, channels), dtype=np.float32)
        self._cap = capacity_frames
        self._ch = channels
        self._w = 0          # producer-owned, absolute
        self._r = 0          # consumer-owned, absolute
        self._write_stalls = 0
        self._underruns = 0

    # -- introspection (safe from either thread; values are a snapshot) ----

    @property
    def capacity(self) -> int:
        return self._cap

    @property
    def channels(self) -> int:
        return self._ch

    @property
    def available(self) -> int:
        """Frames readable right now."""
        return self._w - self._r

    @property
    def space(self) -> int:
        """Frames writable right now."""
        return self._cap - (self._w - self._r)

    @property
    def underruns(self) -> int:
        return self._underruns

    @property
    def write_stalls(self) -> int:
        """Times the producer found the ring full.

        Deliberately NOT called "overruns": nothing is overwritten and no audio
        is lost -- the producer simply parks until the consumer drains. A high
        count means the producer is comfortably ahead of real time, which is
        the healthy case, so this is a saturation signal, not an error.
        """
        return self._write_stalls

    # -- producer side ----------------------------------------------------

    def write(self, data: np.ndarray) -> int:
        """Copy `data` in. Returns frames written (short write if near-full).

        Called from the generator thread only.
        """
        n = len(data)
        if n == 0:
            return 0
        n = min(n, self.space)
        if n == 0:
            self._write_stalls += 1
            return 0

        start = self._w % self._cap
        first = min(n, self._cap - start)
        self._buf[start:start + first] = data[:first]
        if first < n:
            self._buf[:n - first] = data[first:n]
        # Publish only after the copy is complete.
        self._w += n
        return n

    # -- consumer side (REAL-TIME: no alloc, no lock, no raise) -----------

    def read_into(self, out: np.ndarray) -> int:
        """Fill `out` with up to len(out) frames. Returns frames actually read.

        Any shortfall is left untouched in `out` -- the caller decides the
        underrun policy (see engine.fade). This is the only method that runs
        in the audio callback.
        """
        want = len(out)
        if want == 0:
            return 0
        n = min(want, self.available)
        if n == 0:
            self._underruns += 1
            return 0

        start = self._r % self._cap
        first = min(n, self._cap - start)
        out[:first] = self._buf[start:start + first]
        if first < n:
            out[first:n] = self._buf[:n - first]
        # Publish only after the copy is complete.
        self._r += n
        if n < want:
            self._underruns += 1
        return n

    # -- control ----------------------------------------------------------

    def clear(self) -> None:
        """Discard buffered audio (panic / reset). Consumer-side operation."""
        self._r = self._w

    def reset_counters(self) -> None:
        self._write_stalls = 0
        self._underruns = 0
