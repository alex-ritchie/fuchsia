"""Underrun handling.

DESIGN §4.3: never a hard zero. A click is worse than a gap, and a hard cut
into silence is the most audible failure a generative instrument can make.
Fades are precomputed cosine windows -- no allocation, no math, at fade time.
"""
from __future__ import annotations

import numpy as np


class FadeTable:
    """Precomputed equal-power-ish cosine ramps, applied in place."""

    __slots__ = ("_out", "_in", "_n")

    def __init__(self, length_frames: int = 512) -> None:
        n = max(2, int(length_frames))
        t = np.linspace(0.0, np.pi, n, dtype=np.float32)
        self._out = ((np.cos(t) + 1.0) * 0.5).astype(np.float32)   # 1 -> 0
        self._in = (1.0 - self._out).astype(np.float32)            # 0 -> 1
        self._n = n

    @property
    def length(self) -> int:
        return self._n

    def fade_out(self, buf: np.ndarray, start: int = 0) -> None:
        """Ramp buf[start:] down to silence, then zero the remainder."""
        avail = len(buf) - start
        if avail <= 0:
            return
        n = min(avail, self._n)
        buf[start:start + n] *= self._out[:n, None]
        if start + n < len(buf):
            buf[start + n:] = 0.0

    def fade_in(self, buf: np.ndarray) -> None:
        """Ramp the head of buf up from silence."""
        n = min(len(buf), self._n)
        buf[:n] *= self._in[:n, None]
