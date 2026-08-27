"""Rolling capture of the instrument input.

Written from the audio callback, so it must be allocation-free: a preallocated
circular array and an index, nothing else. Reading a snapshot happens on the
analysis thread.

MusicCoCa embeds at 16 kHz while the graph runs at 48 kHz, so the snapshot is
decimated on the way out -- on the analysis thread, never in the callback.
"""

from __future__ import annotations

import numpy as np


class RollingCapture:
    def __init__(self, seconds: float = 10.0, sample_rate: int = 48000,
                 channels: int = 2):
        self.sr = sample_rate
        self.channels = channels
        self.n = int(seconds * sample_rate)
        self._buf = np.zeros((self.n, channels), dtype=np.float32)
        self._w = 0                       # absolute write cursor
        self.frames_seen = 0

    # -- callback side (REAL-TIME) ---------------------------------------

    def push(self, block: np.ndarray) -> None:
        m = len(block)
        if m == 0:
            return
        if m >= self.n:                   # pathological: keep the tail
            self._buf[:] = block[-self.n:]
            self._w += m
            self.frames_seen += m
            return
        start = self._w % self.n
        first = min(m, self.n - start)
        self._buf[start:start + first] = block[:first]
        if first < m:
            self._buf[:m - first] = block[first:m]
        self._w += m
        self.frames_seen += m

    def push_jack(self, ports) -> None:
        """JACK gives non-interleaved per-port arrays."""
        n = len(ports[0].get_array())
        start = self._w % self.n
        first = min(n, self.n - start)
        for ch, p in enumerate(ports[:self.channels]):
            arr = p.get_array()
            self._buf[start:start + first, ch] = arr[:first]
            if first < n:
                self._buf[:n - first, ch] = arr[first:n]
        self._w += n
        self.frames_seen += n

    # -- analysis side ----------------------------------------------------

    def snapshot(self, seconds: float | None = None) -> np.ndarray:
        """Most recent `seconds` of audio, oldest first, as a copy."""
        want = self.n if seconds is None else min(self.n, int(seconds * self.sr))
        if self._w < want:
            want = self._w
        if want <= 0:
            return np.zeros((0, self.channels), dtype=np.float32)
        end = self._w % self.n
        start = (end - want) % self.n
        if start < end:
            return self._buf[start:end].copy()
        return np.concatenate([self._buf[start:], self._buf[:end]], axis=0)

    @staticmethod
    def rms_db(x: np.ndarray) -> float:
        if x.size == 0:
            return -np.inf
        r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
        return 20.0 * np.log10(max(r, 1e-12))

    @staticmethod
    def to_mono_16k(x: np.ndarray, sr_in: int = 48000, sr_out: int = 16000) -> np.ndarray:
        """Mono downmix + decimation for MusicCoCa.

        48000/16000 is exactly 3, so this is an integer decimation. We low-pass
        with a 3-tap moving average first -- cheap, and enough to keep the
        decimation from folding cymbal energy down into the midrange, which
        would colour the style embedding.
        """
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        mono = x.mean(axis=1) if x.ndim > 1 else x
        ratio = sr_in // sr_out
        if ratio <= 1:
            return mono.astype(np.float32)
        k = np.ones(ratio, dtype=np.float32) / ratio
        smoothed = np.convolve(mono, k, mode="same")
        return np.ascontiguousarray(smoothed[::ratio], dtype=np.float32)
