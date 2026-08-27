"""Output health: catching the failures the audio path cannot see.

The 30-minute soak exposed a failure the transport metrics are blind to. Under
sustained constant conditioning the model collapsed to digital silence for 280
seconds, and recovered only when the conditioning happened to change. Through
all of it the audio path reported perfect health -- zero xruns, zero underruns
-- because it *was* healthy: it was faithfully delivering silence.

Upstream documents the mechanism ("collapse the output to silence under
sustained constant conditioning over long runs"). So the engine needs a
watchdog on the *content*, not just the transport.

Also here: peak limiting. The same soak clipped 18,119 samples. The model has
no output ceiling, and a full-scale digital square is the least musical sound
a rig can make.
"""

from __future__ import annotations

import numpy as np


class SilenceWatchdog:
    """Detects a collapsed generator and asks for a re-seed.

    Deliberately generous: real music has quiet passages, and a scene called
    "sparse, quiet, single sustained tone" is a legitimate thing to play. The
    threshold is set for *digital* silence, and the timeout is long enough that
    a musical rest never trips it.
    """

    def __init__(self, rms_threshold: float = 1e-4, timeout_seconds: float = 6.0):
        self.rms_threshold = rms_threshold
        self.timeout_seconds = timeout_seconds
        self.silent_seconds = 0.0
        self.collapses = 0
        self.last_rms = 0.0

    def observe(self, audio: np.ndarray, seconds: float) -> bool:
        """Feed a generated chunk. Returns True when a re-seed is needed."""
        if audio.size == 0:
            return False
        self.last_rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        if self.last_rms < self.rms_threshold:
            self.silent_seconds += seconds
            if self.silent_seconds >= self.timeout_seconds:
                self.collapses += 1
                self.silent_seconds = 0.0
                return True
        else:
            self.silent_seconds = 0.0
        return False

    def reset(self) -> None:
        self.silent_seconds = 0.0


def soft_limit(audio: np.ndarray, threshold: float = 0.7,
               ceiling: float = 0.99) -> np.ndarray:
    """Soft-knee peak limiter, applied in place.

    Below `threshold` the signal is untouched, so normal material passes
    through bit-exact. Above it, a tanh knee compresses toward `ceiling`,
    which is continuous in value and slope at the knee -- no discontinuity to
    hear. Runs on the generator thread, never in the audio callback.
    """
    peak = np.abs(audio).max() if audio.size else 0.0
    if peak <= threshold:
        return audio
    over = np.abs(audio) > threshold
    sign = np.sign(audio[over])
    excess = (np.abs(audio[over]) - threshold) / (ceiling - threshold)
    audio[over] = sign * (threshold + (ceiling - threshold) * np.tanh(excess))
    return audio
