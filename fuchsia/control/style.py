"""Style resolution and crossfading.

Blending happens in 768-d MusicCoCa embedding space and is then quantised to
the 12 RVQ tokens the model conditions on -- which is exactly what the port's
`processor.layer(prompts, weights)` does, so we use theirs rather than
reimplementing the same maths (DESIGN §4.4).

Crossfades are time-sliced across chunks: at 5-frame chunks a 1.5 s fade is
~7 discrete steps, which reads as a morph rather than a jump.

The interpolation itself is deliberately isolated in `_mix()` so the geodesic
vs linear question (DESIGN §13.3) is a one-function change.
"""

from __future__ import annotations

import time


class StyleEngine:
    def __init__(self, backend, fade_seconds: float = 1.5):
        self.backend = backend
        self.fade_seconds = fade_seconds
        self._from_emb = None
        self._to_emb = None
        self._t0 = 0.0
        self._current_text = None
        self._target_text = None
        # audio conditioning (Phase 4)
        self._audio_emb = None
        self.audio_blend = 0.0
        self._cache: dict[tuple, list[int]] = {}

    # -- public API -------------------------------------------------------

    def set_target(self, text: str, immediate: bool = False) -> None:
        """Begin a crossfade toward `text`."""
        if text == self._target_text and not immediate:
            return
        to = self.backend.embed(text)
        if immediate or self._to_emb is None:
            self._from_emb = to
            self._to_emb = to
            self._current_text = text
        else:
            self._from_emb = self._blended_now()
            self._to_emb = to
        self._target_text = text
        self._t0 = time.perf_counter()

    def set_audio_embedding(self, emb, weight: float | None = None) -> None:
        """Phase 4: blend live instrument audio into the style."""
        self._audio_emb = emb
        if weight is not None:
            self.audio_blend = max(0.0, min(1.0, weight))

    @property
    def progress(self) -> float:
        if self.fade_seconds <= 0:
            return 1.0
        return min(1.0, (time.perf_counter() - self._t0) / self.fade_seconds)

    @property
    def morphing(self) -> bool:
        return self.progress < 1.0

    def tokens(self) -> list[int]:
        """The 12 style tokens for the current instant. Called once per chunk."""
        emb = self._blended_now()
        if self._audio_emb is not None and self.audio_blend > 0:
            emb = self._mix(emb, self._audio_emb, self.audio_blend)
        return self.backend.tokenize(emb)

    # -- internals --------------------------------------------------------

    def _blended_now(self):
        if self._to_emb is None:
            return None
        if self._from_emb is None:
            return self._to_emb
        return self._mix(self._from_emb, self._to_emb, self.progress)

    @staticmethod
    def _mix(a, b, t: float):
        """Linear interpolation in embedding space.

        v0.1 baseline, matching Collider's behaviour. Swapping this for a
        geodesic/slerp on the MusicCoCa manifold is the research thread and
        touches nothing else.
        """
        if a is None:
            return b
        if b is None:
            return a
        t = max(0.0, min(1.0, float(t)))
        return a * (1.0 - t) + b * t
