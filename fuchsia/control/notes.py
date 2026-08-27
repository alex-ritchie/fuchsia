"""MIDI notes -> the model's per-pitch conditioning vector.

The model takes `notes` as a vector of length num_notes (128) where -1 means
"not sounding" and 0..9 is a level. It is NOT a list of held pitches -- that
detail is easy to get wrong, so it is encapsulated here.

v0.1 semantics: held pitches form a set, passed as conditioning for the next
chunk -- "play inside this chord". Sub-chunk onset alignment is explicitly out
of scope for v0.1 (BUILD_PLAN P3-T3: auto-strum first, exact onsets later).
"""

from __future__ import annotations

import time

NUM_NOTES = 128
MAX_LEVEL = 9


class NoteState:
    def __init__(self, timeout_s: float = 8.0, velocity_to_level: bool = True,
                 transpose: int = 0):
        self.timeout_s = timeout_s
        self.velocity_to_level = velocity_to_level
        self.transpose = transpose
        self._held: dict[int, tuple[int, float]] = {}      # pitch -> (level, t)

    def note_on(self, pitch: int, velocity: int) -> None:
        pitch += self.transpose
        if not (0 <= pitch < NUM_NOTES):
            return
        level = MAX_LEVEL
        if self.velocity_to_level:
            # 1..127 -> 0..9, keeping the softest playable note audible
            level = max(0, min(MAX_LEVEL, round((velocity / 127.0) * MAX_LEVEL)))
        self._held[pitch] = (level, time.perf_counter())

    def note_off(self, pitch: int) -> None:
        self._held.pop(pitch + self.transpose, None)

    def all_off(self) -> None:
        self._held.clear()

    def expire(self) -> int:
        """Drop notes held past the timeout -- guards against a lost note-off
        from a dropped USB packet. Returns how many were dropped."""
        if self.timeout_s <= 0:
            return 0
        now = time.perf_counter()
        stale = [p for p, (_, t) in self._held.items() if now - t > self.timeout_s]
        for p in stale:
            del self._held[p]
        return len(stale)

    @property
    def held(self) -> tuple[int, ...]:
        return tuple(sorted(self._held))

    def vector(self) -> list[int] | None:
        """The conditioning vector, or None when nothing is held (= model default)."""
        if not self._held:
            return None
        vec = [-1] * NUM_NOTES
        for pitch, (level, _) in self._held.items():
            vec[pitch] = level
        return vec
