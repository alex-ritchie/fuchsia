"""Control state shared between the control threads and the generator thread.

Design rule (DESIGN §4.4): the generator must never observe a half-applied
control change. So control state is an *immutable snapshot* rebuilt by the
control side and published by a single atomic reference rebinding. The
generator reads the reference once per chunk and works from that value for
the whole chunk. No locks appear in the generation path.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

# A style is either free text (encoded by MusicCoCa) or 12 RVQ token ids that
# the model accepts directly. The token form is what blending produces.
StyleSpec = str | Sequence[int]


@dataclass(frozen=True, slots=True)
class SamplingParams:
    """Defaults taken from the model config, not invented."""
    temperature: float = 1.3          # config: temperature
    top_k: int = 40                   # config: top_k
    guidance: float = 3.0             # config: cfg_musiccoca
    style_strength: float = 1.0       # blend weight applied to the style term

    def clamped(self) -> "SamplingParams":
        return replace(
            self,
            temperature=min(max(self.temperature, 0.05), 4.0),
            top_k=min(max(self.top_k, 1), 1024),
            guidance=min(max(self.guidance, 0.0), 10.0),
            style_strength=min(max(self.style_strength, 0.0), 1.0),
        )


@dataclass(frozen=True, slots=True)
class ControlSnapshot:
    """Everything the generator needs for one chunk. Immutable by construction."""
    style: StyleSpec = "ambient"
    notes: tuple[int, ...] = ()          # currently-held MIDI pitches
    drums: bool = True
    params: SamplingParams = field(default_factory=SamplingParams)
    scene: int = 0
    panic: bool = False
    seq: int = 0                         # monotonic; cheap "did anything change"


class ControlBus:
    """Publishes ControlSnapshots. Many writers (control threads), one reader.

    Writers mutate through `update()`, which builds a new snapshot and rebinds
    `_cur` -- a single attribute store, atomic under CPython. The reader calls
    `snapshot()` and gets a consistent object every time, never a torn one.
    """

    __slots__ = ("_cur", "_seq")

    def __init__(self, initial: ControlSnapshot | None = None) -> None:
        self._seq = 0
        self._cur = initial or ControlSnapshot()

    def snapshot(self) -> ControlSnapshot:
        """Read side. Called once per chunk from the generator thread."""
        return self._cur

    def update(self, **changes) -> ControlSnapshot:
        """Write side. Returns the new snapshot."""
        self._seq += 1
        new = replace(self._cur, seq=self._seq, **changes)
        if "params" in changes:
            new = replace(new, params=new.params.clamped())
        self._cur = new              # single atomic rebinding -- the publish
        return new

    def set_param(self, name: str, value) -> ControlSnapshot:
        """Convenience for CC/OSC handlers that target one sampling param.

        No-ops when the value has not meaningfully moved. This matters: CC
        smoothers tick every chunk, and without this guard `seq` would advance
        on every tick, defeating the generator's change detection and forcing
        a MusicCoCa re-tokenise of the style every single chunk.
        """
        cur = getattr(self._cur.params, name, None)
        if isinstance(cur, float) and isinstance(value, (int, float)):
            if abs(cur - float(value)) < 1e-4:
                return self._cur
        elif cur == value:
            return self._cur
        return self.update(params=replace(self._cur.params, **{name: value}))

    def note_on(self, pitch: int) -> ControlSnapshot:
        if pitch in self._cur.notes:
            return self._cur
        return self.update(notes=tuple(sorted((*self._cur.notes, pitch))))

    def note_off(self, pitch: int) -> ControlSnapshot:
        if pitch not in self._cur.notes:
            return self._cur
        return self.update(notes=tuple(p for p in self._cur.notes if p != pitch))

    def all_notes_off(self) -> ControlSnapshot:
        return self.update(notes=())

    def panic(self) -> ControlSnapshot:
        return self.update(panic=True, notes=())

    def clear_panic(self) -> ControlSnapshot:
        return self.update(panic=False)
