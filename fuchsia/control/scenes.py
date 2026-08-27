"""Launchpad scenes: 8 prompts on pads, with LED feedback.

A pad press queues a scene; the queue is applied at the next chunk boundary
(v0.1) -- swapping that for "next bar" once RC-505 MIDI clock lands is a
change to `apply_pending` alone (DESIGN §13.1).
"""

from __future__ import annotations

from dataclasses import dataclass

# Launchpad Pro programmer-mode velocity values for pad colour.
COLOURS = {
    "off": 0, "white": 3, "dim_white": 1, "red": 5, "amber": 9, "orange": 9,
    "yellow": 13, "green": 21, "cyan": 37, "blue": 45, "purple": 49,
    "magenta": 53, "pink": 57,
}
PENDING_COLOUR = 9        # amber while queued
ACTIVE_COLOUR = 53        # magenta when playing -- fuchsine


@dataclass
class Scene:
    name: str
    prompt: str
    colour: str = "dim_white"


class SceneTable:
    def __init__(self, scenes: list[Scene], midi_out=None, row: int = 0):
        self.scenes = scenes
        self.midi_out = midi_out
        self.row = row
        self.active = 0
        self.pending: int | None = None

    # -- Launchpad Pro grid maths ----------------------------------------
    # Programmer mode addresses pads as note = 11 + col + 10*row, with row 1
    # at the bottom. Top row of the 8x8 grid is row 8.
    def _pad_note(self, index: int) -> int:
        return 11 + index + 10 * (8 - self.row)

    def note_to_index(self, note: int) -> int | None:
        base = 11 + 10 * (8 - self.row)
        idx = note - base
        return idx if 0 <= idx < min(8, len(self.scenes)) else None

    # -- state ------------------------------------------------------------

    def press(self, index: int) -> bool:
        if not (0 <= index < len(self.scenes)):
            return False
        self.pending = index
        self._led(index, PENDING_COLOUR)
        return True

    def apply_pending(self) -> Scene | None:
        """Called at a chunk boundary by the engine. Returns the new scene."""
        if self.pending is None:
            return None
        prev, self.active = self.active, self.pending
        self.pending = None
        if prev != self.active:
            self._led(prev, COLOURS.get(self.scenes[prev].colour, 1))
        self._led(self.active, ACTIVE_COLOUR)
        return self.scenes[self.active]

    @property
    def current(self) -> Scene:
        return self.scenes[self.active]

    # -- LEDs -------------------------------------------------------------

    def _led(self, index: int, velocity: int) -> None:
        if self.midi_out is None:
            return
        self.midi_out.send([0x90, self._pad_note(index), velocity])

    def enter_programmer_mode(self) -> None:
        """Launchpad Pro MK3 sysex: select programmer layout."""
        if self.midi_out is None:
            return
        self.midi_out.send([0xF0, 0x00, 0x20, 0x29, 0x02, 0x0E, 0x0E, 0x01, 0xF7])
        self.refresh_leds()

    def leave_programmer_mode(self) -> None:
        if self.midi_out is None:
            return
        for i in range(len(self.scenes)):
            self._led(i, 0)
        self.midi_out.send([0xF0, 0x00, 0x20, 0x29, 0x02, 0x0E, 0x0E, 0x00, 0xF7])

    def refresh_leds(self) -> None:
        for i, s in enumerate(self.scenes):
            self._led(i, ACTIVE_COLOUR if i == self.active
                      else COLOURS.get(s.colour, 1))
