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
    def __init__(self, scenes: list[Scene], midi_out=None, row: int = 0,
                 model: str = "pro_mk3"):
        self.scenes = scenes
        self.midi_out = midi_out
        self.row = row                 # grid row from the top; 0 = notes 81..88
        self.model = model
        self.active = 0
        self.pending: int | None = None

    # -- Launchpad grid maths ---------------------------------------------
    # In programmer mode a pad is note = 10*row + col, row 1 at the BOTTOM and
    # column 1 at the left. So the 8x8 grid occupies 11..88, its top row is
    # 81..88, and 91..98 is the row of round buttons ABOVE the grid (which on
    # a Pro MK3 send CC, not note-on -- see `top_row_is_cc`).
    #
    # `row` here is a grid row counted from the top: row 0 = notes 81..88.
    # An earlier version made row 0 mean 91..98, i.e. the round buttons, which
    # is not the 8x8 grid at all and would not have responded to note presses.
    def _pad_note(self, index: int) -> int:
        return self._base() + index

    def _base(self) -> int:
        return 81 - 10 * self.row

    def note_to_index(self, note: int) -> int | None:
        idx = note - self._base()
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

    # Programmer-mode sysex differs per generation -- the device id byte is
    # not the same, so the MK3 message is silently ignored by a 2015 Pro and
    # vice versa. Verify yours with `python -m fuchsia.midimon`.
    PROGRAMMER_SYSEX = {
        # Launchpad Pro MK3 (2020): device id 0x0E
        "pro_mk3": ([0xF0, 0x00, 0x20, 0x29, 0x02, 0x0E, 0x0E, 0x01, 0xF7],
                    [0xF0, 0x00, 0x20, 0x29, 0x02, 0x0E, 0x0E, 0x00, 0xF7]),
        # Launchpad Pro (2015): device id 0x10, different command
        "pro_mk1": ([0xF0, 0x00, 0x20, 0x29, 0x02, 0x10, 0x2C, 0x03, 0xF7],
                    [0xF0, 0x00, 0x20, 0x29, 0x02, 0x10, 0x2C, 0x00, 0xF7]),
        # Launchpad X (2020): device id 0x0C
        "x": ([0xF0, 0x00, 0x20, 0x29, 0x02, 0x0C, 0x0E, 0x01, 0xF7],
              [0xF0, 0x00, 0x20, 0x29, 0x02, 0x0C, 0x0E, 0x00, 0xF7]),
        "none": (None, None),
    }

    def enter_programmer_mode(self) -> None:
        """Select the programmer layout so the grid uses predictable notes."""
        if self.midi_out is None:
            return
        msg = self.PROGRAMMER_SYSEX.get(self.model, (None, None))[0]
        if msg:
            self.midi_out.send(msg)
        self.refresh_leds()

    def leave_programmer_mode(self) -> None:
        if self.midi_out is None:
            return
        for i in range(len(self.scenes)):
            self._led(i, 0)
        msg = self.PROGRAMMER_SYSEX.get(self.model, (None, None))[1]
        if msg:
            self.midi_out.send(msg)

    def refresh_leds(self) -> None:
        for i, s in enumerate(self.scenes):
            self._led(i, ACTIVE_COLOUR if i == self.active
                      else COLOURS.get(s.colour, 1))
