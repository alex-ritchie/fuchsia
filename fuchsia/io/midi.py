"""ALSA MIDI input.

Devices are matched by name regex from configs/*.yaml so replugging a
controller does not break the mapping, and an absent controller is a logged
fact rather than a crash.

`virtual=True` opens a virtual ALSA port instead of binding hardware. That is
how the control plane is exercised on a machine with no Lumi and no Launchpad
attached (DESIGN §16) -- the identical code path, driven by a test sender.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass


@dataclass
class MidiEvent:
    kind: str            # note_on | note_off | cc | pad | unknown
    channel: int = 0
    data1: int = 0       # pitch or cc number
    data2: int = 0       # velocity or cc value
    t: float = 0.0
    raw: tuple[int, ...] = ()   # original bytes, for midimon / sysex


class MidiInput:
    """One input port, decoded into MidiEvents and handed to a callback.

    The callback runs on the MIDI thread. It should only mutate the ControlBus
    (a cheap, lock-free publish) -- never touch audio or the GPU.
    """

    def __init__(self, name_regex: str, on_event, virtual_name: str | None = None):
        self.name_regex = name_regex
        self.on_event = on_event
        self.virtual_name = virtual_name
        self.port = None
        self.port_name: str | None = None
        self.events = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- discovery --------------------------------------------------------

    @staticmethod
    def list_ports() -> list[str]:
        import rtmidi
        return rtmidi.MidiIn().get_ports()

    def open(self) -> bool:
        """Bind hardware if present; otherwise open a virtual port if asked.

        Returns True if a port was opened.
        """
        import rtmidi

        self.port = rtmidi.MidiIn()
        ports = self.port.get_ports()
        rx = re.compile(self.name_regex, re.I)
        for i, name in enumerate(ports):
            if rx.search(name):
                self.port.open_port(i)
                self.port_name = name
                self._wire()
                return True

        if self.virtual_name:
            # No root, no snd-virmidi needed: rtmidi's ALSA backend can create
            # a sequencer port that anything else can connect to.
            self.port.open_virtual_port(self.virtual_name)
            self.port_name = f"(virtual) {self.virtual_name}"
            self._wire()
            return True

        self.port = None
        return False

    def _wire(self) -> None:
        self.port.ignore_types(sysex=False, timing=True, active_sense=True)
        self.port.set_callback(self._on_message)

    # -- decoding ---------------------------------------------------------

    def _on_message(self, message, data=None) -> None:
        msg, _dt = message
        if not msg:
            return
        self.events += 1
        status = msg[0]
        kind = status & 0xF0
        ch = status & 0x0F
        now = time.perf_counter()

        raw = tuple(msg)
        if kind == 0x90 and len(msg) > 2 and msg[2] > 0:
            ev = MidiEvent("note_on", ch, msg[1], msg[2], now, raw)
        elif kind == 0x80 or (kind == 0x90 and len(msg) > 2 and msg[2] == 0):
            ev = MidiEvent("note_off", ch, msg[1], 0, now, raw)
        elif kind == 0xB0 and len(msg) > 2:
            ev = MidiEvent("cc", ch, msg[1], msg[2], now, raw)
        else:
            ev = MidiEvent("unknown", ch, msg[1] if len(msg) > 1 else 0, 0, now, raw)

        try:
            self.on_event(ev)
        except Exception:
            pass          # a bad handler must never kill the MIDI thread

    def close(self) -> None:
        self._stop.set()
        if self.port is not None:
            try:
                self.port.close_port()
            except Exception:
                pass
            self.port = None


class MidiOutput:
    """Output port, used for Launchpad LED feedback."""

    def __init__(self, name_regex: str, virtual_name: str | None = None):
        self.name_regex = name_regex
        self.virtual_name = virtual_name
        self.port = None
        self.port_name: str | None = None

    def open(self) -> bool:
        import rtmidi
        self.port = rtmidi.MidiOut()
        rx = re.compile(self.name_regex, re.I)
        for i, name in enumerate(self.port.get_ports()):
            if rx.search(name):
                self.port.open_port(i); self.port_name = name; return True
        if self.virtual_name:
            self.port.open_virtual_port(self.virtual_name)
            self.port_name = f"(virtual) {self.virtual_name}"
            return True
        self.port = None
        return False

    def send(self, msg: list[int]) -> None:
        if self.port is not None:
            try:
                self.port.send_message(msg)
            except Exception:
                pass

    def close(self) -> None:
        if self.port is not None:
            try:
                self.port.close_port()
            except Exception:
                pass
            self.port = None
