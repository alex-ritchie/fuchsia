"""`python -m fuchsia.midimon` -- see what your controllers actually send.

Written because the Launchpad mapping cannot be verified without the hardware.
Generations differ in programmer-mode sysex, in whether the top row sends notes
or CC, and in note numbering. Rather than guess, press a button and read.

  python -m fuchsia.midimon                 # list ports, then monitor all
  python -m fuchsia.midimon --port Launch   # monitor matching ports only
  python -m fuchsia.midimon --programmer pro_mk3   # try programmer mode first
"""
from __future__ import annotations

import argparse, sys, time

from .control.scenes import SceneTable
from .io.midi import MidiInput, MidiOutput

NAMES = {0x80: "note_off", 0x90: "note_on", 0xA0: "aftertouch",
         0xB0: "cc", 0xC0: "program", 0xD0: "ch_pressure", 0xE0: "pitchbend"}


def describe(msg: list[int]) -> str:
    if not msg:
        return ""
    if msg[0] == 0xF0:
        return f"sysex        {' '.join(f'{b:02X}' for b in msg)}"
    kind = NAMES.get(msg[0] & 0xF0, f"0x{msg[0]:02X}")
    ch = (msg[0] & 0x0F) + 1
    d1 = msg[1] if len(msg) > 1 else 0
    d2 = msg[2] if len(msg) > 2 else 0
    hint = ""
    if kind in ("note_on", "note_off"):
        # Launchpad programmer-mode geometry, to make mapping obvious
        if 11 <= d1 <= 88 and 1 <= d1 % 10 <= 8:
            row_from_top = (88 - d1) // 10
            col = d1 % 10
            hint = f"   [grid row {row_from_top} from top, col {col}]"
        elif 91 <= d1 <= 98:
            hint = "   [round button ABOVE the grid -- not the 8x8]"
        elif d1 % 10 in (0, 9):
            hint = "   [side button column]"
    return f"{kind:<12} ch{ch:<3} data1={d1:<4} data2={d2:<4}{hint}"


def main() -> int:
    ap = argparse.ArgumentParser(prog="fuchsia.midimon")
    ap.add_argument("--port", default=None, help="regex; default = every input")
    ap.add_argument("--programmer", default=None,
                    choices=sorted(SceneTable.PROGRAMMER_SYSEX),
                    help="send this model's programmer-mode sysex first")
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = until Ctrl-C")
    a = ap.parse_args()

    ports = MidiInput.list_ports()
    print("MIDI input ports:")
    for i, name in enumerate(ports):
        print(f"  [{i}] {name}")
    if not ports:
        print("  (none -- is the controller plugged in and powered?)")
        return 1

    if a.programmer:
        out = MidiOutput(a.port or ".", virtual_name=None)
        if out.open():
            msg = SceneTable.PROGRAMMER_SYSEX[a.programmer][0]
            if msg:
                out.send(msg)
                print(f"\nsent {a.programmer} programmer-mode sysex to {out.port_name}")
                print("if the pads do not change colour, the model is probably wrong")
        else:
            print(f"\n[warn] no MIDI OUTPUT matched /{a.port}/ -- cannot set programmer mode")

    inputs = []
    for name in ports:
        mi = MidiInput(a.port or ".", _printer(name), virtual_name=None)
        # bind this exact port rather than the first regex match
        mi.name_regex = _escape(name)
        if mi.open():
            inputs.append(mi)
    if not inputs:
        print(f"\nno input port matched /{a.port}/")
        return 1

    print(f"\nmonitoring {len(inputs)} port(s). Press pads/keys/faders. Ctrl-C to stop.\n")
    t0 = time.perf_counter()
    try:
        while not a.seconds or time.perf_counter() - t0 < a.seconds:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        for mi in inputs:
            mi.close()
        print("\nstopped.")
    return 0


def _escape(name: str) -> str:
    import re
    return re.escape(name)


def _printer(port_name: str):
    short = port_name.split(":")[0][:22]
    def on_event(ev):
        raw = getattr(ev, "raw", None)
        line = describe(raw) if raw else f"{ev.kind:<12} data1={ev.data1:<4} data2={ev.data2}"
        print(f"{short:<24} {line}", flush=True)
    return on_event


if __name__ == "__main__":
    raise SystemExit(main())
