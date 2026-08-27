"""End-to-end MIDI through real ALSA virtual ports.

No Lumi and no Launchpad are attached to this machine, so we open virtual
ALSA sequencer ports (rtmidi can do this without root or snd-virmidi) and
drive the *identical* MidiInput -> handler path the daemon uses. What is not
covered by this: USB timing and the Launchpad's physical LED response.
"""
import time
import pytest

rtmidi = pytest.importorskip("rtmidi")

from fuchsia.control.notes import NoteState
from fuchsia.control.scenes import Scene, SceneTable
from fuchsia.engine.state import ControlBus
from fuchsia.io.midi import MidiInput


class Harness:
    """Mirrors Fuchsia._on_midi so the test exercises the real routing rules."""
    def __init__(self):
        self.bus = ControlBus()
        self.notes = NoteState()
        self.scenes = SceneTable([Scene(f"s{i}", f"p{i}") for i in range(8)])
        self.seen = []

    def on_event(self, ev):
        self.seen.append(ev)
        if ev.kind == "note_on":
            idx = self.scenes.note_to_index(ev.data1)
            if idx is not None:
                self.scenes.press(idx); return
            self.notes.note_on(ev.data1, ev.data2)
            self.bus.update(notes=self.notes.held)
        elif ev.kind == "note_off":
            if self.scenes.note_to_index(ev.data1) is not None:
                return
            self.notes.note_off(ev.data1)
            self.bus.update(notes=self.notes.held)


_PORT_SEQ = iter(range(10_000))


@pytest.fixture
def wired():
    # A unique port name per test: closed virtual ports can linger in the ALSA
    # sequencer briefly, and binding to a stale one silently drops every message.
    name = f"fuchsia-test-{next(_PORT_SEQ)}"
    h = Harness()
    mi = MidiInput("no-such-device-xyz", h.on_event, virtual_name=name)
    assert mi.open(), "could not open a virtual ALSA MIDI port"

    out = rtmidi.MidiOut()
    target = None
    end = time.perf_counter() + 3.0
    while time.perf_counter() < end and target is None:
        # match on our unique name, and take the LAST match if ALSA shows dupes
        hits = [i for i, n in enumerate(out.get_ports()) if name in n]
        target = hits[-1] if hits else None
        if target is None:
            time.sleep(0.05)
    if target is None:
        mi.close(); pytest.skip("virtual port not visible to a sender")
    out.open_port(target)
    time.sleep(0.25)                    # let the ALSA connection settle

    # Prove the link works before the test relies on it.
    probe = 127
    for _ in range(20):
        out.send_message([0x90, probe, 1])
        if _settle(lambda: any(e.data1 == probe for e in h.seen), timeout=0.25):
            break
    else:
        out.close_port(); mi.close(); pytest.skip("virtual MIDI link never carried a message")
    h.seen.clear(); h.notes.all_off(); h.scenes.pending = None

    yield h, out, mi
    out.close_port(); mi.close()


def _settle(pred, timeout=2.0, poll=0.01):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if pred():
            return True
        time.sleep(poll)
    return False


def test_virtual_port_opens_when_no_hardware_present():
    mi = MidiInput("definitely-not-attached", lambda e: None,
                   virtual_name="fuchsia-probe")
    assert mi.open()
    assert mi.port_name.startswith("(virtual)")
    mi.close()


def test_missing_hardware_without_virtual_is_not_fatal():
    mi = MidiInput("definitely-not-attached", lambda e: None)
    assert mi.open() is False            # reported, not raised
    assert mi.port is None


def test_note_on_off_roundtrip_over_alsa(wired):
    h, out, _ = wired
    out.send_message([0x90, 60, 100])
    out.send_message([0x90, 64, 90])
    assert _settle(lambda: h.notes.held == (60, 64)), h.notes.held
    assert h.bus.snapshot().notes == (60, 64)

    out.send_message([0x80, 60, 0])
    assert _settle(lambda: h.notes.held == (64,)), h.notes.held

    # note-on with velocity 0 is a note-off (running-status convention)
    out.send_message([0x90, 64, 0])
    assert _settle(lambda: h.notes.held == ()), h.notes.held


def test_launchpad_pad_selects_scene_not_a_note(wired):
    h, out, _ = wired
    pad = h.scenes._pad_note(3)
    out.send_message([0x90, pad, 127])
    assert _settle(lambda: h.scenes.pending == 3)
    assert h.notes.held == ()            # pads must never leak into conditioning
    assert h.scenes.apply_pending().name == "s3"


def test_cc_arrives_with_value(wired):
    h, out, _ = wired
    out.send_message([0xB0, 21, 96])
    assert _settle(lambda: any(e.kind == "cc" and e.data1 == 21 for e in h.seen))
    cc = [e for e in h.seen if e.kind == "cc"][-1]
    assert cc.data2 == 96


def test_midi_to_control_bus_latency_is_negligible(wired):
    """The MIDI hop must not eat the latency budget; the chunk boundary is
    the dominant term (DESIGN §5), and this proves MIDI is not."""
    h, out, _ = wired
    lat = []
    for pitch in range(60, 72):
        t0 = time.perf_counter()
        out.send_message([0x90, pitch, 100])
        # poll finely: a 10 ms poll would quantise the result to its own
        # granularity and report the harness, not the MIDI path.
        assert _settle(lambda p=pitch: p in h.notes.held, timeout=1.0, poll=0.0002)
        lat.append((time.perf_counter() - t0) * 1000)
        out.send_message([0x80, pitch, 0])
        _settle(lambda p=pitch: p not in h.notes.held, timeout=1.0, poll=0.0002)
    p95 = sorted(lat)[int(len(lat) * 0.95) - 1]
    assert p95 < 5.0, f"MIDI->bus p95 {p95:.2f} ms"
    print(f"\nMIDI->ControlBus: median {sorted(lat)[len(lat)//2]:.2f} ms, p95 {p95:.2f} ms")
