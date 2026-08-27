"""Control-plane tests.

These exercise the real code path -- the same NoteState, SceneTable, ParamMap
and StyleEngine the daemon uses -- with a fake backend standing in for the
model and virtual ALSA ports standing in for the absent Lumi/Launchpad
(DESIGN §16).
"""
import numpy as np
import pytest

from fuchsia.control.notes import NoteState, NUM_NOTES
from fuchsia.control.params import CCMapping, ParamMap
from fuchsia.control.scenes import Scene, SceneTable, ACTIVE_COLOUR, PENDING_COLOUR
from fuchsia.control.style import StyleEngine
from fuchsia.engine.state import ControlBus


class FakeBackend:
    """Embeddings are deterministic unit-ish vectors so blending is checkable."""
    def __init__(self):
        self.calls = []
    def embed(self, x):
        if isinstance(x, str):
            rng = np.random.default_rng(abs(hash(x)) % (2**32))
            return rng.normal(size=768).astype(np.float32)
        return np.full(768, 0.5, dtype=np.float32)
    def tokenize(self, emb, pca_coeffs=None):
        self.calls.append(emb)
        return [int(abs(v) * 1000) % 1024 for v in emb[:12]]


# -- notes -----------------------------------------------------------------

def test_note_vector_shape_and_defaults():
    n = NoteState()
    assert n.vector() is None                      # nothing held -> model default
    n.note_on(60, 127)
    v = n.vector()
    assert len(v) == NUM_NOTES
    assert v[60] == 9                              # full velocity -> max level
    assert all(x == -1 for i, x in enumerate(v) if i != 60)


def test_velocity_maps_to_level():
    n = NoteState(velocity_to_level=True)
    n.note_on(60, 127); n.note_on(61, 64); n.note_on(62, 1)
    v = n.vector()
    assert v[60] == 9
    assert 4 <= v[61] <= 5
    assert v[62] == 0                              # softest note still sounds


def test_held_note_timeout_releases_stuck_notes():
    n = NoteState(timeout_s=0.05)
    n.note_on(60, 100)
    assert n.held == (60,)
    import time; time.sleep(0.08)
    assert n.expire() == 1
    assert n.held == ()


def test_out_of_range_pitches_ignored():
    n = NoteState(transpose=100)
    n.note_on(60, 100)                             # 160 > 127
    assert n.held == ()


# -- scenes ----------------------------------------------------------------

class FakeOut:
    def __init__(self): self.sent = []
    def send(self, m): self.sent.append(m)


def _table():
    return SceneTable([Scene(f"s{i}", f"prompt {i}") for i in range(8)],
                      midi_out=FakeOut())


def test_pad_index_roundtrip():
    t = _table()
    for i in range(8):
        assert t.note_to_index(t._pad_note(i)) == i
    assert t.note_to_index(0) is None              # not on the scene row


def test_press_is_pending_until_boundary():
    t = _table()
    t.press(3)
    assert t.active == 0 and t.pending == 3
    assert any(m[2] == PENDING_COLOUR for m in t.midi_out.sent)
    s = t.apply_pending()
    assert t.active == 3 and s.name == "s3"
    assert t.midi_out.sent[-1][2] == ACTIVE_COLOUR
    assert t.apply_pending() is None               # idempotent


def test_press_out_of_range_rejected():
    t = _table()
    assert t.press(99) is False
    assert t.pending is None


# -- params ----------------------------------------------------------------

def test_top_k_is_refused_because_graph_capture_fixes_it():
    bus = ControlBus()
    pm = ParamMap([CCMapping(1, "temperature", 0.5, 1.8),
                   CCMapping(2, "top_k", 1, 100)], bus)
    assert pm.rejected == ["top_k"]
    assert pm.handle_cc(2, 127) is None            # silently not mapped


def test_cc_scaling_and_smoothing():
    bus = ControlBus()
    pm = ParamMap([CCMapping(1, "temperature", 0.5, 1.8, smooth_ms=50)], bus)
    pm.handle_cc(1, 127)
    sm = pm.smoothers["temperature"]
    assert sm.target == pytest.approx(1.8)
    first = sm.tick()
    assert first < 1.8                             # smoothed, not stepped
    import time
    for _ in range(40):
        time.sleep(0.005); sm.tick()
    assert sm.value == pytest.approx(1.8, abs=0.05)


def test_toggle_curve():
    bus = ControlBus()
    pm = ParamMap([CCMapping(4, "drums", 0, 1, curve="toggle")], bus)
    pm.handle_cc(4, 127); assert bus.snapshot().drums is True
    pm.handle_cc(4, 0);   assert bus.snapshot().drums is False


# -- style -----------------------------------------------------------------

def test_crossfade_is_progressive_not_a_jump():
    b = FakeBackend()
    se = StyleEngine(b, fade_seconds=0.3)
    se.set_target("techno", immediate=True)
    a = se._blended_now().copy()
    se.set_target("jazz trio")
    assert se.morphing
    mid = se._blended_now()
    assert not np.allclose(mid, a)                 # moved
    import time; time.sleep(0.35)
    assert not se.morphing
    assert np.allclose(se._blended_now(), b.embed("jazz trio"))


def test_audio_blend_pulls_toward_input():
    b = FakeBackend()
    se = StyleEngine(b, fade_seconds=0.0)
    se.set_target("techno", immediate=True)
    dry = se._blended_now().copy()
    se.set_audio_embedding(np.full(768, 0.5, dtype=np.float32), weight=0.5)
    wet_tokens = se.tokens()
    blended = b.calls[-1]
    assert not np.allclose(blended, dry)
    assert len(wet_tokens) == 12
    # blending toward a constant vector must move every component toward it
    assert np.all(np.abs(blended - 0.5) <= np.abs(dry - 0.5) + 1e-6)


def test_zero_blend_leaves_style_untouched():
    b = FakeBackend()
    se = StyleEngine(b, fade_seconds=0.0)
    se.set_target("techno", immediate=True)
    dry = se._blended_now().copy()
    se.set_audio_embedding(np.full(768, 0.5, dtype=np.float32), weight=0.0)
    se.tokens()
    assert np.allclose(b.calls[-1], dry)


# -- bus -------------------------------------------------------------------

def test_snapshots_are_immutable_and_seq_advances():
    bus = ControlBus()
    s0 = bus.snapshot()
    bus.note_on(60)
    s1 = bus.snapshot()
    assert s0.notes == () and s1.notes == (60,)
    assert s1.seq > s0.seq
    with pytest.raises(Exception):
        s1.notes = (1, 2)                          # frozen dataclass


# -- change detection (guards the generator's headroom) --------------------

def test_set_param_noop_when_value_unchanged():
    """CC smoothers tick every chunk. If each tick advanced seq, the generator
    would re-tokenise the style through MusicCoCa every chunk -- real GPU
    contention on a model with ~6% real-time headroom."""
    bus = ControlBus()
    bus.set_param("temperature", 1.3)
    seq = bus.snapshot().seq
    for _ in range(50):
        bus.set_param("temperature", 1.3)          # smoother settled
    assert bus.snapshot().seq == seq, "settled smoother still churned seq"
    bus.set_param("temperature", 1.5)
    assert bus.snapshot().seq > seq                # a real change still lands


def test_smoothed_cc_stops_churning_once_settled():
    """A one-pole needs ~9 tau to land inside epsilon; the property under test
    is that once it HAS settled it stops advancing seq, not how fast it gets
    there."""
    import time
    bus = ControlBus()
    pm = ParamMap([CCMapping(1, "temperature", 0.5, 1.8, smooth_ms=10)], bus)
    pm.handle_cc(1, 127)

    sm = pm.smoothers["temperature"]
    deadline = time.perf_counter() + 3.0
    while sm.value != sm.target and time.perf_counter() < deadline:
        time.sleep(0.002); pm.tick()
    assert sm.value == sm.target, "smoother never snapped to target"

    settled = bus.snapshot().seq
    for _ in range(40):
        time.sleep(0.002); pm.tick()
    assert bus.snapshot().seq == settled, "settled smoother still churned seq"


def test_audio_blend_cc_reaches_the_style_engine():
    class FakeStyle:
        audio_blend = 0.0
    bus, st = ControlBus(), FakeStyle()
    pm = ParamMap([CCMapping(23, "audio_blend", 0.0, 0.8, smooth_ms=1)], bus,
                  style_engine=st)
    pm.handle_cc(23, 127)
    import time; time.sleep(0.02); pm.tick()
    assert st.audio_blend > 0.5
    assert st.audio_blend <= 0.8
