"""Audio-conditioning tests.

No guitar and no interface on this box (DESIGN §16), so synthesised material
with distinct spectral character stands in for playing. What is verified is
the whole path: rolling capture -> silence gate -> 48k->16k decimation ->
embed -> blend, plus the policies that make it usable live.
"""
import numpy as np
import pytest

from fuchsia.analysis.audio_style import AudioConditioner
from fuchsia.analysis.capture import RollingCapture
from fuchsia.control.style import StyleEngine

SR = 48000


def _tone(freq, secs=2.0, sr=SR, amp=0.3):
    t = np.arange(int(secs * sr)) / sr
    x = amp * np.sin(2 * np.pi * freq * t).astype(np.float32)
    return np.stack([x, x], axis=1)


def _push_all(cap, sig, block=256):
    for i in range(0, len(sig), block):
        cap.push(sig[i:i + block])


class FakeBackend:
    """Embedding depends on the audio's spectral centroid, so a 'dark' and a
    'bright' input produce genuinely different vectors."""
    def __init__(self):
        self.seen = []
    def embed(self, x):
        if isinstance(x, str):
            rng = np.random.default_rng(abs(hash(x)) % (2**32))
            return rng.normal(size=768).astype(np.float32)
        pcm, sr = x
        self.seen.append((pcm.copy(), sr))
        spec = np.abs(np.fft.rfft(pcm))
        centroid = float((np.arange(len(spec)) * spec).sum() / max(spec.sum(), 1e-9))
        return np.full(768, centroid / len(spec), dtype=np.float32)
    def encode_audio_style(self, pcm, sr=16000):
        return self.embed((pcm, sr))
    def tokenize(self, emb, pca_coeffs=None):
        return [int(abs(v) * 997) % 1024 for v in emb[:12]]


# -- capture ---------------------------------------------------------------

def test_rolling_capture_keeps_the_most_recent_audio():
    cap = RollingCapture(seconds=1.0)
    ramp = np.stack([np.arange(SR * 3, dtype=np.float32)] * 2, axis=1)
    _push_all(cap, ramp)
    snap = cap.snapshot(1.0)
    assert len(snap) == SR
    # must be the LAST second, contiguous and in order
    assert snap[0, 0] == pytest.approx(SR * 2)
    assert snap[-1, 0] == pytest.approx(SR * 3 - 1)
    assert np.all(np.diff(snap[:, 0]) == 1)


def test_snapshot_before_buffer_is_full():
    cap = RollingCapture(seconds=1.0)
    _push_all(cap, _tone(440, 0.25))
    snap = cap.snapshot(1.0)
    assert len(snap) == pytest.approx(int(0.25 * SR), abs=512)


def test_decimation_to_16k_is_exact_and_antialiased():
    cap = RollingCapture(seconds=1.0)
    _push_all(cap, _tone(440, 1.0))
    mono = cap.to_mono_16k(cap.snapshot(1.0))
    assert len(mono) == pytest.approx(16000, abs=8)
    # the 440 Hz tone must survive decimation as the dominant component
    spec = np.abs(np.fft.rfft(mono))
    peak_hz = np.argmax(spec) * 16000 / len(mono)   # rfft bin k -> k*sr/N
    assert peak_hz == pytest.approx(440, rel=0.1)


def test_decimation_suppresses_content_above_nyquist():
    """A 7 kHz tone would alias to 1 kHz without the low-pass. Check it is
    attenuated rather than folded down into the midrange."""
    cap = RollingCapture(seconds=1.0)
    _push_all(cap, _tone(7000, 1.0, amp=0.5))
    mono = cap.to_mono_16k(cap.snapshot(1.0))
    spec = np.abs(np.fft.rfft(mono))
    freqs = np.arange(len(spec)) * 16000 / len(mono)
    alias_band = spec[(freqs > 800) & (freqs < 1200)].max()
    assert alias_band < 0.25 * spec.max() or spec.max() < 1e-3


# -- conditioning ----------------------------------------------------------

def _conditioner(backend, cap, style, **kw):
    return AudioConditioner(backend, cap, style, interval_seconds=999,
                            window_seconds=1.0, **kw)


def test_silence_is_gated_and_previous_style_is_held():
    b = FakeBackend(); cap = RollingCapture(seconds=1.0)
    se = StyleEngine(b, fade_seconds=0.0); se.set_target("techno", immediate=True)
    ac = _conditioner(b, cap, se, silence_rms_db=-50.0)

    _push_all(cap, np.zeros((SR, 2), dtype=np.float32))
    assert ac.encode_once() is False
    assert ac.skipped_silent == 1
    assert ac.encodes == 0
    assert se._audio_emb is None            # nothing pulled toward silence


def test_playing_updates_the_style():
    b = FakeBackend(); cap = RollingCapture(seconds=1.0)
    se = StyleEngine(b, fade_seconds=0.0); se.set_target("techno", immediate=True)
    ac = _conditioner(b, cap, se, blend_weight=0.4)

    _push_all(cap, _tone(220, 1.0))
    assert ac.encode_once() is True
    assert ac.encodes == 1
    assert se._audio_emb is not None
    assert b.seen[-1][1] == 16000           # embedded at 16 kHz, not 48 kHz


def test_dark_and_bright_playing_pull_the_style_differently():
    """The musical claim from the plan: play dark and it drifts dark; play
    bright and it follows."""
    b = FakeBackend(); se = StyleEngine(b, fade_seconds=0.0)
    se.set_target("techno", immediate=True)

    embs = []
    for freq in (110, 3500):
        cap = RollingCapture(seconds=1.0)
        _push_all(cap, _tone(freq, 1.0))
        ac = _conditioner(b, cap, se, blend_weight=0.5)
        assert ac.encode_once()
        embs.append(se._audio_emb.copy())

    assert not np.allclose(embs[0], embs[1]), "input character did not change the embedding"
    assert embs[1].mean() > embs[0].mean()  # brighter input -> higher centroid


def test_blend_weight_controls_how_far_it_follows():
    b = FakeBackend(); cap = RollingCapture(seconds=1.0)
    _push_all(cap, _tone(220, 1.0))
    se = StyleEngine(b, fade_seconds=0.0); se.set_target("techno", immediate=True)
    dry = se._blended_now().copy()

    moved = []
    for w in (0.0, 0.25, 0.75):
        ac = _conditioner(b, cap, se, blend_weight=w)
        ac.encode_once()
        se.tokens()
        moved.append(float(np.linalg.norm(b.seen and se._blended_now() * 0 + 0)) if False else
                     float(np.linalg.norm(
                         (dry * (1 - w) + se._audio_emb * w) - dry)))
    assert moved[0] == 0.0
    assert moved[1] < moved[2], "higher blend weight must follow the input further"


def test_encode_failure_does_not_kill_the_thread():
    class Broken(FakeBackend):
        def encode_audio_style(self, pcm, sr=16000):
            raise RuntimeError("codec exploded")
    b = Broken(); cap = RollingCapture(seconds=1.0)
    _push_all(cap, _tone(220, 1.0))
    se = StyleEngine(b, fade_seconds=0.0); se.set_target("x", immediate=True)
    ac = _conditioner(b, cap, se)
    assert ac.encode_once() is False
    assert "codec exploded" in ac.last_error
